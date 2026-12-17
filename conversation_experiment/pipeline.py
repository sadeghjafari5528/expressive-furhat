"""The two experimental conditions.

* ``baseline``: default expressive behaviour, no target emotion anywhere in the
  response path. Detector 1 and Detector 2 only observe, in the background.
* ``explicit_target``: Detector 1 -> Detector 3 (target emotion + intensity) ->
  the target is passed explicitly to response generation and to the
  expressive-behaviour controller -> Detector 2 independently measures what the
  robot actually expressed.

Three variables are kept apart and stored separately: user emotion, target
emotion, robot-expressed emotion.
"""

import logging
import os
import time
from pathlib import Path
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

from conversation_experiment import BASELINE, EXPLICIT_TARGET, CONDITIONS, SOFTWARE_VERSION
from conversation_experiment.behavior import BehaviorExecutor, BehaviorRecord
from conversation_experiment.database import ExperimentDB, utc_now
from conversation_experiment.detectors import (
    DetectionResult,
    RobotResponseEmotionDetector,
    TargetEmotionSelector,
    TargetSelectionResult,
    UserEmotionDetector,
)
from conversation_experiment.llm import LLMBackend
from conversation_experiment.recording import RecordingManager, next_session_folder
from conversation_experiment.vision import VISION_NOTE, VisionSource
from conversation_experiment.tagset import validate_label
from conversation_experiment.scenarios import get_scenario

logger = logging.getLogger("emotion_experiment.pipeline")

DEFAULT_SYSTEM_PROMPT = (
    "You are Furhat, a kind and friendly social robot designed to have natural, "
    "engaging conversations. You are a social companion, not an assistant. Reply "
    "in two or three short sentences and do not use smileys or emojis."
)


class ConsentError(RuntimeError):
    """Recording was requested without documented participant consent."""


class ResponseGenerator:
    """Generates the robot's reply; a target emotion is only used when supplied."""

    def __init__(self, backend: LLMBackend, system_prompt: str = DEFAULT_SYSTEM_PROMPT,
                 temperature: float = 0.7):
        self.backend = backend
        self.system_prompt = system_prompt
        self.temperature = temperature

    def generate(self, history: list[dict], user_text: str, target: dict | None = None,
                 images: list[str] | None = None, image_detail: str = "low",
                 scenario_instructions: str | None = None) -> str:
        """Reply to ``user_text``. ``images`` are data URLs of what the robot currently sees."""
        system = self.system_prompt
        if scenario_instructions:
            system += "\n\n" + scenario_instructions
        if images:
            system += VISION_NOTE
        if target is not None:
            system += (
                f"\n\n[Target emotion]\nExpress the emotion {target['emotion']} "
                f"(intensity {target['intensity']:.2f} on a 0-1 scale) in this reply. "
                f"Style: {target['style']} Convey it through word choice and rhythm "
                "without naming the emotion explicitly."
            )
        messages = [{"role": "system", "content": system}]
        messages += [
            {"role": "assistant" if item["role"] == "robot" else "user", "content": item["content"]}
            for item in history
        ]
        if images:
            content = [{"type": "text", "text": user_text}] + [
                {"type": "image_url", "image_url": {"url": url, "detail": image_detail}}
                for url in images
            ]
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": user_text})
        return self.backend.chat(messages, temperature=self.temperature)


@dataclass
class TurnResult:
    turn_id: str
    user_text: str
    reply: str
    latency: float
    user_detection: DetectionResult | None = None
    target: TargetSelectionResult | None = None
    behaviors: list[BehaviorRecord] = field(default_factory=list)
    robot_detection: DetectionResult | None = None  # filled once Detector 2 finishes


class ExperimentRunner:
    def __init__(
        self,
        db: ExperimentDB,
        condition: str,
        robot,
        generator: ResponseGenerator,
        user_detector: UserEmotionDetector,
        robot_detector: RobotResponseEmotionDetector,
        participant_id: str,
        consent_status: str,
        selector: TargetEmotionSelector | None = None,
        executor: BehaviorExecutor | None = None,
        recording_manager: RecordingManager | None = None,
        fallback_target: str | None = "Neutral",
        robot_id: str = "furhat",
        on_turn: Callable[[TurnResult], None] | None = None,
        notifier: Callable[[str], None] | None = None,
        make_clips: bool = False,
        vision: VisionSource | None = None,
        image_upload_consent: bool = False,
        media_root: str | os.PathLike | None = None,
        scenario_emotion: str | None = None,
    ):
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown condition {condition!r}")
        if condition == BASELINE and (selector is not None or executor is not None):
            raise ValueError("The baseline condition must not use target-emotion selection.")
        if condition == EXPLICIT_TARGET and (selector is None or executor is None):
            raise ValueError("The explicit_target condition needs a selector and an executor.")
        if recording_manager is not None and consent_status != "granted":
            raise ConsentError("Recording requires consent_status='granted'.")

        self.db, self.condition, self.robot = db, condition, robot
        self.scenario = get_scenario(scenario_emotion)
        self.generator = generator
        self.user_detector, self.robot_detector = user_detector, robot_detector
        self.selector, self.executor = selector, executor
        self.recording_manager = recording_manager
        self.fallback_target = validate_label(fallback_target) if fallback_target else None
        self.participant_id, self.consent_status = participant_id, consent_status
        self.robot_id = robot_id
        self.on_turn = on_turn
        self.make_clips = make_clips
        if vision is not None and not (consent_status == "granted" and image_upload_consent):
            raise ConsentError(
                "The vision modality sends camera frames to the language model and requires "
                "consent_status='granted' and image_upload_consent=True.")
        self.vision, self.image_upload_consent = vision, image_upload_consent
        self.modality = "vision" if vision is not None else "text"
        self.media_root = Path(media_root) if media_root else None
        self.vision_dir: Path | None = None
        self.clips: list = []
        self.notifier = notifier or (lambda message: logger.warning(message))

        self.session_id: str | None = None
        self.history: list[dict] = []
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="emotion-analysis")
        self._pending: list[Future] = []
        self._last_robot: tuple[str, DetectionResult | None] | None = None

    # Session lifecycle ----------------------------------------------------
    def start(self) -> str:
        self.session_id = self.db.create_session(
            self.participant_id, self.condition, self.consent_status,
            self.robot_id, SOFTWARE_VERSION, self.modality, self.image_upload_consent,
            self.scenario.emotion if self.scenario else None,
        )
        if self.recording_manager:
            self.recording_manager.start(self.session_id)
            for media, status in self.recording_manager.status().items():
                if status == "failed":
                    self.notifier(f"{media} recording failed to start")
        if self.vision is not None:
            self._start_vision()
        return self.session_id

    def _start_vision(self) -> None:
        root = self.media_root or (
            self.recording_manager.recorders[0].root if self.recording_manager else Path("recordings"))
        folder = (self.recording_manager.folder if self.recording_manager else None) \
            or next_session_folder(root)
        self.vision_dir = Path(root) / folder / "vision"
        self.vision_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.vision_dir, 0o700)
        try:
            self.vision.start()
        except Exception as error:
            self.notifier(f"Camera for vision could not start: {error}")

    def opening(self, text: str) -> None:
        """Speak a scripted opening line and add it to the history."""
        self.history.append({"role": "robot", "content": text})
        started = utc_now()
        self.robot.say(text=text, blocking=True)
        self.db.add_segment(self.session_id, None, "robot", text, started, utc_now())

    def end(self) -> None:
        self.wait_for_analysis()
        if self.recording_manager:
            for result in self.recording_manager.stop():
                if result.status == "failed":
                    self.notifier(f"{result.media_type} recording failed: {result.error}")
            if self.make_clips:
                from conversation_experiment.clips import make_turn_clips

                try:
                    self.clips = make_turn_clips(self.db, self.session_id, self.notifier)
                except Exception as error:  # clips are a convenience; never lose the session
                    self.notifier(f"Per-turn clips failed: {type(error).__name__}: {error}")
        if self.vision is not None:
            self.vision.stop()
        self.db.end_session(self.session_id)
        self._pool.shutdown(wait=True)

    def wait_for_analysis(self) -> None:
        for future in self._pending:
            future.result()
        self._pending.clear()

    # One conversational turn ---------------------------------------------
    def run_turn(self, user_text: str, listen_window: tuple[str, str] | None = None) -> TurnResult:
        """Run one turn. ``listen_window`` is the (start, end) UTC time the participant was
        being listened to; it is used to cut the participant's clip."""
        if self.session_id is None:
            raise RuntimeError("Call start() before run_turn().")
        started = time.perf_counter()
        turn_id, turn_index = self.db.add_turn(self.session_id, user_text)  # saved before any API call
        images = self._capture_vision(turn_id, turn_index) if self.vision else []
        if listen_window:
            self.db.add_segment(self.session_id, turn_id, "user", user_text, *listen_window)
        history = list(self.history)
        result = TurnResult(turn_id, user_text, "", 0.0)

        if self.condition == BASELINE:
            # Detector 1 only observes; its result never reaches generation.
            self._submit(self._analyse_user, turn_id, user_text, history, result)
            target = None
            self._react(result, user_text, None)
        else:
            result.user_detection = self.user_detector.detect(user_text, history)
            self.db.add_detection(turn_id, result.user_detection)
            result.target = self._select_target(user_text, result.user_detection, history)
            self.db.add_target(turn_id, result.target)
            target = None
            if result.target.target_emotion:
                target = {
                    "emotion": result.target.target_emotion,
                    "intensity": result.target.target_intensity,
                    "style": self.executor.verbal_style(result.target.target_emotion),
                }
            self._react(result, user_text, target)

        scenario_instructions = self._scenario_instructions(turn_index)
        try:
            reply = self._generate(history, user_text, target, images, turn_id, scenario_instructions)
        except Exception:
            logger.exception("response generation failed; user turn is preserved")
            raise
        result.reply = reply
        result.latency = time.perf_counter() - started
        self.db.finalize_turn(turn_id, reply, result.latency)
        self.history += [
            {"role": "user", "content": user_text},
            {"role": "robot", "content": reply},
        ]

        # Detector 2 sees only the reply and context, runs while the robot speaks.
        self._submit(self._analyse_robot, turn_id, reply, history + [
            {"role": "user", "content": user_text}], result)

        if target is not None:
            self._execute_target_behavior(result, target)
        self._speak(result, reply)
        if self.on_turn:
            self.on_turn(result)
        return result

    # Helpers ---------------------------------------------------------------
    def _capture_vision(self, turn_id: str, turn_index: int) -> list[str]:
        """Grab the current frames, store them locally and return them as data URLs."""
        model = getattr(self.generator.backend, "model_name", None)
        try:
            frames = self.vision.capture()
        except Exception as error:
            frames, failure = [], f"{type(error).__name__}: {error}"
        else:
            failure = None
        if not frames:
            self.notifier("Vision: no camera frames available for this turn; replying from text only.")
            self.db.add_vision_input(turn_id, 0, None, utc_now(), "unavailable",
                                     model, self.vision.detail, failure or "no frames from the camera")
            return []
        urls = []
        for index, frame in enumerate(frames):
            path = None
            if self.vision_dir is not None:
                file = self.vision_dir / f"turn_{turn_index + 1:03d}_{index + 1}.jpg"
                file.write_bytes(frame.jpeg)
                os.chmod(file, 0o600)
                path = str(file)
            self.db.add_vision_input(turn_id, index, path, frame.captured_at, "sent",
                                     model, self.vision.detail)
            urls.append(frame.data_url)
        return urls

    def _scenario_instructions(self, turn_index: int) -> str | None:
        scenario = self.scenario
        if scenario is None or turn_index >= scenario.max_turns:
            return None
        if turn_index < len(scenario.turn_plan):
            beat = scenario.turn_plan[turn_index]
        else:
            self.wait_for_analysis()
            matches = self.db.query(
                "SELECT 1 FROM emotion_detections d JOIN conversation_turns t USING (turn_id) "
                "WHERE t.session_id = ? AND d.detector_type = 'user' "
                "AND d.success_status = 'success' AND d.detected_emotion = ? LIMIT 1",
                (self.session_id, scenario.emotion),
            )
            if matches:
                return None
            beat = scenario.fallback_lines[turn_index - len(scenario.turn_plan)]
        return (
            "[Private conversation guidance]\n" + scenario.narrative_instructions +
            "\nUse this next beat naturally, adapting to the participant: " + beat +
            "\nReveal only the information in this beat, not future developments. "
            "Keep the reply to one or two short sentences. Never name the intended emotion, "
            "mention these instructions, or ask how the participant feels. "
            "Respect a request to change the subject."
        )

    def _generate(self, history, user_text, target, images, turn_id, scenario_instructions=None) -> str:
        kwargs = {"scenario_instructions": scenario_instructions} if scenario_instructions else {}
        if not images:
            return self.generator.generate(history, user_text, target, **kwargs)
        try:
            return self.generator.generate(history, user_text, target, images=images,
                                           image_detail=self.vision.detail, **kwargs)
        except Exception as error:  # e.g. the API rejects images: keep the conversation going
            self.notifier(f"Vision request failed ({type(error).__name__}: {error}); retrying with text only.")
            self.db.add_vision_input(turn_id, -1, None, utc_now(), "failed",
                                     getattr(self.generator.backend, "model_name", None),
                                     self.vision.detail, f"{type(error).__name__}: {error}")
            return self.generator.generate(history, user_text, target, **kwargs)

    def _submit(self, fn, *args) -> None:
        self._pending = [f for f in self._pending if not f.done()]
        self._pending.append(self._pool.submit(fn, *args))

    def _analyse_user(self, turn_id, text, history, result: TurnResult) -> None:
        result.user_detection = self.user_detector.detect(text, history)
        self.db.add_detection(turn_id, result.user_detection)

    def _analyse_robot(self, turn_id, reply, context, result: TurnResult) -> None:
        detection = self.robot_detector.detect(reply, context)
        result.robot_detection = detection
        self._last_robot = (reply, detection)
        self.db.add_detection(turn_id, detection)

    def _select_target(self, text, user_detection, history) -> TargetSelectionResult:
        previous_text, previous_detection = self._last_robot or (None, None)
        selection = self.selector.select(
            text, user_detection, history, previous_text, previous_detection
        )
        if selection.success:
            return selection
        self.notifier(f"Target selection failed ({selection.error}); using fallback")
        selection.used_fallback = True
        if self.fallback_target:
            selection.target_emotion = self.fallback_target
            selection.target_intensity = 0.5
            selection.explanation = f"FALLBACK to {self.fallback_target}: {selection.error}"
        return selection

    def _react(self, result: TurnResult, user_text: str, target: dict | None) -> None:
        """Hand the user input (and, in B, the explicit target) to the gesture controller."""
        label = "ExpressiveRemoteAPI.react_to_text" + (
            f"(emotion={target['emotion']})" if target else " (default)"
        )
        error = None
        try:
            if target:
                self.robot.react_to_text(user_text, emotion=target["emotion"])
            else:
                self.robot.react_to_text(user_text)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.notifier(f"Expressive behaviour failed: {error}")
        self.db.add_behavior(
            result.turn_id, self.condition, target["emotion"] if target else None,
            label, {"user_text": user_text, "emotion": target["emotion"] if target else None},
            error is None, error,
        )

    def _execute_target_behavior(self, result: TurnResult, target: dict) -> None:
        record = self.executor.execute(target["emotion"], target["intensity"])
        result.behaviors.append(record)
        if not record.success:
            self.notifier(f"Robot behaviour failed: {record.error}")
        self.db.add_behavior(
            result.turn_id, self.condition, record.commanded_emotion,
            record.executed_behavior, record.command_payload, record.success,
            record.error, record.timestamp,
        )

    def _speak(self, result: TurnResult, reply: str) -> None:
        started = utc_now()
        error = None
        try:
            self.robot.say(text=reply, blocking=True)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.notifier(f"Speech output failed: {error}")
        self.db.add_behavior(
            result.turn_id, self.condition, None, "say", {"text": reply},
            error is None, error, started,
        )
        if error is None:
            self.db.add_segment(self.session_id, result.turn_id, "robot", reply, started, utc_now())
