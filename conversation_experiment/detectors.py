"""The three independent emotion detectors.

* :class:`UserEmotionDetector` (Detector 1) - emotion expressed by the participant.
* :class:`RobotResponseEmotionDetector` (Detector 2) - emotion actually expressed
  by the robot. Its interface has no target-emotion parameter on purpose.
* :class:`TargetEmotionSelector` (Detector 3) - emotion the robot should express.

Every detector has its own prompt, input structure, output validation and
logger. Failures never yield an invented emotion: the result has
``success=False`` and ``detected_emotion=None``.
"""

import json
import logging
import re
import time
from dataclasses import asdict, dataclass

from conversation_experiment.llm import LLMBackend, LLMError
from conversation_experiment.prompts import (
    ROBOT_RESPONSE_EMOTION_PROMPT,
    TARGET_EMOTION_SELECTION_PROMPT,
    USER_EMOTION_PROMPT,
    Prompt,
    get_prompt,
)
from conversation_experiment.tagset import InvalidEmotionLabel, load_definitions, validate_label

USER = "user"
ROBOT_RESPONSE = "robot_response"


class ResponseValidationError(ValueError):
    """The model output is not valid JSON or violates the output schema."""


@dataclass
class DetectionResult:
    detector_type: str
    success: bool
    detected_emotion: str | None = None
    intensity: float | None = None
    confidence: float | None = None
    uncertain: bool | None = None
    explanation: str | None = None
    evidence: str | None = None
    model_name: str | None = None
    prompt_version: str | None = None
    processing_time: float = 0.0
    raw_output: str | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TargetSelectionResult:
    success: bool
    target_emotion: str | None = None
    target_intensity: float | None = None
    confidence: float | None = None
    explanation: str | None = None
    model_name: str | None = None
    prompt_version: str | None = None
    processing_time: float = 0.0
    raw_output: str | None = None
    error: str | None = None
    used_fallback: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_json_object(raw: str) -> dict:
    text = raw.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ResponseValidationError(f"Malformed JSON: {error}") from error
    if not isinstance(data, dict):
        raise ResponseValidationError("The JSON output must be an object")
    return data


def _unit_number(data: dict, key: str) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ResponseValidationError(f"'{key}' must be a number between 0 and 1")
    if not 0 <= value <= 1:
        raise ResponseValidationError(f"'{key}' must be between 0 and 1, got {value}")
    return float(value)


def _label(data: dict, key: str) -> str:
    try:
        return validate_label(data.get(key))
    except InvalidEmotionLabel as error:
        raise ResponseValidationError(str(error)) from error


def _text(data: dict, key: str, required: bool = True) -> str:
    value = data.get(key)
    if value is None and not required:
        return ""
    if not isinstance(value, str):
        raise ResponseValidationError(f"'{key}' must be a string")
    return value.strip()


def parse_detection(raw: str, uncertainty_threshold: float = 0.5) -> dict:
    """Validate Detector 1/2 output and return normalised fields."""
    data = _parse_json_object(raw)
    uncertain = data.get("uncertain")
    if not isinstance(uncertain, bool):
        raise ResponseValidationError("'uncertain' must be a boolean")
    confidence = _unit_number(data, "confidence")
    return {
        "detected_emotion": _label(data, "detected_emotion"),
        "intensity": _unit_number(data, "intensity"),
        "confidence": confidence,
        "uncertain": uncertain or confidence < uncertainty_threshold,
        "explanation": _text(data, "explanation"),
        "evidence": _text(data, "evidence", required=False),
    }


def parse_target_selection(raw: str) -> dict:
    """Validate Detector 3 output and return normalised fields."""
    data = _parse_json_object(raw)
    return {
        "target_emotion": _label(data, "target_emotion"),
        "target_intensity": _unit_number(data, "target_intensity"),
        "confidence": _unit_number(data, "confidence"),
        "explanation": _text(data, "explanation"),
    }


def _history_payload(history: list[dict] | None, window: int) -> list[dict]:
    return [
        {"role": item["role"], "content": item["content"]}
        for item in (history or [])[-window:]
    ]


class _BaseDetector:
    prompt_name: str
    log_name: str

    def __init__(
        self,
        backend: LLMBackend,
        prompt: Prompt | None = None,
        definitions: dict | None = None,
        history_window: int = 6,
    ):
        self.backend = backend
        self.prompt = prompt or get_prompt(self.prompt_name)
        self.definitions = definitions or load_definitions()
        self.history_window = history_window
        self.logger = logging.getLogger(f"emotion_experiment.detector.{self.log_name}")

    def _call(self, payload: dict) -> tuple[str | None, float, str | None]:
        """Call the model; returns (raw_output, elapsed_seconds, error)."""
        start = time.perf_counter()
        try:
            raw = self.backend.complete_json(
                self.prompt.render(self.definitions), json.dumps(payload, ensure_ascii=False)
            )
            return raw, time.perf_counter() - start, None
        except LLMError as error:
            return None, time.perf_counter() - start, str(error)
        except Exception as error:  # a detector must never crash the interaction
            return None, time.perf_counter() - start, f"{type(error).__name__}: {error}"


class _EmotionDetector(_BaseDetector):
    detector_type: str

    def __init__(self, *args, uncertainty_threshold: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.uncertainty_threshold = uncertainty_threshold

    def _detect(self, payload: dict) -> DetectionResult:
        raw, elapsed, error = self._call(payload)
        common = dict(
            detector_type=self.detector_type,
            model_name=self.backend.model_name,
            prompt_version=self.prompt.version,
            processing_time=elapsed,
            raw_output=raw,
        )
        if error is None:
            try:
                fields = parse_detection(raw, self.uncertainty_threshold)
                self.logger.info(
                    "detected=%s confidence=%.2f time=%.2fs",
                    fields["detected_emotion"], fields["confidence"], elapsed,
                )
                return DetectionResult(success=True, **fields, **common)
            except ResponseValidationError as validation_error:
                error = str(validation_error)
        self.logger.error("detection failed: %s", error)
        return DetectionResult(success=False, error=error, **common)


class UserEmotionDetector(_EmotionDetector):
    """Detector 1: emotion expressed by the human participant."""

    prompt_name = USER_EMOTION_PROMPT
    log_name = "user"
    detector_type = USER

    def detect(self, utterance: str, history: list[dict] | None = None) -> DetectionResult:
        return self._detect(
            {
                "latest_utterance": utterance,
                "conversation_history": _history_payload(history, self.history_window),
            }
        )


class RobotResponseEmotionDetector(_EmotionDetector):
    """Detector 2: emotion actually expressed by the robot's response.

    Deliberately has no parameter for the intended target emotion. Only text
    is supported today; ``detect`` is the seam where audio/video features can
    be added later (e.g. extra optional modality arguments).
    """

    prompt_name = ROBOT_RESPONSE_EMOTION_PROMPT
    log_name = "robot_response"
    detector_type = ROBOT_RESPONSE

    def detect(self, response_text: str, history: list[dict] | None = None) -> DetectionResult:
        return self._detect(
            {
                "robot_response": response_text,
                "conversation_history": _history_payload(history, self.history_window),
            }
        )


class TargetEmotionSelector(_BaseDetector):
    """Detector 3: choose the emotion the robot should express next."""

    prompt_name = TARGET_EMOTION_SELECTION_PROMPT
    log_name = "target_selection"

    def select(
        self,
        utterance: str,
        user_detection: DetectionResult | None,
        history: list[dict] | None = None,
        previous_robot_response: str | None = None,
        previous_robot_detection: DetectionResult | None = None,
    ) -> TargetSelectionResult:
        payload: dict = {
            "latest_utterance": utterance,
            "user_emotion": (
                {
                    "detected_emotion": user_detection.detected_emotion,
                    "intensity": user_detection.intensity,
                    "confidence": user_detection.confidence,
                    "uncertain": user_detection.uncertain,
                }
                if user_detection and user_detection.success
                else None
            ),
            "conversation_history": _history_payload(history, self.history_window),
        }
        if previous_robot_response:
            payload["previous_robot_response"] = previous_robot_response
        if previous_robot_detection and previous_robot_detection.success:
            payload["previous_robot_emotion"] = previous_robot_detection.detected_emotion

        raw, elapsed, error = self._call(payload)
        common = dict(
            model_name=self.backend.model_name,
            prompt_version=self.prompt.version,
            processing_time=elapsed,
            raw_output=raw,
        )
        if error is None:
            try:
                fields = parse_target_selection(raw)
                self.logger.info(
                    "target=%s intensity=%.2f time=%.2fs",
                    fields["target_emotion"], fields["target_intensity"], elapsed,
                )
                return TargetSelectionResult(success=True, **fields, **common)
            except ResponseValidationError as validation_error:
                error = str(validation_error)
        self.logger.error("target selection failed: %s", error)
        return TargetSelectionResult(success=False, error=error, **common)
