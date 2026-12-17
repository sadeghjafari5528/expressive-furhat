"""Run one experimental session (baseline or explicit target emotion).

Examples::

    python -m conversation_experiment.run_experiment --condition baseline --participant P01
    python -m conversation_experiment.run_experiment --condition explicit_target --participant P02 \\
        --record-video --record-audio --record-robot-voice
    python -m conversation_experiment.run_experiment --condition explicit_target --participant P03 --mock

``--record-video`` / ``--record-audio`` use the Furhat robot's own camera and
microphone (Realtime API, needs ``pip install furhat-realtime-api`` and the
Realtime API enabled on the robot). Add ``--video-source laptop`` or
``--audio-source laptop`` to use the computer's devices instead.

``--modality vision`` also shows the robot's camera frames to the language model so the
robot can see the participant (images are sent to OpenAI).
Together with ``--condition`` this gives four scenarios: text/vision x baseline/explicit_target.

``--mock`` replaces the robot, the LLM and the recording devices so the whole
pipeline runs without hardware or an API key (user input is typed on stdin).
"""

import argparse
import logging
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from conversation_experiment import BASELINE, CONDITIONS, EXPLICIT_TARGET
from conversation_experiment.behavior import BehaviorExecutor
from conversation_experiment.database import MODALITIES, ExperimentDB, utc_now
from conversation_experiment.vision import VisionSource
from conversation_experiment.detectors import (
    RobotResponseEmotionDetector,
    TargetEmotionSelector,
    UserEmotionDetector,
)
from conversation_experiment.export import export_all
from conversation_experiment.pipeline import ExperimentRunner, ResponseGenerator
from conversation_experiment.tagset import InvalidEmotionLabel, validate_label
from conversation_experiment.turn_completion import UserTurnCompletionDetector
from conversation_experiment.recording import (
    AudioRecorder,
    OpenCVFrameSource,
    RecordingManager,
    SoundDeviceAudioSource,
    VideoRecorder,
    purge_expired_recordings,
)

OPENING = "Hi there! What would you like to talk about?"


def scenario_label(value: str) -> str:
    try:
        return validate_label(value)
    except InvalidEmotionLabel as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--condition", choices=CONDITIONS, required=True)
    p.add_argument("--participant", required=True, help="Pseudonymous participant ID")
    p.add_argument("--db", default="conversation_experiment/experiment.db")
    p.add_argument("--recordings-dir", default="conversation_experiment/recordings")
    p.add_argument("--record-video", action="store_true", default=True)
    p.add_argument("--record-audio", action="store_true", default=True)
    p.add_argument("--record-robot-voice", action="store_true", default=True,
                   help="Also record the robot's own speaker output as a separate WAV track "
                        "(robot audio source only)")
    p.add_argument("--video-source", choices=("robot", "laptop"), default="robot",
                   help="Camera to record: Furhat's own camera (default) or a computer webcam")
    p.add_argument("--audio-source", choices=("robot", "laptop"), default="robot",
                   help="Microphone to record: Furhat's own (default) or the computer's")
    p.add_argument("--camera-index", type=int, default=0, help="Laptop webcam index")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=None,
                   help="Video frame rate (default: 10 for the robot camera, 30 for a laptop webcam)")
    p.add_argument("--audio-rate", type=int, default=16000)
    p.add_argument("--fallback-target", default="Neutral",
                   help="Target used if Detector 3 fails ('none' = no target)")
    p.add_argument("--retention-days", type=int, default=None,
                   help="Delete recordings older than this many days "
                        "(default: $RECORDING_RETENTION_DAYS, else keep)")
    p.add_argument("--export-dir", default=None, help="Export data after the session")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--max-turns", type=int, default=None)
    p.add_argument("--scenario_emotion", "--scenario-emotion", type=scenario_label, default=None,
                   help="Optional hidden narrative emotion (default: free conversation)")
    p.add_argument("--turn-completion", action="store_true",
                   help="Use the language model to wait for complete user turns")
    p.add_argument("--modality", choices=MODALITIES, default="text",
                   help="text: the language model only gets text; vision: it also gets frames "
                        "from the robot's camera")
    p.add_argument("--vision-detail", choices=("low", "high", "auto"), default="low",
                   help="Image detail level for the model (low is cheapest)")
    p.add_argument("--no-clips", action="store_true",
                   help="Do not cut per-turn clips (clips/ folder) after the session")
    p.add_argument("--no-combine", action="store_true",
                   help="Do not create the H.264 silent video and the combined video with sound "
                        "after the session (needs ffmpeg)")
    return p


def build_components(args):
    """Return (robot, backend, recorders, vision) for either real or mock mode."""
    recorders = []
    vision = None
    if args.mock:
        from conversation_experiment.mock import (
            FakeAudioSource, FakeFrameSource, FakeVideoWriter, MockLLMBackend, MockRobot,
        )

        robot, backend = MockRobot(), MockLLMBackend()
        if args.record_video:
            recorders.append(VideoRecorder(FakeFrameSource(), args.recordings_dir,
                                           fps=args.fps or 30, writer_factory=FakeVideoWriter,
                                           track_name="video_silent"))
        if args.record_audio:
            recorders.append(AudioRecorder(FakeAudioSource(), args.recordings_dir))
        if args.modality == "vision":
            from conversation_experiment.mock import FakeFrameProvider

            vision = make_vision(args, FakeFrameProvider(), prepare=lambda jpeg: jpeg)
        return robot, backend, recorders, vision

    import config
    from openai import OpenAI

    from conversation_experiment.llm import OpenAIBackend
    from expressive_furhat.expressive_remote_api import ExpressiveRemoteAPI

    client = OpenAI(api_key=config.OPENAI_API_KEY)
    robot = ExpressiveRemoteAPI(config.FURHAT_IP, openai=client)
    backend = OpenAIBackend(client)
    auth_key = os.getenv("FURHAT_AUTH_KEY")
    session = None
    if args.modality == "vision":
        session = make_robot_session(args, config.FURHAT_IP, auth_key)
        vision = make_vision(args, session)
    recorders.extend(build_recorders(args, config.FURHAT_IP, auth_key, session=session))
    return robot, backend, recorders, vision


def make_vision(args, provider, prepare=None) -> VisionSource:
    kwargs = {"prepare": prepare} if prepare else {}
    return VisionSource(provider, detail=args.vision_detail, **kwargs)


def make_robot_session(args, furhat_host: str, auth_key: str | None = None, session_factory=None):
    """One Realtime API connection, shared by video/audio recording and vision."""
    from conversation_experiment.furhat_streams import FurhatRealtimeSession

    fps = args.fps or (10 if args.video_source == "robot" else 30)
    return (session_factory or FurhatRealtimeSession)(
        furhat_host, auth_key, camera_fps=fps, sample_rate=args.audio_rate,
        capture_speaker=args.record_robot_voice,
    )


def build_recorders(args, furhat_host: str, auth_key: str | None = None, session_factory=None,
                    session=None) -> list:
    """Create the requested recorders; robot sources share one Realtime API connection."""
    recorders = []
    robot_camera = args.video_source == "robot"
    fps = args.fps or (10 if robot_camera else 30)
    use_robot = (
        (args.record_video and robot_camera)
        or (args.record_audio and args.audio_source == "robot")
    )
    if session is None and use_robot:
        session = make_robot_session(args, furhat_host, auth_key, session_factory)
    if args.record_video:
        source = session.camera() if robot_camera else OpenCVFrameSource(
            args.camera_index, args.width, args.height, fps)
        recorders.append(VideoRecorder(source, args.recordings_dir, fps=fps,
                                       track_name="video_silent"))
    if args.record_audio:
        if args.audio_source == "robot":
            recorders.append(AudioRecorder(session.microphone(), args.recordings_dir,
                                           track_name="audio"))
            if args.record_robot_voice:
                recorders.append(AudioRecorder(session.speaker(), args.recordings_dir,
                                               track_name="robot_voice"))
        else:
            recorders.append(AudioRecorder(SoundDeviceAudioSource(args.audio_rate),
                                           args.recordings_dir))
    return recorders


def build_runner(args, db: ExperimentDB, robot, backend, recorders, on_turn=None,
                 vision=None) -> ExperimentRunner:
    explicit = args.condition == EXPLICIT_TARGET
    fallback = None if args.fallback_target.lower() == "none" else args.fallback_target

    def alert(message: str) -> None:
        print(f"[EXPERIMENTER ALERT] {message}")

    return ExperimentRunner(
        db=db,
        condition=args.condition,
        robot=robot,
        generator=ResponseGenerator(backend),
        user_detector=UserEmotionDetector(backend),
        robot_detector=RobotResponseEmotionDetector(backend),
        selector=TargetEmotionSelector(backend) if explicit else None,
        executor=BehaviorExecutor(robot) if explicit else None,
        recording_manager=(
            RecordingManager(db, recorders, combine=not (args.mock or args.no_combine),
                             notifier=alert)
            if recorders else None
        ),
        participant_id=args.participant,
        consent_status="granted",
        fallback_target=fallback,
        on_turn=on_turn,
        notifier=alert,
        make_clips=not (args.mock or args.no_combine or args.no_clips),
        vision=vision,
        image_upload_consent=args.modality == "vision",
        media_root=args.recordings_dir,
        scenario_emotion=getattr(args, "scenario_emotion", None),
    )


def print_status(result) -> None:
    user = result.user_detection.detected_emotion if result.user_detection else "pending"
    target = result.target.target_emotion if result.target else "-"
    print(f"  user emotion: {user} | target: {target}")
    print(f"  robot: {result.reply}  (latency {result.latency:.2f}s)")


def listen_for_turn(robot, history: list[dict], detector: UserTurnCompletionDetector | None,
                    vision: VisionSource | None = None, mock: bool = False):
    """Collect fragments until the detector permits a response."""
    fragments = []
    start = end = None
    if vision:
        vision.begin_turn()
    try:
        while True:
            if mock:
                text = input("you> ").strip()
                window = None
            else:
                listen_started = utc_now()
                text = robot.listen().message
                window = (listen_started, utc_now())
            if not isinstance(text, str) or not text.strip() or text.strip() == "NOMATCH":
                if vision and not fragments:
                    vision.end_turn()
                    vision.begin_turn()
                continue
            text = text.strip()
            fragments.append(text)
            if window:
                start = start or window[0]
                end = window[1]
            pending = [{"role": "user", "content": fragment} for fragment in fragments]
            if detector is None or detector.is_user_turn_complete(history + pending):
                return " ".join(fragments), (start, end) if start and end else None
    finally:
        if vision:
            vision.end_turn()


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO)
    env_retention = os.getenv("RECORDING_RETENTION_DAYS")
    retention = args.retention_days
    if retention is None and env_retention:
        retention = int(env_retention)
    purge_expired_recordings(args.recordings_dir, retention)
    robot, backend, recorders, vision = build_components(args)
    db = ExperimentDB(args.db)
    runner = build_runner(args, db, robot, backend, recorders, on_turn=print_status, vision=vision)
    turn_detector = UserTurnCompletionDetector(backend) if args.turn_completion else None

    session_id = runner.start()
    print(f"Session {session_id} ({args.condition}, {args.modality}), participant {args.participant}")
    if runner.vision_dir:
        print(f"Vision frames sent to the model are saved in {runner.vision_dir}")
    print(f"Recording status: {runner.recording_manager.status() if runner.recording_manager else 'off'}")
    if runner.recording_manager:
        print(f"Recordings folder: {Path(args.recordings_dir) / runner.recording_manager.folder}")
    try:
        if runner.scenario:
            if args.mock:
                print(f"robot> {runner.scenario.cover_story}")
                print(f"robot> {runner.scenario.opening_line}")
            runner.opening(runner.scenario.cover_story)
            runner.opening(runner.scenario.opening_line)
        else:
            runner.opening(OPENING)
        turns = 0
        while args.max_turns is None or turns < args.max_turns:
            text, window = listen_for_turn(robot, runner.history, turn_detector, vision, args.mock)
            runner.run_turn(text, listen_window=window)
            turns += 1
    except (KeyboardInterrupt, EOFError):
        print("Ending session...")
    finally:
        runner.end()
        if runner.clips:
            print(f"{len(runner.clips)} turn clips saved in {runner.clips[0].parent}")
        if args.export_dir:
            for path in export_all(db, args.export_dir, session_id):
                print("exported", path)


if __name__ == "__main__":
    main()
