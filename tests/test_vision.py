import json
import time
import asyncio
import base64

import pytest

from conversation_experiment import BASELINE, EXPLICIT_TARGET
from conversation_experiment.behavior import BehaviorExecutor
from conversation_experiment.database import ExperimentDB
from conversation_experiment.detectors import (
    RobotResponseEmotionDetector,
    TargetEmotionSelector,
    UserEmotionDetector,
)
from conversation_experiment.export import comparison_rows
from conversation_experiment.furhat_streams import FurhatRealtimeSession
from conversation_experiment.mock import FakeFrameProvider, MockLLMBackend, MockRobot
from conversation_experiment.pipeline import ConsentError, ExperimentRunner, ResponseGenerator
from conversation_experiment.run_experiment import build_components, build_parser, build_runner
from conversation_experiment.vision import VisionSource
from tests.test_furhat_streams import FakeRealtimeClient


def runner_for(condition, vision, tmp_path, backend=None, consent=True, **kwargs):
    backend = backend or MockLLMBackend()
    robot = MockRobot()
    explicit = condition == EXPLICIT_TARGET
    runner = ExperimentRunner(
        db=ExperimentDB(":memory:"), condition=condition, robot=robot,
        generator=ResponseGenerator(backend), user_detector=UserEmotionDetector(backend),
        robot_detector=RobotResponseEmotionDetector(backend),
        selector=TargetEmotionSelector(backend) if explicit else None,
        executor=BehaviorExecutor(robot) if explicit else None,
        participant_id="P", consent_status="granted", vision=vision,
        image_upload_consent=consent, media_root=tmp_path, notifier=lambda m: None, **kwargs)
    return runner, backend, robot


def source(**kwargs):
    return VisionSource(FakeFrameProvider(**kwargs), prepare=lambda jpeg: jpeg)


def chat_calls(backend):
    return [c for c in backend.calls if c["kind"] == "chat"]


def image_count(call):
    content = call["messages"][-1]["content"]
    return sum(part["type"] == "image_url" for part in content) if isinstance(content, list) else 0


@pytest.mark.parametrize("condition", [BASELINE, EXPLICIT_TARGET])
def test_vision_scenarios_send_frames_with_the_user_message(condition, tmp_path):
    runner, backend, _ = runner_for(condition, source(), tmp_path)
    runner.start()
    runner.run_turn("what do you see?")
    runner.end()
    call = chat_calls(backend)[0]
    assert image_count(call) == 1
    assert "[Vision]" in call["messages"][0]["content"]
    part = call["messages"][-1]["content"][1]
    assert part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert part["image_url"]["detail"] == "low"
    # target emotion appears in the prompt only in the explicit condition
    assert ("Target emotion" in call["messages"][0]["content"]) == (condition == EXPLICIT_TARGET)


@pytest.mark.parametrize("condition", [BASELINE, EXPLICIT_TARGET])
def test_text_scenarios_never_send_images(condition, tmp_path):
    runner, backend, _ = runner_for(condition, None, tmp_path)
    runner.start()
    runner.run_turn("hello")
    runner.end()
    call = chat_calls(backend)[0]
    assert image_count(call) == 0 and isinstance(call["messages"][-1]["content"], str)
    assert "[Vision]" not in call["messages"][0]["content"]
    assert not any("image_url" in json.dumps(c) for c in backend.calls)  # detectors are text only


def test_detectors_stay_text_only_in_the_vision_modality(tmp_path):
    runner, backend, _ = runner_for(EXPLICIT_TARGET, source(), tmp_path)
    runner.start()
    runner.run_turn("hi")
    runner.end()
    assert all("image_url" not in json.dumps(c) for c in backend.calls if c["kind"] == "json")


def test_history_keeps_text_only_and_frames_are_stored_and_logged(tmp_path):
    runner, backend, _ = runner_for(BASELINE, source(), tmp_path)
    runner.start()
    runner.run_turn("first")
    runner.run_turn("second")
    runner.end()
    assert all(isinstance(m["content"], str) for m in chat_calls(backend)[1]["messages"][:-1])
    rows = runner.db.query("SELECT * FROM vision_inputs ORDER BY captured_at, frame_index")
    assert len(rows) == 2 and {r["status"] for r in rows} == {"sent"}
    assert rows[0]["model_name"] == "mock-llm" and rows[0]["image_detail"] == "low"
    folder = tmp_path / "1" / "vision"
    assert sorted(p.name for p in folder.iterdir()) == [
        f"turn_00{t}_1.jpg" for t in (1, 2)]
    session = runner.db.query("SELECT modality, image_upload_consent FROM experiment_sessions")[0]
    assert session == {"modality": "vision", "image_upload_consent": 1}
    assert comparison_rows(runner.db)[0]["modality"] == "vision"


def test_vision_requires_image_upload_consent(tmp_path):
    with pytest.raises(ConsentError, match="image_upload_consent"):
        runner_for(BASELINE, source(), tmp_path, consent=False)


def test_vision_cli_runs_without_consent_flags(tmp_path):
    args = build_parser().parse_args([
        "--condition", EXPLICIT_TARGET, "--participant", "P", "--modality", "vision",
        "--mock", "--recordings-dir", str(tmp_path),
    ])
    robot, backend, _, vision = build_components(args)
    db = ExperimentDB(":memory:")
    runner = build_runner(args, db, robot, backend, [], vision=vision)
    runner.start()
    runner.run_turn("hello")
    runner.end()
    assert image_count(chat_calls(backend)[0]) == 1
    assert db.query("SELECT consent_status, image_upload_consent FROM experiment_sessions")[0] == {
        "consent_status": "granted", "image_upload_consent": 1}
    db.close()


def test_missing_camera_frames_fall_back_to_text_and_are_recorded(tmp_path):
    alerts = []
    runner, backend, _ = runner_for(BASELINE, source(available=False), tmp_path)
    runner.notifier = alerts.append
    runner.start()
    result = runner.run_turn("hello")
    runner.end()
    assert result.reply and image_count(chat_calls(backend)[0]) == 0
    row = runner.db.query("SELECT status, error FROM vision_inputs")[0]
    assert row["status"] == "unavailable" and alerts


def test_rejected_images_fall_back_to_text_and_are_recorded(tmp_path):
    class RejectsImages(MockLLMBackend):
        def chat(self, messages, temperature=0.7):
            if isinstance(messages[-1]["content"], list):
                raise RuntimeError("model does not accept images")
            return super().chat(messages, temperature)

    runner, backend, _ = runner_for(BASELINE, source(), tmp_path, backend=RejectsImages())
    runner.start()
    result = runner.run_turn("hello")
    runner.end()
    assert result.reply == "I see, tell me more about that."
    statuses = {r["status"] for r in runner.db.query("SELECT status FROM vision_inputs")}
    assert statuses == {"sent", "failed"}


def test_robot_camera_is_shared_between_recording_and_vision():
    FakeRealtimeClient.instances.clear()
    session = FurhatRealtimeSession("h", client_factory=FakeRealtimeClient, camera_fps=50)
    vision = VisionSource(session, prepare=lambda jpeg: jpeg)
    video = session.camera(decoder=lambda j: j)
    vision.start()
    video.open()
    time.sleep(0.4)
    frames = vision.capture()
    assert len(frames) == 1 and frames[0].jpeg == b"jpeg-bytes"
    client = FakeRealtimeClient.instances[0]
    assert client.requests.count(("camera_start", None)) == 1  # one subscription for both users
    video.close()
    assert ("camera_stop",) not in client.requests  # vision still needs the camera
    vision.stop()
    assert ("camera_stop",) in client.requests and not client.is_connected


def test_recent_frames_are_spread_over_the_window_and_stale_streams_are_empty():
    session = FurhatRealtimeSession("h")
    assert session.recent_jpegs(3, 3) == []
    for i in range(10):
        session.frames.append((100.0 + i * 0.5, bytes([i])))
    session.last_frame_monotonic = time.monotonic()
    picked = [f[1][0] for f in session.recent_jpegs(span=3.0, count=3)]
    assert picked[-1] == 9 and picked == sorted(picked) and len(picked) == 3
    session.last_frame_monotonic = time.monotonic() - 60
    assert session.recent_jpegs(3, 3) == []


@pytest.mark.parametrize(
    ("duration", "expected"),
    [(0.5, [0]), (3.2, [0, 1, 2, 3]), (10.0, list(range(10))),
     (10.1, list(range(10))),
     (25.0, [0, 3, 5, 8, 10, 13, 15, 18, 20, 23])],
)
def test_turn_frames_cover_the_full_listening_window(duration, expected):
    class TimedProvider(FakeFrameProvider):
        def end_vision_turn(self):
            return duration, [(i + 0.1, f"time-{i}", bytes([i]))
                              for i in range(int(duration) + 1) if i + 0.1 < duration]

    vision = VisionSource(TimedProvider(), prepare=lambda jpeg: jpeg)
    vision.begin_turn()
    vision.end_turn()
    frames = vision.capture()
    assert [frame.jpeg[0] for frame in frames] == expected
    assert [frame.captured_at for frame in frames] == [f"time-{i}" for i in expected]


def test_missing_time_slots_do_not_reuse_frames():
    class SparseProvider(FakeFrameProvider):
        def end_vision_turn(self):
            return 20.0, [(0.1, "first", b"a"), (19.1, "last", b"b")]

    vision = VisionSource(SparseProvider(), prepare=lambda jpeg: jpeg)
    vision.begin_turn()
    vision.end_turn()
    assert [frame.jpeg for frame in vision.capture()] == [b"a", b"b"]


def test_long_turn_images_are_sent_and_logged(tmp_path):
    class LongTurnProvider(FakeFrameProvider):
        def end_vision_turn(self):
            return 25.0, [(i + 0.1, f"time-{i:02}", bytes([i])) for i in range(25)]

    vision = VisionSource(LongTurnProvider(), prepare=lambda jpeg: jpeg)
    runner, backend, _ = runner_for(BASELINE, vision, tmp_path)
    runner.start()
    vision.begin_turn()
    vision.end_turn()
    runner.run_turn("hello")
    runner.end()
    assert image_count(chat_calls(backend)[0]) == 10
    rows = runner.db.query("SELECT captured_at FROM vision_inputs ORDER BY frame_index")
    assert [row["captured_at"] for row in rows] == [
        f"time-{i:02}" for i in (0, 3, 5, 8, 10, 13, 15, 18, 20, 23)]


def test_empty_turn_does_not_use_earlier_camera_frames():
    class EmptyTurnProvider(FakeFrameProvider):
        def end_vision_turn(self):
            return 1.0, []

    vision = VisionSource(EmptyTurnProvider(), prepare=lambda jpeg: jpeg)
    vision.begin_turn()
    vision.end_turn()
    assert vision.capture() == []


def test_long_turn_survives_recent_frame_buffer_limit(monkeypatch):
    session = FurhatRealtimeSession("h")
    clock = [100.0]
    monkeypatch.setattr("conversation_experiment.furhat_streams.time.monotonic", lambda: clock[0])
    vision = VisionSource(session, prepare=lambda jpeg: jpeg)
    vision.begin_turn()

    async def stream():
        for i in range(300):
            clock[0] = 100.0 + i / 10
            await session._on_camera({
                "timestamp": 1000 + i / 10,
                "image": base64.b64encode(str(i).encode()).decode(),
            })

    asyncio.run(stream())
    clock[0] = 130.0
    vision.end_turn()
    assert len(session.frames) == 240
    assert [int(frame.jpeg) for frame in vision.capture()] == list(range(0, 300, 30))


def test_database_migration_adds_modality_to_an_old_file(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE experiment_sessions (session_id TEXT PRIMARY KEY, participant_id TEXT, "
                 "condition TEXT, session_start TEXT, session_end TEXT, robot_id TEXT, "
                 "software_version TEXT, consent_status TEXT)")
    conn.execute("INSERT INTO experiment_sessions VALUES ('s','P','baseline','t',NULL,'r','v','granted')")
    conn.commit(), conn.close()
    db = ExperimentDB(str(path))
    assert db.query("SELECT modality, image_upload_consent FROM experiment_sessions") == [
        {"modality": "text", "image_upload_consent": 0}]
    db.create_session("P2", BASELINE, "granted", modality="vision", image_upload_consent=True)


def test_opencv_prepare_unmirrors_and_downscales():
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    from conversation_experiment.vision import opencv_prepare

    image = np.zeros((100, 1000, 3), np.uint8)
    image[:, :500] = (0, 0, 255)  # red on the left of the mirrored robot image
    _, jpeg = cv2.imencode(".jpg", image)
    out = cv2.imdecode(np.frombuffer(opencv_prepare(jpeg.tobytes(), 500), np.uint8), cv2.IMREAD_COLOR)
    assert out.shape[:2] == (50, 500)
    assert out[25, 450][2] > 200 and out[25, 50][2] < 60  # red is now on the right
