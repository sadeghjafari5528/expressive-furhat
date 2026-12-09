import json
import time

import pytest

from emotion_experiment import BASELINE, EXPLICIT_TARGET
from emotion_experiment.behavior import BehaviorExecutor
from emotion_experiment.database import ExperimentDB
from emotion_experiment.detectors import (
    RobotResponseEmotionDetector,
    TargetEmotionSelector,
    UserEmotionDetector,
)
from emotion_experiment.export import comparison_rows
from emotion_experiment.furhat_streams import FurhatRealtimeSession
from emotion_experiment.mock import FakeFrameProvider, MockLLMBackend, MockRobot
from emotion_experiment.pipeline import ConsentError, ExperimentRunner, ResponseGenerator
from emotion_experiment.vision import VisionSource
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
    return VisionSource(FakeFrameProvider(**kwargs), frames=3, prepare=lambda jpeg: jpeg)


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
    assert image_count(call) == 3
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
    assert len(rows) == 6 and {r["status"] for r in rows} == {"sent"}
    assert rows[0]["model_name"] == "mock-llm" and rows[0]["image_detail"] == "low"
    folder = tmp_path / "1" / "vision"
    assert sorted(p.name for p in folder.iterdir()) == [
        f"turn_00{t}_{k}.jpg" for t in (1, 2) for k in (1, 2, 3)]
    session = runner.db.query("SELECT modality, image_upload_consent FROM experiment_sessions")[0]
    assert session == {"modality": "vision", "image_upload_consent": 1}
    assert comparison_rows(runner.db)[0]["modality"] == "vision"


def test_vision_requires_image_upload_consent(tmp_path):
    with pytest.raises(ConsentError, match="image_upload_consent"):
        runner_for(BASELINE, source(), tmp_path, consent=False)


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
    vision = VisionSource(session, frames=3, span=5.0, prepare=lambda jpeg: jpeg)
    video = session.camera(decoder=lambda j: j)
    vision.start()
    video.open()
    time.sleep(0.4)
    frames = vision.capture()
    assert 1 <= len(frames) <= 3 and frames[0].jpeg == b"jpeg-bytes"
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

    from emotion_experiment.vision import opencv_prepare

    image = np.zeros((100, 1000, 3), np.uint8)
    image[:, :500] = (0, 0, 255)  # red on the left of the mirrored robot image
    _, jpeg = cv2.imencode(".jpg", image)
    out = cv2.imdecode(np.frombuffer(opencv_prepare(jpeg.tobytes(), 500), np.uint8), cv2.IMREAD_COLOR)
    assert out.shape[:2] == (50, 500)
    assert out[25, 450][2] > 200 and out[25, 50][2] < 60  # red is now on the right
