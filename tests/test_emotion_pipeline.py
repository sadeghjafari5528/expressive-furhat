import csv
import json
import os
import sqlite3
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from conversation_experiment import BASELINE, EXPLICIT_TARGET
from conversation_experiment.behavior import BehaviorExecutor
from conversation_experiment.database import ExperimentDB
from conversation_experiment.detectors import (
    RobotResponseEmotionDetector,
    TargetEmotionSelector,
    UserEmotionDetector,
)
from conversation_experiment.export import comparison_rows, export_all, session_json, summary_report
from conversation_experiment.llm import LLMError
from conversation_experiment.mock import (
    FakeAudioSource,
    FakeFrameSource,
    FakeVideoWriter,
    MockLLMBackend,
    MockRobot,
)
from conversation_experiment.pipeline import ConsentError, ExperimentRunner, ResponseGenerator
from conversation_experiment.recording import (
    AudioRecorder,
    RecordingManager,
    VideoRecorder,
    purge_expired_recordings,
)
from conversation_experiment.tagset import EMOTIONS


@pytest.mark.parametrize("as_module", [False, True])
@pytest.mark.parametrize(("script", "expected_option"), [
    ("run_experiment", "--participant"),
    ("analyze_experiment", "--sessions"),
    ("analyze_human_eval", "--annotations"),
])
def test_experiment_cli_launches_without_pythonpath(tmp_path, as_module, script, expected_option):
    root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    if as_module:
        command = [sys.executable, "-m", f"conversation_experiment.{script}", "--help"]
        cwd = root
    else:
        command = [sys.executable, str(root / "conversation_experiment" / f"{script}.py"), "--help"]
        cwd = tmp_path
    result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert expected_option in result.stdout


def test_human_eval_uses_package_tagset_even_if_top_level_tagset_exists():
    root = Path(__file__).resolve().parent.parent
    code = (
        "import sys, types; "
        "sys.modules['tagset'] = types.SimpleNamespace(EMOTIONS=['wrong']); "
        "from conversation_experiment.analyze_human_eval import EMOTIONS; "
        "assert 'Joy' in EMOTIONS and 'wrong' not in EMOTIONS"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def make_runner(condition, db=None, backend=None, robot=None, recorders=None, **kwargs):
    db = db or ExperimentDB(":memory:")
    backend = backend or MockLLMBackend()
    robot = robot or MockRobot()
    explicit = condition == EXPLICIT_TARGET
    alerts = []
    runner = ExperimentRunner(
        db=db, condition=condition, robot=robot,
        generator=ResponseGenerator(backend),
        user_detector=UserEmotionDetector(backend),
        robot_detector=RobotResponseEmotionDetector(backend),
        selector=TargetEmotionSelector(backend) if explicit else None,
        executor=BehaviorExecutor(robot) if explicit else None,
        recording_manager=RecordingManager(db, recorders) if recorders else None,
        participant_id="P01", consent_status="granted",
        notifier=alerts.append, **kwargs,
    )
    runner.alerts = alerts
    return runner, db, backend, robot


def run(runner, *texts):
    runner.start()
    results = [runner.run_turn(t) for t in texts]
    runner.end()
    return results


def test_baseline_never_receives_or_selects_a_target_emotion():
    runner, db, backend, robot = make_runner(BASELINE)
    run(runner, "I'm so disappointed", "wow that is amazing")

    assert db.query("SELECT * FROM target_emotions") == []
    assert ("react_to_text", {"text": "I'm so disappointed", "emotion": None}) in robot.calls
    assert not any(name in ("gesture", "set_led") for name, _ in robot.calls)
    chats = [c for c in backend.calls if c["kind"] == "chat"]
    assert chats and all("Target emotion" not in c["messages"][0]["content"] for c in chats)
    # Detectors 1 and 2 still ran and were stored for every turn.
    kinds = db.query("SELECT detector_type, COUNT(*) AS n FROM emotion_detections GROUP BY detector_type")
    assert {k["detector_type"]: k["n"] for k in kinds} == {"user": 2, "robot_response": 2}


def test_baseline_rejects_target_selection_components():
    backend, robot = MockLLMBackend(), MockRobot()
    with pytest.raises(ValueError, match="baseline"):
        ExperimentRunner(
            db=ExperimentDB(":memory:"), condition=BASELINE, robot=robot,
            generator=ResponseGenerator(backend), user_detector=UserEmotionDetector(backend),
            robot_detector=RobotResponseEmotionDetector(backend),
            selector=TargetEmotionSelector(backend), participant_id="P", consent_status="granted",
        )


def test_explicit_target_condition_passes_target_to_generation_and_robot():
    runner, db, backend, robot = make_runner(EXPLICIT_TARGET)
    (result,) = run(runner, "I'm so disappointed")

    assert result.user_detection.detected_emotion == "Disappointment"
    assert result.target.target_emotion == "Contentment"
    assert "target number 4" in result.reply  # generator saw the explicit target (Contentment)
    assert ("react_to_text", {"text": "I'm so disappointed", "emotion": "Contentment"}) in robot.calls
    assert ("gesture", {"name": "Smile", "blocking": False}) in robot.calls
    target_row = db.query("SELECT * FROM target_emotions")[0]
    assert target_row["target_emotion"] == "Contentment"
    assert target_row["selection_model"] == "mock-llm" and target_row["prompt_version"]


def test_robot_detector_is_independent_of_the_target():
    runner, db, backend, _ = make_runner(EXPLICIT_TARGET)
    run(runner, "I'm so disappointed")
    robot_call = next(
        c for c in backend.calls
        if c["kind"] == "json" and "robot_response" in json.loads(c["user"])
    )
    assert set(json.loads(robot_call["user"])) == {"robot_response", "conversation_history"}
    assert "target_emotion" not in robot_call["user"]
    # Three variables are stored separately, robot emotion comes from Detector 2's own judgement.
    (row,) = comparison_rows(db)
    assert row["target_emotion"] == "Contentment"
    assert row["robot_emotion"] == "Neutral"  # reply text carries no keyword; not copied from target
    assert row["user_emotion"] == "Disappointment"


def test_database_links_turn_to_detections_behaviors_and_utc_timestamps():
    runner, db, *_ = make_runner(EXPLICIT_TARGET)
    run(runner, "hello there")
    turn = db.query("SELECT * FROM conversation_turns")[0]
    assert turn["robot_response_text"] and turn["processing_time"] > 0
    for table in ("emotion_detections", "target_emotions", "robot_behaviors"):
        assert {r["turn_id"] for r in db.query(f"SELECT turn_id FROM {table}")} == {turn["turn_id"]}
    session = db.query("SELECT * FROM experiment_sessions")[0]
    assert session["condition"] == EXPLICIT_TARGET and session["session_end"]
    assert turn["timestamp"].endswith("+00:00") and session["session_start"].endswith("+00:00")
    assert json.loads(turn["conversation_history_reference"]) == []


def test_turn_history_reference_and_no_overwrite_of_finalized_turn():
    runner, db, *_ = make_runner(BASELINE)
    run(runner, "one", "two")
    turns = db.query("SELECT * FROM conversation_turns ORDER BY turn_index")
    assert json.loads(turns[1]["conversation_history_reference"]) == [turns[0]["turn_id"]]
    db.finalize_turn(turns[0]["turn_id"], "OVERWRITE", 0.0)
    assert db.query("SELECT robot_response_text FROM conversation_turns WHERE turn_index = 0")[0][
        "robot_response_text"] != "OVERWRITE"


def test_database_rejects_labels_outside_the_tagset():
    db = ExperimentDB(":memory:")
    sid = db.create_session("P", BASELINE, "granted")
    turn_id, _ = db.add_turn(sid, "hi")
    with pytest.raises(sqlite3.IntegrityError):
        db.add_behavior(turn_id, BASELINE, "Sadness", "x", None, True)


def test_detector_failures_are_stored_explicitly_not_as_neutral():
    backend = MockLLMBackend(fail_json=True)
    runner, db, *_ = make_runner(EXPLICIT_TARGET, backend=backend)
    (result,) = run(runner, "hello")
    rows = db.query("SELECT detected_emotion, success_status, error FROM emotion_detections")
    assert {r["success_status"] for r in rows} == {"failed"}
    assert all(r["detected_emotion"] is None and r["error"] for r in rows)
    assert result.reply  # the conversation continued
    assert db.query("SELECT robot_response_text FROM conversation_turns")[0]["robot_response_text"]


def test_target_selection_failure_uses_configurable_fallback_and_logs_it():
    class FailingSelectorBackend(MockLLMBackend):
        def complete_json(self, system, user):
            if "user_emotion" in json.loads(user):
                self.calls.append({"kind": "json", "user": user})
                raise LLMError("down")
            return super().complete_json(system, user)

    runner, db, _, robot = make_runner(EXPLICIT_TARGET, backend=FailingSelectorBackend(),
                                       fallback_target="Contentment")
    run(runner, "hi")
    row = db.query("SELECT * FROM target_emotions")[0]
    assert row["success_status"] == "failed" and row["fallback_used"] == 1
    assert row["target_emotion"] == "Contentment" and "FALLBACK" in row["selection_reason"]
    assert any("fallback" in a for a in runner.alerts)

    runner, db, _, robot = make_runner(EXPLICIT_TARGET, backend=FailingSelectorBackend(),
                                       fallback_target=None)
    run(runner, "hi")
    assert db.query("SELECT target_emotion FROM target_emotions")[0]["target_emotion"] is None
    assert ("react_to_text", {"text": "hi", "emotion": None}) in robot.calls


def test_robot_behavior_failure_is_recorded_and_interaction_continues():
    runner, db, _, robot = make_runner(EXPLICIT_TARGET, robot=MockRobot(fail_gesture=True))
    (result,) = run(runner, "so happy")
    failed = db.query("SELECT * FROM robot_behaviors WHERE execution_status = 'failed'")
    assert failed and "mock gesture failure" in failed[0]["error"]
    assert failed[0]["commanded_emotion"] == "Joy"
    assert any("behaviour failed" in a for a in runner.alerts)
    assert result.reply


def test_speech_failure_is_recorded():
    runner, db, *_ = make_runner(BASELINE, robot=MockRobot(fail_say=True))
    run(runner, "hi")
    rows = db.query("SELECT * FROM robot_behaviors WHERE executed_behavior = 'say'")
    assert rows[0]["execution_status"] == "failed"


def test_recording_requires_consent():
    db, backend, robot = ExperimentDB(":memory:"), MockLLMBackend(), MockRobot()
    with pytest.raises(ConsentError):
        ExperimentRunner(
            db=db, condition=BASELINE, robot=robot, generator=ResponseGenerator(backend),
            user_detector=UserEmotionDetector(backend),
            robot_detector=RobotResponseEmotionDetector(backend),
            recording_manager=RecordingManager(db, [AudioRecorder(FakeAudioSource(), ".")]),
            participant_id="P", consent_status="pending",
        )


def video(tmp_path, **kw):
    return VideoRecorder(FakeFrameSource(**kw), tmp_path, fps=200, writer_factory=FakeVideoWriter,
                         reconnect_attempts=1, reconnect_delay=0.01)


def audio(tmp_path, **kw):
    return AudioRecorder(FakeAudioSource(**kw), tmp_path, reconnect_attempts=1, reconnect_delay=0.01)


def test_session_records_video_and_audio_linked_to_the_session(tmp_path):
    runner, db, *_ = make_runner(EXPLICIT_TARGET, recorders=[video(tmp_path), audio(tmp_path)])
    run(runner, "hello", "wow")
    session_id = db.query("SELECT session_id FROM experiment_sessions")[0]["session_id"]
    rows = db.query("SELECT * FROM media_recordings ORDER BY media_type")
    assert [r["media_type"] for r in rows] == ["audio", "video"]
    for row in rows:
        assert row["session_id"] == session_id and row["turn_id"] is None
        assert row["recording_status"] == "completed" and row["duration"] > 0
        assert "/1/" in row["file_path"]
        assert (tmp_path / "1").is_dir()
    wav_path = next(r["file_path"] for r in rows if r["media_type"] == "audio")
    with wave.open(wav_path) as wav:
        assert wav.getframerate() == 8000 and wav.getnframes() > 0
    sidecar = wav_path.replace(".wav", ".timestamps.csv")
    assert len(list(csv.DictReader(open(sidecar)))) > 0


def test_recording_failures_notify_experimenter_and_are_stored(tmp_path):
    alerts = []
    recorder = video(tmp_path, fail_after=3)
    recorder.notifier = alerts.append
    unavailable = audio(tmp_path, fail_open=True)
    unavailable.notifier = alerts.append
    runner, db, *_ = make_runner(BASELINE, recorders=[recorder, unavailable])
    runner.start()
    runner.run_turn("hi")
    import time
    time.sleep(0.3)
    runner.end()
    statuses = {r["media_type"]: r for r in db.query("SELECT * FROM media_recordings")}
    assert statuses["video"]["recording_status"] == "failed" and "disconnected" in statuses["video"]["error"]
    assert statuses["audio"]["recording_status"] == "failed"
    assert len(alerts) == 2
    assert db.query("SELECT COUNT(*) AS n FROM conversation_turns")[0]["n"] == 1  # data not lost


def test_purge_expired_recordings(tmp_path):
    import os
    from datetime import datetime, timedelta, timezone

    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir(), new.mkdir()
    ten_days_ago = (datetime.now(timezone.utc) - timedelta(days=10)).timestamp()
    os.utime(old, (ten_days_ago, ten_days_ago))
    assert purge_expired_recordings(tmp_path, None) == []
    assert purge_expired_recordings(tmp_path, 5) == [str(old)]
    assert new.exists() and not old.exists()


def test_export_produces_comparison_ready_files(tmp_path):
    db = ExperimentDB(":memory:")
    for condition in (BASELINE, EXPLICIT_TARGET):
        runner, *_ = make_runner(condition, db=db, recorders=[audio(tmp_path / "rec")])
        run(runner, "I'm disappointed", "huh?")
    written = {p.name for p in export_all(db, tmp_path / "out")}
    assert {"conversation_turns.csv", "user_emotions.csv", "robot_emotions.csv",
            "target_emotions.csv", "robot_behaviors.csv", "comparison_dataset.csv",
            "session_summaries.json"} <= written
    rows = list(csv.DictReader(open(tmp_path / "out" / "comparison_dataset.csv")))
    assert len(rows) == 4
    assert list(rows[0]) == [
        "session_id", "participant_id", "condition", "modality", "turn_id", "turn_index",
        "user_emotion", "target_emotion", "robot_emotion", "target_intensity",
        "robot_intensity", "user_detection_confidence", "robot_detection_confidence",
        "user_detection_status", "target_status", "robot_detection_status", "response_latency",
    ]
    by_condition = {r["condition"]: r for r in rows}
    assert by_condition[BASELINE]["target_emotion"] == ""
    assert by_condition[EXPLICIT_TARGET]["target_emotion"] in EMOTIONS
    assert all(r["user_emotion"] in EMOTIONS and r["robot_emotion"] in EMOTIONS for r in rows)

    session_id = rows[0]["session_id"]
    payload = session_json(db, session_id)
    assert len(payload["turns"]) == 2
    offsets = payload["turns"][0]["recording_offsets"]
    assert len(offsets) == 1 and all(isinstance(v, float) for v in offsets.values())
    assert summary_report(db, session_id)["turns"] == 2


def test_session_folders_are_numbered_1_2_3(tmp_path):
    (tmp_path / "old-uuid-folder").mkdir()  # non-numeric folders are ignored
    db = ExperimentDB(":memory:")
    for _ in range(3):
        manager = RecordingManager(db, [audio(tmp_path)])
        manager.start(db.create_session("P", BASELINE, "granted"))
        manager.stop()
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.isdigit()) == ["1", "2", "3"]
