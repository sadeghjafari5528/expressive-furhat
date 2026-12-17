import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from conversation_experiment import BASELINE, EXPLICIT_TARGET
from conversation_experiment.analyze_experiment import (
    elicitation_by_emotion, elicitation_by_session, load,
)
from conversation_experiment.database import SCHEMA, ExperimentDB
from conversation_experiment.mock import FakeFrameProvider
from conversation_experiment.pipeline import DEFAULT_SYSTEM_PROMPT
from conversation_experiment.prompts import (
    ROBOT_RESPONSE_EMOTION_PROMPT, TARGET_EMOTION_SELECTION_PROMPT,
    USER_EMOTION_PROMPT, get_prompt,
)
from conversation_experiment.run_experiment import build_parser
from conversation_experiment.scenarios import counterbalanced_order, get_scenario
from conversation_experiment.tagset import EMOTIONS
from conversation_experiment.vision import VisionSource
from tests.test_emotion_pipeline import make_runner, run


@pytest.mark.parametrize("emotion", EMOTIONS)
def test_scenario_content_and_case_insensitive_lookup(emotion):
    scenario = get_scenario(emotion.swapcase())
    assert scenario.emotion == emotion
    assert scenario.cover_story and scenario.narrative_instructions and scenario.opening_line
    assert all(label.lower() not in scenario.cover_story.lower() for label in EMOTIONS)
    assert 4 <= len(scenario.turn_plan) <= 6
    assert all(scenario.turn_plan) and len(scenario.fallback_lines) == 2
    assert all(scenario.fallback_lines)
    assert scenario.max_turns == len(scenario.turn_plan) + len(scenario.fallback_lines)


def test_invalid_emotion_has_allowed_values(capsys):
    with pytest.raises(ValueError) as error:
        get_scenario("anger")
    assert all(label in str(error.value) for label in EMOTIONS)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--condition", BASELINE, "--participant", "P", "--scenario_emotion", "anger"])
    message = capsys.readouterr().err
    assert all(label in message for label in EMOTIONS)


def test_no_scenario_keeps_original_prompt_and_turns():
    runner, db, backend, robot = make_runner(BASELINE)
    run(runner, "hello", "another thought")
    assert runner.scenario is None
    chats = [call for call in backend.calls if call["kind"] == "chat"]
    assert len(chats) == 2
    assert all(call["messages"][0]["content"] == DEFAULT_SYSTEM_PROMPT for call in chats)
    assert not any(name == "say" and call["text"] != "I see, tell me more about that."
                   for name, call in robot.calls)
    assert db.query("SELECT scenario_emotion FROM experiment_sessions")[0]["scenario_emotion"] is None
    assert all(row["scenario_emotion"] is None for row in db.query("SELECT scenario_emotion FROM conversation_turns"))


@pytest.mark.parametrize("condition", [BASELINE, EXPLICIT_TARGET])
@pytest.mark.parametrize("use_vision", [False, True])
def test_scenario_guidance_never_reaches_detectors(condition, use_vision, tmp_path):
    vision = VisionSource(FakeFrameProvider(), prepare=lambda jpeg: jpeg) if use_vision else None
    runner, _, backend, _ = make_runner(
        condition, scenario_emotion="surprise", vision=vision,
        image_upload_consent=use_vision, media_root=tmp_path)
    runner.start()
    runner.opening(runner.scenario.opening_line)
    runner.run_turn("I think it is a book.")
    runner.run_turn("Maybe a drawing.")
    runner.end()
    json_calls = [call for call in backend.calls if call["kind"] == "json"]
    expected_prompts = {
        get_prompt(USER_EMOTION_PROMPT).render(),
        get_prompt(ROBOT_RESPONSE_EMOTION_PROMPT).render(),
    }
    if condition == EXPLICIT_TARGET:
        expected_prompts.add(get_prompt(TARGET_EMOTION_SELECTION_PROMPT).render())
    assert {call["system"] for call in json_calls} == expected_prompts
    for call in json_calls:
        payload = json.loads(call["user"])
        assert "scenario_emotion" not in payload
        assert "[Private conversation guidance]" not in call["user"]
        assert runner.scenario.narrative_instructions not in call["user"]
        assert runner.scenario.emotion.lower() not in call["user"].lower()
    chats = [call for call in backend.calls if call["kind"] == "chat"]
    assert all(runner.scenario.narrative_instructions in call["messages"][0]["content"] for call in chats)


@pytest.mark.parametrize("condition", [BASELINE, EXPLICIT_TARGET])
def test_fallback_only_when_unmatched_and_scenario_ends(condition):
    runner, _, backend, _ = make_runner(condition, scenario_emotion="surprise")
    run(runner, *["ordinary response"] * 7)
    chats = [call["messages"][0]["content"] for call in backend.calls if call["kind"] == "chat"]
    assert all("[Private conversation guidance]" in prompt for prompt in chats[:6])
    assert runner.scenario.fallback_lines[0] in chats[4]
    assert runner.scenario.fallback_lines[1] in chats[5]
    assert "[Private conversation guidance]" not in chats[6]

    runner, _, backend, _ = make_runner(condition, scenario_emotion="surprise")
    run(runner, *["ordinary response"] * 4, "wow", "ordinary response")
    chats = [call["messages"][0]["content"] for call in backend.calls if call["kind"] == "chat"]
    assert all("[Private conversation guidance]" not in prompt for prompt in chats[4:])


def test_migration_preserves_existing_rows_and_records_scenario(tmp_path):
    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.execute(
        "INSERT INTO experiment_sessions (session_id, participant_id, condition, session_start, consent_status) "
        "VALUES ('old', 'P', 'baseline', 'before', 'granted')")
    conn.execute(
        "INSERT INTO conversation_turns (turn_id, session_id, turn_index, timestamp, user_transcription) "
        "VALUES ('old-turn', 'old', 0, 'before', 'original')")
    conn.commit()
    conn.close()
    db = ExperimentDB(str(path))
    assert db.query("SELECT user_transcription, scenario_emotion FROM conversation_turns") == [
        {"user_transcription": "original", "scenario_emotion": None}]
    sid = db.create_session("P", BASELINE, "granted", scenario_emotion="NEUTRAL")
    db.add_turn(sid, "hello")
    assert db.query("SELECT scenario_emotion FROM experiment_sessions WHERE session_id = ?", (sid,))[0][
        "scenario_emotion"] == "Neutral"
    assert db.query("SELECT scenario_emotion FROM conversation_turns WHERE session_id = ?", (sid,))[0][
        "scenario_emotion"] == "Neutral"
    db.close()
    ExperimentDB(str(path)).close()


def test_analysis_excludes_missing_and_failed_detections():
    turns = pd.DataFrame([
        dict(session_no=1, session_id="a", scenario_emotion="Joy", user_emotion="Joy", user_status="success"),
        dict(session_no=1, session_id="a", scenario_emotion="Joy", user_emotion="Neutral", user_status="success"),
        dict(session_no=1, session_id="a", scenario_emotion="Joy", user_emotion=None, user_status="failed"),
        dict(session_no=2, session_id="b", scenario_emotion=None, user_emotion="Joy", user_status="success"),
    ])
    sessions = elicitation_by_session(turns).set_index("session_no")
    assert sessions.loc[1, "elicitation_success_rate"] == 0.5
    assert sessions.loc[1, "elicitation_valid_detections"] == 2
    assert pd.isna(sessions.loc[2, "elicitation_success_rate"])
    assert elicitation_by_emotion(turns).iloc[0]["elicitation_success_rate"] == 0.5


def test_analysis_loads_unmigrated_database(tmp_path):
    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.execute("ALTER TABLE experiment_sessions ADD COLUMN modality TEXT DEFAULT 'text'")
    conn.commit()
    conn.close()
    turns, _ = load(str(path), [], tmp_path)
    assert "scenario_emotion" in turns.columns


def test_counterbalanced_positions():
    orders = [counterbalanced_order(i) for i in range(len(EMOTIONS))]
    assert all(set(order) == set(EMOTIONS) for order in orders)
    assert all({order[index] for order in orders} == set(EMOTIONS) for index in range(len(EMOTIONS)))


@pytest.mark.parametrize("emotion", EMOTIONS)
def test_mock_cli_runs_scenario(tmp_path, emotion):
    root = Path(__file__).resolve().parent.parent
    db_path = tmp_path / "experiment.db"
    result = subprocess.run(
        [sys.executable, "-m", "conversation_experiment.run_experiment",
         "--condition", BASELINE, "--participant", "P", "--mock",
         "--db", str(db_path), "--recordings-dir", str(tmp_path / "recordings"),
         "--scenario_emotion", emotion.lower(), "--max-turns", "7"],
        input="hello\n" * 7, cwd=root, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    scenario = get_scenario(emotion)
    assert scenario.cover_story in result.stdout and scenario.opening_line in result.stdout
    assert all(beat in result.stdout for beat in scenario.turn_plan)
    if emotion != "Neutral":
        assert all(beat in result.stdout for beat in scenario.fallback_lines)
    else:
        assert all(beat not in result.stdout for beat in scenario.fallback_lines)
    db = ExperimentDB(str(db_path))
    assert db.query("SELECT scenario_emotion FROM experiment_sessions")[0]["scenario_emotion"] == emotion
    assert len(db.query("SELECT * FROM conversation_turns WHERE scenario_emotion = ?", (emotion,))) == 7
    db.close()


def test_analysis_cli_writes_scenario_rates(tmp_path):
    root = Path(__file__).resolve().parent.parent
    db_path = tmp_path / "experiment.db"
    db = ExperimentDB(str(db_path))
    runner, *_ = make_runner(BASELINE, db=db, scenario_emotion="joy")
    run(runner, "happy", "ordinary")
    db.close()
    out = tmp_path / "analysis"
    result = subprocess.run(
        [sys.executable, "-m", "conversation_experiment.analyze_experiment", "--all",
         "--db", str(db_path), "--out", str(out), "--recordings", str(tmp_path)],
        cwd=root, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    overview = pd.read_csv(out / "sessions_overview.csv")
    assert overview.loc[0, "scenario_emotion"] == "Joy"
    assert overview.loc[0, "elicitation_success_rate"] == 0.5
    pooled = pd.read_csv(out / "elicitation_by_scenario_emotion.csv")
    assert pooled.loc[0, "elicitation_success_rate"] == 0.5
