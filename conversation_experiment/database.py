"""SQLite persistence for experiment sessions.

Design rules: append-only records, UTC ISO-8601 timestamps, UUID identifiers,
original detector outputs preserved, failures stored explicitly (never replaced
by Neutral). The only updates are one-time completion of fields that are unknown
at insertion time (turn reply, session end, recording end).
"""

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone

from conversation_experiment import CONDITIONS
from conversation_experiment.detectors import DetectionResult, TargetSelectionResult
from conversation_experiment.tagset import EMOTIONS, validate_label

CONSENT_STATUSES = ("granted", "not_granted", "pending")
MODALITIES = ("text", "vision")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return uuid.uuid4().hex


def _in(values) -> str:
    return ", ".join(f"'{v}'" for v in values)


SCHEMA = f"""
CREATE TABLE IF NOT EXISTS experiment_sessions (
    session_id TEXT PRIMARY KEY,
    participant_id TEXT NOT NULL,
    condition TEXT NOT NULL CHECK (condition IN ({_in(CONDITIONS)})),
    session_start TEXT NOT NULL,
    session_end TEXT,
    robot_id TEXT,
    software_version TEXT,
    consent_status TEXT NOT NULL CHECK (consent_status IN ({_in(CONSENT_STATUSES)}))
);
CREATE TABLE IF NOT EXISTS conversation_turns (
    turn_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES experiment_sessions(session_id),
    turn_index INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    user_transcription TEXT NOT NULL,
    robot_response_text TEXT,
    conversation_history_reference TEXT,
    processing_time REAL,
    UNIQUE (session_id, turn_index)
);
CREATE TABLE IF NOT EXISTS emotion_detections (
    detection_id TEXT PRIMARY KEY,
    turn_id TEXT NOT NULL REFERENCES conversation_turns(turn_id),
    detector_type TEXT NOT NULL CHECK (detector_type IN ('user', 'robot_response')),
    detected_emotion TEXT CHECK (detected_emotion IS NULL OR detected_emotion IN ({_in(EMOTIONS)})),
    intensity REAL,
    confidence REAL,
    uncertain INTEGER,
    explanation TEXT,
    evidence TEXT,
    model_name TEXT,
    prompt_version TEXT,
    processing_time REAL,
    success_status TEXT NOT NULL CHECK (success_status IN ('success', 'failed')),
    raw_output TEXT,
    error TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS target_emotions (
    target_id TEXT PRIMARY KEY,
    turn_id TEXT NOT NULL REFERENCES conversation_turns(turn_id),
    target_emotion TEXT CHECK (target_emotion IS NULL OR target_emotion IN ({_in(EMOTIONS)})),
    target_intensity REAL,
    confidence REAL,
    selection_reason TEXT,
    selection_model TEXT,
    prompt_version TEXT,
    success_status TEXT NOT NULL CHECK (success_status IN ('success', 'failed')),
    fallback_used INTEGER NOT NULL DEFAULT 0,
    raw_output TEXT,
    error TEXT,
    processing_time REAL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS robot_behaviors (
    behavior_id TEXT PRIMARY KEY,
    turn_id TEXT NOT NULL REFERENCES conversation_turns(turn_id),
    condition TEXT NOT NULL CHECK (condition IN ({_in(CONDITIONS)})),
    commanded_emotion TEXT CHECK (commanded_emotion IS NULL OR commanded_emotion IN ({_in(EMOTIONS)})),
    executed_behavior TEXT,
    command_payload TEXT,
    execution_status TEXT NOT NULL CHECK (execution_status IN ('success', 'failed')),
    error TEXT,
    execution_timestamp TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS media_recordings (
    recording_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES experiment_sessions(session_id),
    turn_id TEXT REFERENCES conversation_turns(turn_id),
    media_type TEXT NOT NULL CHECK (media_type IN ('video', 'audio')),
    file_path TEXT NOT NULL,
    start_timestamp TEXT NOT NULL,
    end_timestamp TEXT,
    duration REAL,
    recording_status TEXT NOT NULL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS vision_inputs (
    vision_id TEXT PRIMARY KEY,
    turn_id TEXT NOT NULL REFERENCES conversation_turns(turn_id),
    frame_index INTEGER NOT NULL,
    file_path TEXT,
    captured_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('sent', 'unavailable', 'failed')),
    model_name TEXT,
    image_detail TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS turn_segments (
    segment_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES experiment_sessions(session_id),
    turn_id TEXT REFERENCES conversation_turns(turn_id),
    speaker TEXT NOT NULL CHECK (speaker IN ('user', 'robot')),
    text TEXT NOT NULL,
    start_timestamp TEXT NOT NULL,
    end_timestamp TEXT NOT NULL,
    sequence INTEGER,
    clip_path TEXT,
    clip_start TEXT,
    clip_end TEXT,
    clip_status TEXT NOT NULL DEFAULT 'pending',
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_turns_session ON conversation_turns(session_id);
CREATE INDEX IF NOT EXISTS idx_detections_turn ON emotion_detections(turn_id);
"""

TABLES = (
    "experiment_sessions",
    "conversation_turns",
    "emotion_detections",
    "target_emotions",
    "robot_behaviors",
    "media_recordings",
    "turn_segments",
    "vision_inputs",
)


class ExperimentDB:
    """Thread-safe SQLite wrapper (use ``":memory:"`` for tests)."""

    def __init__(self, path: str = "experiment.db"):
        self.path = path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._migrate()
            self._conn.commit()

    def _migrate(self) -> None:
        """Add columns introduced after a database file was first created."""
        columns = {row["name"] for row in self._conn.execute("PRAGMA table_info(experiment_sessions)")}
        if "modality" not in columns:
            self._conn.execute(
                "ALTER TABLE experiment_sessions ADD COLUMN modality TEXT NOT NULL DEFAULT 'text'")
        if "image_upload_consent" not in columns:
            self._conn.execute(
                "ALTER TABLE experiment_sessions ADD COLUMN image_upload_consent INTEGER NOT NULL DEFAULT 0")
        for table in ("experiment_sessions", "conversation_turns"):
            columns = {row["name"] for row in self._conn.execute(f"PRAGMA table_info({table})")}
            if "scenario_emotion" not in columns:
                self._conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN scenario_emotion TEXT "
                    f"CHECK (scenario_emotion IS NULL OR scenario_emotion IN ({_in(EMOTIONS)}))")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cursor = self._conn.execute(sql, params)
            self._conn.commit()
            return cursor

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(row) for row in self._conn.execute(sql, params).fetchall()]

    def create_session(
        self,
        participant_id: str,
        condition: str,
        consent_status: str,
        robot_id: str | None = None,
        software_version: str | None = None,
        modality: str = "text",
        image_upload_consent: bool = False,
        scenario_emotion: str | None = None,
    ) -> str:
        if modality not in MODALITIES:
            raise ValueError(f"Unknown modality {modality!r}; choose from {MODALITIES}")
        if scenario_emotion is not None:
            scenario_emotion = validate_label(scenario_emotion)
        session_id = new_id()
        self._execute(
            "INSERT INTO experiment_sessions (session_id, participant_id, condition, session_start, "
            "session_end, robot_id, software_version, consent_status, modality, image_upload_consent, scenario_emotion) "
            "VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?)",
            (session_id, participant_id, condition, utc_now(), robot_id,
             software_version, consent_status, modality, int(image_upload_consent), scenario_emotion),
        )
        return session_id

    def end_session(self, session_id: str) -> None:
        self._execute(
            "UPDATE experiment_sessions SET session_end = ? "
            "WHERE session_id = ? AND session_end IS NULL",
            (utc_now(), session_id),
        )

    def add_turn(self, session_id: str, user_transcription: str) -> tuple[str, int]:
        """Insert a turn; returns (turn_id, turn_index)."""
        with self._lock:
            previous = self.query(
                "SELECT turn_id FROM conversation_turns WHERE session_id = ? "
                "ORDER BY turn_index",
                (session_id,),
            )
            turn_id, index = new_id(), len(previous)
            self._execute(
                "INSERT INTO conversation_turns (turn_id, session_id, turn_index, timestamp, "
                "user_transcription, robot_response_text, conversation_history_reference, processing_time, "
                "scenario_emotion) VALUES (?, ?, ?, ?, ?, NULL, ?, NULL, "
                "(SELECT scenario_emotion FROM experiment_sessions WHERE session_id = ?))",
                (turn_id, session_id, index, utc_now(), user_transcription,
                 json.dumps([row["turn_id"] for row in previous]), session_id),
            )
        return turn_id, index

    def finalize_turn(self, turn_id: str, robot_response_text: str, processing_time: float) -> None:
        self._execute(
            "UPDATE conversation_turns SET robot_response_text = ?, processing_time = ? "
            "WHERE turn_id = ? AND robot_response_text IS NULL",
            (robot_response_text, processing_time, turn_id),
        )

    def add_detection(self, turn_id: str, result: DetectionResult) -> str:
        detection_id = new_id()
        self._execute(
            "INSERT INTO emotion_detections VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (detection_id, turn_id, result.detector_type, result.detected_emotion,
             result.intensity, result.confidence,
             None if result.uncertain is None else int(result.uncertain),
             result.explanation, result.evidence, result.model_name,
             result.prompt_version, result.processing_time,
             "success" if result.success else "failed",
             result.raw_output, result.error, utc_now()),
        )
        return detection_id

    def add_target(self, turn_id: str, result: TargetSelectionResult) -> str:
        target_id = new_id()
        self._execute(
            "INSERT INTO target_emotions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (target_id, turn_id, result.target_emotion, result.target_intensity,
             result.confidence, result.explanation, result.model_name,
             result.prompt_version, "success" if result.success else "failed",
             int(result.used_fallback), result.raw_output, result.error,
             result.processing_time, utc_now()),
        )
        return target_id

    def add_behavior(
        self,
        turn_id: str,
        condition: str,
        commanded_emotion: str | None,
        executed_behavior: str | None,
        command_payload: dict | None,
        success: bool,
        error: str | None = None,
        timestamp: str | None = None,
    ) -> str:
        behavior_id = new_id()
        self._execute(
            "INSERT INTO robot_behaviors VALUES (?,?,?,?,?,?,?,?,?)",
            (behavior_id, turn_id, condition, commanded_emotion, executed_behavior,
             json.dumps(command_payload) if command_payload is not None else None,
             "success" if success else "failed", error, timestamp or utc_now()),
        )
        return behavior_id

    def start_recording(
        self, session_id: str, media_type: str, file_path: str,
        start_timestamp: str | None = None,
    ) -> str:
        recording_id = new_id()
        self._execute(
            "INSERT INTO media_recordings VALUES (?,?,NULL,?,?,?,NULL,NULL,'recording',NULL)",
            (recording_id, session_id, media_type, file_path,
             start_timestamp or utc_now()),
        )
        return recording_id

    def finish_recording(
        self, recording_id: str, status: str, end_timestamp: str,
        duration: float, error: str | None = None, start_timestamp: str | None = None,
    ) -> None:
        """Close a recording; ``start_timestamp`` refines the start once the media origin is known."""
        self._execute(
            "UPDATE media_recordings SET recording_status = ?, end_timestamp = ?, "
            "duration = ?, error = ?, start_timestamp = COALESCE(?, start_timestamp) "
            "WHERE recording_id = ?",
            (status, end_timestamp, duration, error, start_timestamp, recording_id),
        )

    def add_vision_input(
        self, turn_id: str, frame_index: int, file_path: str | None, captured_at: str,
        status: str, model_name: str | None = None, image_detail: str | None = None,
        error: str | None = None,
    ) -> str:
        """Record one camera frame shown to the language model (or why none was)."""
        vision_id = new_id()
        self._execute(
            "INSERT INTO vision_inputs VALUES (?,?,?,?,?,?,?,?,?)",
            (vision_id, turn_id, frame_index, file_path, captured_at, status,
             model_name, image_detail, error),
        )
        return vision_id

    def add_segment(
        self, session_id: str, turn_id: str | None, speaker: str, text: str,
        start_timestamp: str, end_timestamp: str,
    ) -> str:
        """Record when a person or the robot spoke (UTC), used to cut per-turn clips."""
        segment_id = new_id()
        self._execute(
            "INSERT INTO turn_segments (segment_id, session_id, turn_id, speaker, text, "
            "start_timestamp, end_timestamp) VALUES (?,?,?,?,?,?,?)",
            (segment_id, session_id, turn_id, speaker, text, start_timestamp, end_timestamp),
        )
        return segment_id

    def set_clip(
        self, segment_id: str, status: str, sequence: int, clip_path: str | None = None,
        clip_start: str | None = None, clip_end: str | None = None, error: str | None = None,
    ) -> None:
        self._execute(
            "UPDATE turn_segments SET clip_status = ?, sequence = ?, clip_path = ?, "
            "clip_start = ?, clip_end = ?, error = ? WHERE segment_id = ?",
            (status, sequence, clip_path, clip_start, clip_end, error, segment_id),
        )
