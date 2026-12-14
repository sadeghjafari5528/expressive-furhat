"""CSV / JSON export of experiment data for pandas and statistical tools.

Usage::

    python -m conversation_experiment.export --db experiment.db --out exports/ [--session ID]
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from conversation_experiment.database import ExperimentDB

COMPARISON_COLUMNS = [
    "session_id", "participant_id", "condition", "modality", "turn_id", "turn_index",
    "user_emotion", "target_emotion", "robot_emotion",
    "target_intensity", "robot_intensity",
    "user_detection_confidence", "robot_detection_confidence",
    "user_detection_status", "target_status", "robot_detection_status",
    "response_latency",
]

_COMPARISON_SQL = """
SELECT s.session_id, s.participant_id, s.condition, s.modality, t.turn_id, t.turn_index,
       du.detected_emotion AS user_emotion,
       g.target_emotion AS target_emotion,
       dr.detected_emotion AS robot_emotion,
       g.target_intensity AS target_intensity,
       dr.intensity AS robot_intensity,
       du.confidence AS user_detection_confidence,
       dr.confidence AS robot_detection_confidence,
       du.success_status AS user_detection_status,
       g.success_status AS target_status,
       dr.success_status AS robot_detection_status,
       t.processing_time AS response_latency
FROM conversation_turns t
JOIN experiment_sessions s ON s.session_id = t.session_id
LEFT JOIN emotion_detections du ON du.turn_id = t.turn_id AND du.detector_type = 'user'
LEFT JOIN emotion_detections dr ON dr.turn_id = t.turn_id AND dr.detector_type = 'robot_response'
LEFT JOIN target_emotions g ON g.turn_id = t.turn_id
{where}
ORDER BY s.session_start, t.turn_index
"""


def _where(session_id: str | None, column: str = "s.session_id") -> tuple[str, tuple]:
    return (f"WHERE {column} = ?", (session_id,)) if session_id else ("", ())


def comparison_rows(db: ExperimentDB, session_id: str | None = None) -> list[dict]:
    where, params = _where(session_id)
    return db.query(_COMPARISON_SQL.format(where=where), params)


def _write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    columns = columns or (list(rows[0]) if rows else [])
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def session_json(db: ExperimentDB, session_id: str) -> dict:
    session = db.query("SELECT * FROM experiment_sessions WHERE session_id = ?", (session_id,))
    if not session:
        raise KeyError(f"Unknown session {session_id}")
    turns = db.query(
        "SELECT * FROM conversation_turns WHERE session_id = ? ORDER BY turn_index", (session_id,)
    )
    for turn in turns:
        for table in ("emotion_detections", "target_emotions", "robot_behaviors", "vision_inputs"):
            turn[table] = db.query(f"SELECT * FROM {table} WHERE turn_id = ?", (turn["turn_id"],))
    recordings = db.query(
        "SELECT * FROM media_recordings WHERE session_id = ?", (session_id,)
    )
    for recording in recordings:
        start = datetime.fromisoformat(recording["start_timestamp"])
        for turn in turns:
            # Seconds into the recording at which each turn started (synchronisation).
            turn.setdefault("recording_offsets", {})[recording["recording_id"]] = (
                datetime.fromisoformat(turn["timestamp"]) - start
            ).total_seconds()
    segments = db.query(
        "SELECT * FROM turn_segments WHERE session_id = ? ORDER BY start_timestamp", (session_id,)
    )
    return {"session": session[0], "turns": turns, "recordings": recordings, "segments": segments}


def summary_report(db: ExperimentDB, session_id: str) -> dict:
    rows = comparison_rows(db, session_id)
    session = db.query("SELECT * FROM experiment_sessions WHERE session_id = ?", (session_id,))[0]
    latencies = [r["response_latency"] for r in rows if r["response_latency"] is not None]
    comparable = [r for r in rows if r["target_emotion"] and r["robot_emotion"]]
    return {
        "session_id": session_id,
        "participant_id": session["participant_id"],
        "condition": session["condition"],
        "modality": session["modality"],
        "turns": len(rows),
        "mean_response_latency": sum(latencies) / len(latencies) if latencies else None,
        "failed_user_detections": sum(r["user_detection_status"] == "failed" for r in rows),
        "failed_robot_detections": sum(r["robot_detection_status"] == "failed" for r in rows),
        "failed_target_selections": sum(r["target_status"] == "failed" for r in rows),
        "target_matches_robot_emotion": (
            sum(r["target_emotion"] == r["robot_emotion"] for r in comparable)
            / len(comparable) if comparable else None
        ),
    }


def export_all(db: ExperimentDB, out_dir: str | Path, session_id: str | None = None) -> list[Path]:
    """Write all CSVs, the comparison dataset, session JSONs and summaries."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def csv_file(name: str, rows: list[dict], columns=None) -> None:
        path = out / name
        _write_csv(path, rows, columns)
        written.append(path)

    turn_filter, turn_params = _where(session_id, "session_id")
    csv_file("conversation_turns.csv", db.query(
        f"SELECT * FROM conversation_turns {turn_filter} ORDER BY timestamp", turn_params))
    for detector, name in (("user", "user_emotions.csv"), ("robot_response", "robot_emotions.csv")):
        where = "WHERE d.detector_type = ?" + (" AND t.session_id = ?" if session_id else "")
        csv_file(name, db.query(
            "SELECT t.session_id, d.* FROM emotion_detections d "
            f"JOIN conversation_turns t ON t.turn_id = d.turn_id {where} ORDER BY d.created_at",
            (detector,) + turn_params))
    for table, name, order in (
        ("target_emotions", "target_emotions.csv", "created_at"),
        ("robot_behaviors", "robot_behaviors.csv", "execution_timestamp"),
    ):
        where = "WHERE t.session_id = ?" if session_id else ""
        csv_file(name, db.query(
            f"SELECT t.session_id, x.* FROM {table} x "
            f"JOIN conversation_turns t ON t.turn_id = x.turn_id {where} ORDER BY x.{order}",
            turn_params))
    csv_file("comparison_dataset.csv", comparison_rows(db, session_id), COMPARISON_COLUMNS)
    csv_file("vision_inputs.csv", db.query(
        "SELECT t.session_id, v.* FROM vision_inputs v "
        "JOIN conversation_turns t ON t.turn_id = v.turn_id"
        + (" WHERE t.session_id = ?" if session_id else "") + " ORDER BY v.captured_at", turn_params))
    csv_file("turn_segments.csv", db.query(
        "SELECT * FROM turn_segments" + (" WHERE session_id = ?" if session_id else "")
        + " ORDER BY start_timestamp", turn_params))
    csv_file("media_recordings.csv", db.query(
        "SELECT * FROM media_recordings" + (" WHERE session_id = ?" if session_id else ""),
        turn_params))

    sessions = [session_id] if session_id else [
        r["session_id"] for r in db.query("SELECT session_id FROM experiment_sessions")
    ]
    summaries = []
    for sid in sessions:
        path = out / f"session_{sid}.json"
        path.write_text(json.dumps(session_json(db, sid), indent=2, ensure_ascii=False))
        written.append(path)
        summaries.append(summary_report(db, sid))
    summary_path = out / "session_summaries.json"
    summary_path.write_text(json.dumps(summaries, indent=2))
    written.append(summary_path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="experiment.db")
    parser.add_argument("--out", default="exports")
    parser.add_argument("--session", default=None)
    args = parser.parse_args()
    for path in export_all(ExperimentDB(args.db), args.out, args.session):
        print(path)


if __name__ == "__main__":
    main()
