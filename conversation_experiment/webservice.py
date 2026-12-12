"""Web service for manually annotating the emotion of every recorded clip.

    python webservice.py [--recordings recordings] [--port 5000]

Open http://localhost:5000, enter an annotator name, and label each clip
(recordings/<session>/clips/*.mp4, text from clips.csv) with one of the project
emotions. Annotations are stored per annotator in ``<recordings>/annotations.json``
and in the ``clip_annotations`` table of the experiment database (``--db``,
default ``experiment.db``), and can be downloaded as CSV from ``/api/export.csv``.

Keyboard: 1-7 choose emotion, Enter save and go to next, arrows navigate,
Space play/pause, R replay.
"""

import argparse
import csv
import io
import json
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_from_directory

try:
    from tagset import DEFAULT_DEFINITIONS, EMOTIONS
except ImportError:  # run as a package
    from .tagset import DEFAULT_DEFINITIONS, EMOTIONS

RECORDINGS = Path(os.environ.get("RECORDINGS_DIR", Path(__file__).parent / "recordings"))
_lock = threading.Lock()
DB_PATH = Path(os.environ.get("EXPERIMENT_DB", Path(__file__).parent / "experiment.db"))

_DB_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS clip_annotations (
    annotation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    annotator TEXT NOT NULL,
    session TEXT NOT NULL,
    experiment_session_id TEXT,
    clip_file TEXT NOT NULL,
    sequence INTEGER,
    speaker TEXT,
    text TEXT,
    emotion TEXT NOT NULL CHECK (emotion IN ({", ".join(f"'{e}'" for e in EMOTIONS)})),
    confidence INTEGER CHECK (confidence IS NULL OR confidence BETWEEN 1 AND 5),
    note TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (annotator, session, clip_file)
);
"""


def _db() -> sqlite3.Connection:
    """Connection to the experiment database (``with`` commits); creates the table if needed."""
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.executescript(_DB_SCHEMA)
    return con


def _db_upsert(annotator: str, session: str, clip: dict, entry: dict) -> None:
    sid_file = RECORDINGS / session / "session_id.txt"
    sid = sid_file.read_text().strip() if sid_file.exists() else None
    with _db() as con:
        con.execute(
            "INSERT INTO clip_annotations (annotator, session, experiment_session_id, clip_file, sequence, speaker,"
            " text, emotion, confidence, note, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT (annotator, session, clip_file) DO UPDATE SET emotion=excluded.emotion,"
            " confidence=excluded.confidence, note=excluded.note, updated_at=excluded.updated_at",
            (annotator, session, sid, clip["file"], clip["sequence"], clip["speaker"], clip["text"],
             entry["emotion"], entry["confidence"], entry["note"], entry["timestamp"], entry["timestamp"]),
        )
_SAFE = re.compile(r"^[\w.\-]+$")

app = Flask(__name__)


def _annotations_file() -> Path:
    return RECORDINGS / "annotations.json"


def _load() -> dict:
    f = _annotations_file()
    return json.loads(f.read_text()) if f.exists() else {}


def _save(data: dict) -> None:
    f = _annotations_file()
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(f)


def _check(name: str) -> str:
    if not _SAFE.match(name) or name in (".", ".."):
        abort(400, "invalid name")
    return name


def _sessions() -> list[str]:
    if not RECORDINGS.exists():
        return []
    dirs = [p.name for p in RECORDINGS.iterdir() if (p / "clips" / "clips.csv").exists()]
    return sorted(dirs, key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))


def _clips(session: str) -> list[dict]:
    path = RECORDINGS / _check(session) / "clips" / "clips.csv"
    if not path.exists():
        abort(404)
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [
        {
            "sequence": int(r["sequence"]),
            "speaker": r["speaker"],
            "text": r["text"],
            "duration": float(r["duration"] or 0),
            "file": r["file"],
        }
        for r in rows
        if (path.parent / r["file"]).exists()
    ]


def _annotator() -> str:
    name = (request.values.get("annotator") or "").strip()
    if not name:
        abort(400, "annotator required")
    return name


@app.get("/api/config")
def config():
    return jsonify(
        emotions=[{"name": e, "definition": DEFAULT_DEFINITIONS.get(e, {}).get("definition", "")} for e in EMOTIONS],
        sessions=_sessions(),
    )


@app.get("/api/sessions/<session>/clips")
def clips(session):
    done = _load().get(_annotator(), {}).get(session, {})
    out = _clips(session)
    for c in out:
        c["annotation"] = done.get(c["file"])
    return jsonify(out)


@app.get("/api/progress")
def progress():
    done = _load().get(_annotator(), {})
    return jsonify({s: {"total": len(_clips(s)), "done": len(done.get(s, {}))} for s in _sessions()})


@app.put("/api/sessions/<session>/clips/<clip>")
def annotate(session, clip):
    annotator = _annotator()
    body = request.get_json(silent=True) or {}
    emotion = body.get("emotion")
    if emotion not in EMOTIONS:
        abort(400, "unknown emotion")
    clip_row = next((c for c in _clips(session) if c["file"] == clip), None)
    if clip_row is None:
        abort(404)
    confidence = body.get("confidence")
    if confidence is not None and confidence not in (1, 2, 3, 4, 5):
        abort(400, "confidence must be 1-5")
    entry = {
        "emotion": emotion,
        "confidence": confidence,
        "note": str(body.get("note", ""))[:2000],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with _lock:
        data = _load()
        data.setdefault(annotator, {}).setdefault(session, {})[clip] = entry
        _save(data)
        _db_upsert(annotator, session, clip_row, entry)
    return jsonify(entry)


@app.delete("/api/sessions/<session>/clips/<clip>")
def clear(session, clip):
    annotator = _annotator()
    with _lock:
        data = _load()
        data.get(annotator, {}).get(session, {}).pop(clip, None)
        _save(data)
        with _db() as con:
            con.execute("DELETE FROM clip_annotations WHERE annotator=? AND session=? AND clip_file=?",
                        (annotator, session, clip))
    return jsonify(ok=True)


@app.get("/api/export.csv")
def export():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["annotator", "session", "sequence", "speaker", "file", "text", "emotion", "confidence", "note", "timestamp"])
    for annotator, sessions in sorted(_load().items()):
        for session, items in sessions.items():
            try:
                rows = {c["file"]: c for c in _clips(session)}
            except Exception:
                rows = {}
            for file, a in sorted(items.items()):
                c = rows.get(file, {})
                w.writerow([annotator, session, c.get("sequence", ""), c.get("speaker", ""), file, c.get("text", ""),
                            a["emotion"], a.get("confidence") or "", a.get("note", ""), a["timestamp"]])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=emotion_annotations.csv"})


@app.get("/media/<session>/<clip>")
def media(session, clip):
    return send_from_directory(RECORDINGS / _check(session) / "clips", _check(clip), conditional=True)


def _log_open(annotator: str) -> None:
    """Record who opened their personal link, and when."""
    f = RECORDINGS / "access_log.csv"
    with _lock:
        new = not f.exists()
        with f.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["timestamp", "annotator", "ip", "user_agent"])
            w.writerow([datetime.now(timezone.utc).isoformat(), annotator,
                        request.headers.get("X-Forwarded-For", request.remote_addr),
                        request.headers.get("User-Agent", "")])


def _page(annotator: str = "") -> Response:
    preset = json.dumps(annotator).replace("<", "\\u003c")
    return Response(PAGE.replace("/*PRESET*/", f"window.PRESET={preset};"), mimetype="text/html")


@app.get("/")
def index():
    """Generic page; the annotator may also be given as /?annotator=<name>."""
    name = (request.args.get("annotator") or "").strip()[:60]
    if name:
        _log_open(name)
    return _page(name)


@app.get("/a/<name>")
@app.get("/<name>/")
def personal_link(name):
    """Personal link, e.g. http://host:5000/anna/: identifies the annotator and logs the visit."""
    name = name.strip()[:60]
    if not name or name in ("favicon.ico", "robots.txt", "api", "media", "a"):
        abort(404)
    _log_open(name)
    return _page(name)


PAGE = (Path(__file__).parent / "annotator.html").read_text(encoding="utf-8")


def main():
    global RECORDINGS, DB_PATH
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", default=str(RECORDINGS))
    ap.add_argument("--db", default=str(DB_PATH))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    RECORDINGS = Path(args.recordings)
    DB_PATH = Path(args.db)
    app.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
