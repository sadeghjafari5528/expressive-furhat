"""Per-turn clips: one video+audio clip for every time the person or the robot spoke.

During a session the runner stores when each person turn (the listening window)
and each robot turn (the ``say`` call) happened, with the spoken words. After the
session, :func:`make_turn_clips` cuts ``<n>/combined.mp4`` into one clip
per turn in ``<session folder>/clips/``::

    001_robot.mp4  001_robot.txt     (opening line)
    002_user.mp4   002_user.txt
    003_robot.mp4  003_robot.txt
    ...
    clips.csv                        (sequence, speaker, text, times, file)

Clip boundaries are tightened to the actual speech with a simple energy-based
voice-activity detector on the matching audio track (the microphone for the
person, the robot-voice track for the robot when it was recorded), falling back
to the logged window when no speech is found. Clips are re-encoded (H.264/AAC)
so cuts are frame-accurate. Needs ``ffmpeg``.
"""

import csv
import logging
import os
import wave
from array import array
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from conversation_experiment.database import ExperimentDB
from conversation_experiment.media_mux import MuxError, _run, ffmpeg_path

logger = logging.getLogger("emotion_experiment.clips")

PADDING = 0.3          # seconds kept around detected speech
FRAME = 0.02           # VAD frame length in seconds
MIN_CLIP = 0.3         # shorter clips are skipped
MIN_SPEECH = 0.25      # shorter bursts (clicks, the tail of the robot echoing) are not speech
MIN_RMS = 150          # absolute floor (int16 units) for "speech"


def _seconds(start_iso: str, end_iso: str) -> float:
    return (datetime.fromisoformat(end_iso) - datetime.fromisoformat(start_iso)).total_seconds()


def _iso(start_iso: str, offset: float) -> str:
    return (datetime.fromisoformat(start_iso) + timedelta(seconds=offset)).isoformat()


def speech_bounds(wav_path: str | os.PathLike, window_start: float, window_end: float) -> tuple[float, float] | None:
    """First and last speech time (seconds on the WAV's timeline) inside the window, or None."""
    with wave.open(str(wav_path)) as wav:
        rate, channels = wav.getframerate(), wav.getnchannels()
        first = max(0, int(window_start * rate))
        last = min(wav.getnframes(), int(window_end * rate))
        if last - first < rate * FRAME * 5:
            return None
        wav.setpos(first)
        samples = array("h")
        samples.frombytes(wav.readframes(last - first))
    if channels > 1:
        samples = samples[::channels]
    size = int(rate * FRAME)
    rms = []
    for index in range(0, len(samples) - size + 1, size):
        chunk = samples[index:index + size]
        rms.append((sum(value * value for value in chunk) / size) ** 0.5)
    if not rms:
        return None
    floor = sorted(rms)[len(rms) // 10]
    threshold = max(floor * 3, MIN_RMS)
    voiced = [value > threshold for value in rms]

    def run_at(i: int) -> bool:  # at least 3 voiced frames out of 5 avoids clicks and noise
        return sum(voiced[i:i + 5]) >= 3

    def run_before(i: int) -> bool:
        return sum(voiced[max(0, i - 4):i + 1]) >= 3

    starts = [i for i in range(len(voiced)) if run_at(i)]
    ends = [i for i in range(len(voiced)) if voiced[i] and run_before(i)]
    if not starts or not ends:
        return None
    begin, end = starts[0], ends[-1]
    if (end + 1 - begin) * FRAME < MIN_SPEECH:
        return None
    offset = first / rate
    return offset + begin * FRAME, offset + (end + 1) * FRAME


def make_turn_clips(
    db: ExperimentDB, session_id: str, notifier: Callable[[str], None] = logger.error
) -> list[Path]:
    """Cut the session's combined video into one clip per spoken turn."""
    recordings = db.query(
        "SELECT * FROM media_recordings WHERE session_id = ? AND recording_status = 'completed'",
        (session_id,))
    combined = next((r for r in recordings if Path(r["file_path"]).name == "combined.mp4"), None)
    segments = db.query(
        "SELECT * FROM turn_segments WHERE session_id = ? ORDER BY start_timestamp", (session_id,))
    if not segments:
        return []
    if combined is None:
        notifier("No combined video available, so no per-turn clips were created.")
        return []
    ffmpeg = ffmpeg_path()
    if ffmpeg is None:
        notifier("ffmpeg not found: no per-turn clips were created.")
        return []

    def track(name: str):
        return next((r for r in recordings if r["media_type"] == "audio"
                     and Path(r["file_path"]).name == f"{name}.wav"), None)

    mic, voice = track("audio"), track("robot_voice")
    origin = combined["start_timestamp"]
    video_length = combined["duration"] or float("inf")
    folder = Path(combined["file_path"]).parent / "clips"
    folder.mkdir(exist_ok=True)
    os.chmod(folder, 0o700)

    created, manifest = [], []
    previous_end = 0.0
    for sequence, segment in enumerate(segments, start=1):
        speaker = segment["speaker"]
        start = max(0.0, _seconds(origin, segment["start_timestamp"]))
        end = min(video_length, _seconds(origin, segment["end_timestamp"]))
        audio = (voice if speaker == "robot" and voice else mic)
        note = None
        if audio is not None:
            try:
                shift = _seconds(origin, audio["start_timestamp"])  # audio timeline -> video timeline
                bounds = speech_bounds(audio["file_path"], start - shift, end - shift)
                if bounds:
                    start = max(0.0, bounds[0] + shift - PADDING)
                    end = min(video_length, bounds[1] + shift + PADDING)
                else:
                    note = "no speech detected; used the logged turn window"
            except (OSError, wave.Error) as error:
                note = f"speech detection failed: {error}"
        start = max(start, previous_end)  # clips never overlap the previous turn
        name = f"{sequence:03d}_{speaker}"
        clip = folder / f"{name}.mp4"
        if end - start < MIN_CLIP:
            db.set_clip(segment["segment_id"], "skipped", sequence, error="clip too short")
            continue
        try:
            _run([ffmpeg, "-y", "-ss", f"{start:.3f}", "-i", combined["file_path"],
                  "-t", f"{end - start:.3f}", "-c:v", "libx264", "-preset", "veryfast",
                  "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                  "-movflags", "+faststart", str(clip)])
        except MuxError as error:
            notifier(f"Could not create clip {name}: {error}")
            db.set_clip(segment["segment_id"], "failed", sequence, error=str(error))
            continue
        previous_end = end
        os.chmod(clip, 0o600)
        clip.with_suffix(".txt").write_text(segment["text"] + "\n", encoding="utf-8")
        db.set_clip(segment["segment_id"], "created", sequence, str(clip),
                    _iso(origin, start), _iso(origin, end), note)
        manifest.append({
            "sequence": sequence, "speaker": speaker, "text": segment["text"],
            "clip_start_utc": _iso(origin, start), "clip_end_utc": _iso(origin, end),
            "seconds_into_video": round(start, 3), "duration": round(end - start, 3),
            "file": clip.name, "note": note or "",
        })
        created.append(clip)

    if manifest:
        with open(folder / "clips.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
            writer.writeheader()
            writer.writerows(manifest)
    return created
