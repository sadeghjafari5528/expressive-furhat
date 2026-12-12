"""Post-processing of a finished session's recordings into three deliverables.

For each session folder this produces (the originals are never modified apart
from the lossless re-wrap of the silent video into H.264 MP4):

* ``<n>/audio.wav``         - audio only (robot microphone, lossless)
* ``<n>/video_silent.mp4``  - video without sound (H.264)
* ``<n>/combined.mp4``      - video with sound like a normal video; if the
  robot's own voice was recorded too, it is mixed with the microphone track

Needs the ``ffmpeg`` command-line tool. Without it the raw recordings are kept
and the experimenter is notified. Audio is shifted by the difference between the
two recordings' start times (zero for robot sources, which share a time origin).
"""

import logging
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Callable

from conversation_experiment.recording import RecordingResult

logger = logging.getLogger("emotion_experiment.media_mux")

ENCODE_TIMEOUT = 1800


class MuxError(RuntimeError):
    pass


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def _run(command: list[str]) -> None:
    try:
        completed = subprocess.run(command, capture_output=True, timeout=ENCODE_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise MuxError(f"ffmpeg could not run: {error}") from error
    if completed.returncode != 0:
        tail = completed.stderr.decode("utf-8", errors="replace").strip().splitlines()[-3:]
        raise MuxError("ffmpeg failed: " + " | ".join(tail))


def to_h264(video: Path, ffmpeg: str) -> None:
    """Re-encode a silent video in place to widely playable H.264."""
    temp = video.with_name(video.stem + ".h264.mp4")
    _run([ffmpeg, "-y", "-i", str(video), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
          "-crf", "18", "-preset", "veryfast", "-movflags", "+faststart", str(temp)])
    os.replace(temp, video)
    os.chmod(video, 0o600)


def combine(video: Path, mic: Path, voice: Path | None, output: Path, audio_offset: float,
            ffmpeg: str) -> None:
    """Mux ``video`` with the microphone (and mixed-in robot voice) into ``output``."""
    command = [ffmpeg, "-y", "-i", str(video)]
    for track in [mic] + ([voice] if voice else []):
        if abs(audio_offset) > 0.02:
            command += ["-itsoffset", f"{audio_offset:.3f}"]
        command += ["-i", str(track)]
    if voice:
        command += ["-filter_complex",
                    "[1:a][2:a]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95[a]",
                    "-map", "0:v", "-map", "[a]"]
    else:
        command += ["-map", "0:v", "-map", "1:a"]
    command += ["-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                "-movflags", "+faststart", str(output)]
    _run(command)
    os.chmod(output, 0o600)


def _seconds_between(first_iso: str, second_iso: str) -> float:
    return (datetime.fromisoformat(second_iso) - datetime.fromisoformat(first_iso)).total_seconds()


def finalize_session_media(
    results: list[tuple[str | None, RecordingResult]],
    notifier: Callable[[str], None] = logger.error,
) -> RecordingResult | None:
    """Create the silent H.264 video and the combined video from ``results``.

    ``results`` is a list of ``(track_name, RecordingResult)``. Returns the
    result describing the combined file (``status`` ``completed`` or ``failed``),
    or ``None`` if there was nothing to combine.
    """
    ok = [(name, r) for name, r in results if r.status == "completed"]
    video = next((r for _, r in ok if r.media_type == "video"), None)
    mic = next((r for name, r in ok if r.media_type == "audio" and name != "robot_voice"), None)
    voice = next((r for name, r in ok if name == "robot_voice"), None)
    if video is None:
        return None
    ffmpeg = ffmpeg_path()
    if ffmpeg is None:
        notifier("ffmpeg not found: the silent video stays in its raw format and no "
                 "combined video was created (install it with 'brew install ffmpeg').")
        return None
    try:
        to_h264(Path(video.file_path), ffmpeg)
    except MuxError as error:
        notifier(f"Could not convert the silent video: {error}")
        return None
    if mic is None:
        return None

    silent = Path(video.file_path)
    output = silent.with_name("combined.mp4")
    started = video.start
    try:
        combine(Path(video.file_path), Path(mic.file_path),
                Path(voice.file_path) if voice else None, output,
                _seconds_between(video.start, mic.start), ffmpeg)
        status, error = "completed", None
    except MuxError as exc:
        notifier(f"Could not create the combined video: {exc}")
        status, error = "failed", str(exc)
    return RecordingResult("video", str(output), started, video.end, video.duration, status, error)
