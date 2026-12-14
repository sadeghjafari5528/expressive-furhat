"""Continuous camera (MP4) and microphone (WAV) recording.

The robot's own camera and microphone are read through the Furhat Realtime API
(:mod:`conversation_experiment.furhat_streams`). This module also supports the
experiment computer's devices (webcam and microphone) through optional
dependencies (``opencv-python`` and ``sounddevice``, imported lazily). Devices
are accessed through small source interfaces so the full pipeline can be tested
with fakes.

Echo limitation (laptop microphone only): one microphone captures both the
participant and the robot's own speech. When the robot's Realtime API streams
are used (see :mod:`conversation_experiment.furhat_streams`) the robot's microphone
and speaker are recorded as separate tracks instead.

Recordings are kept in their original, unprocessed form in
``<root>/<n>/`` (``n`` = 1, 2, 3, ... in the order of the sessions; the database
links each number to the session id through the recording file paths) with
owner-only permissions and are never sent to any
external API. Each recording gets a ``.timestamps.csv`` sidecar (UTC time per
frame/chunk) for synchronisation with conversation turns.
"""

import csv
import logging
import os
import threading
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Protocol

from conversation_experiment.database import ExperimentDB, utc_now

logger = logging.getLogger("emotion_experiment.recording")

Notifier = Callable[[str], None]


class SourceError(RuntimeError):
    """A device could not be opened or read."""


class FrameSource(Protocol):
    def open(self) -> None: ...
    def read(self):
        """Return one frame (numpy BGR array for OpenCV) or raise SourceError."""
    def close(self) -> None: ...


class AudioSource(Protocol):
    samplerate: int
    channels: int

    def open(self) -> None: ...
    def read(self) -> bytes:
        """Return one chunk of 16-bit PCM or raise SourceError."""
    def close(self) -> None: ...


class OpenCVFrameSource:
    def __init__(self, camera_index: int = 0, width: int = 1280, height: int = 720, fps: int = 30):
        self.camera_index, self.width, self.height, self.fps = camera_index, width, height, fps
        self._capture = None

    def open(self) -> None:
        import cv2

        self._capture = cv2.VideoCapture(self.camera_index)
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._capture.set(cv2.CAP_PROP_FPS, self.fps)
        if not self._capture.isOpened():
            raise SourceError(f"Cannot open camera {self.camera_index}")

    def read(self):
        ok, frame = self._capture.read()
        if not ok:
            raise SourceError("Camera read failed (disconnected?)")
        return frame

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class SoundDeviceAudioSource:
    def __init__(self, samplerate: int = 16000, channels: int = 1,
                 device=None, chunk_frames: int = 1024):
        self.samplerate, self.channels = samplerate, channels
        self.device, self.chunk_frames = device, chunk_frames
        self._stream = None

    def open(self) -> None:
        import sounddevice as sd

        try:
            self._stream = sd.RawInputStream(
                samplerate=self.samplerate, channels=self.channels,
                dtype="int16", device=self.device,
            )
            self._stream.start()
        except Exception as error:
            raise SourceError(f"Cannot open microphone: {error}") from error

    def read(self) -> bytes:
        try:
            data, _overflowed = self._stream.read(self.chunk_frames)
            return bytes(data)
        except Exception as error:
            raise SourceError(f"Microphone read failed: {error}") from error

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


class OpenCVVideoWriter:
    def __init__(self, path: str, fps: float, size: tuple[int, int]):
        import cv2

        self._writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self._writer.isOpened():
            raise SourceError(f"Cannot create video file {path}")

    def write(self, frame) -> None:
        self._writer.write(frame)

    def release(self) -> None:
        self._writer.release()


@dataclass
class RecordingResult:
    media_type: str
    file_path: str
    start: str
    end: str
    duration: float
    status: str  # "completed" or "failed"
    error: str | None = None


class _ThreadedRecorder:
    media_type: str
    extension: str

    def __init__(self, source, root: str | os.PathLike, notifier: Notifier | None = None,
                 reconnect_attempts: int = 3, reconnect_delay: float = 0.5,
                 track_name: str | None = None):
        self.source = source
        self.root = Path(root)
        self.track_name = track_name
        self.notifier = notifier or (lambda message: logger.error(message))
        self.reconnect_attempts = reconnect_attempts
        self.reconnect_delay = reconnect_delay
        self.status = "idle"
        self.error: str | None = None
        self.file_path: Path | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_time = 0.0
        self._start_iso = ""

    # Template methods -------------------------------------------------
    def _prepare(self, first_item) -> None: ...
    def _write(self, item) -> None: ...
    def _finish(self) -> None: ...
    def _interval(self) -> float:
        return 0.0
    def _timestamp_row(self, index: int, ts: str, item) -> list:
        return [index, ts]

    def start(self, folder: str, name: str | None = None) -> str:
        """Start recording into ``<root>/<folder>/<track>.<ext>``."""
        directory = self.root / folder
        directory.mkdir(parents=True, exist_ok=True)
        os.chmod(directory, 0o700)
        name = name or self.track_name or self.media_type
        self.file_path = directory / f"{name}.{self.extension}"
        self._stop.clear()
        self.status, self.error = "recording", None
        self._start_time, self._start_iso = time.monotonic(), utc_now()
        try:
            self.source.open()
        except Exception as error:
            self._fail(f"{self.media_type} device unavailable: {error}")
            return str(self.file_path)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return str(self.file_path)

    def stop(self) -> RecordingResult:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        if self.status == "recording":
            self.status = "completed"
        return RecordingResult(
            self.media_type, str(self.file_path), self._start_iso, utc_now(),
            time.monotonic() - self._start_time, self.status, self.error,
        )

    def _fail(self, message: str) -> None:
        self.status, self.error = "failed", message
        self.notifier(f"RECORDING FAILURE: {message}")

    def _read_with_reconnect(self):
        try:
            return self.source.read()
        except SourceError as error:
            logger.warning("%s read failed: %s; reconnecting", self.media_type, error)
        for _ in range(self.reconnect_attempts):
            if self._stop.is_set():
                return None
            time.sleep(self.reconnect_delay)
            try:
                self.source.close()
                self.source.open()
                return self.source.read()
            except Exception:
                continue
        raise SourceError(f"{self.media_type} device disconnected")

    def _loop(self) -> None:
        sidecar = None
        try:
            ts_path = self.file_path.with_suffix(".timestamps.csv")
            sidecar = open(ts_path, "w", newline="", encoding="utf-8")
            os.chmod(ts_path, 0o600)
            writer = csv.writer(sidecar)
            writer.writerow(["index", "utc_timestamp"])
            index, prepared = 0, False
            while not self._stop.is_set():
                tick = time.monotonic()
                item = self._read_with_reconnect()
                if item is None:
                    break
                if isinstance(item, (bytes, bytearray)) and not item:
                    continue  # nothing to write yet (audio waiting for data)
                if not prepared:
                    self._prepare(item)
                    os.chmod(self.file_path, 0o600)
                    prepared = True
                    # Sources on the robot clock define the media's true time origin.
                    self._start_iso = getattr(self.source, "origin_utc", None) or self._start_iso
                self._write(item)
                writer.writerow(self._timestamp_row(index, utc_now(), item))
                index += 1
                remaining = self._interval() - (time.monotonic() - tick)
                if remaining > 0:
                    self._stop.wait(remaining)
        except Exception as error:
            self._fail(f"{type(error).__name__}: {error}")
        finally:
            try:
                self._finish()
            except Exception as error:
                if self.status != "failed":
                    self._fail(f"{type(error).__name__}: {error}")
            try:
                self.source.close()
            except Exception:
                pass
            if sidecar:
                sidecar.close()


class VideoRecorder(_ThreadedRecorder):
    """Records camera frames to MP4. ``writer_factory(path, fps, (w, h))`` is injectable."""

    media_type = "video"
    extension = "mp4"

    def __init__(self, source, root, fps: float = 30.0, writer_factory=OpenCVVideoWriter, **kwargs):
        super().__init__(source, root, **kwargs)
        self.fps = fps
        self.writer_factory = writer_factory
        self._writer = None

    def _interval(self) -> float:
        # Robot-clock sources block until the next frame time themselves.
        return 0.0 if getattr(self.source, "self_paced", False) else 1.0 / self.fps

    def _prepare(self, first_frame) -> None:
        height, width = first_frame.shape[:2]
        self._writer = self.writer_factory(str(self.file_path), self.fps, (width, height))

    def _write(self, frame) -> None:
        self._writer.write(frame)

    def _finish(self) -> None:
        if self._writer is not None:
            self._writer.release()


class AudioRecorder(_ThreadedRecorder):
    """Records PCM16 audio losslessly to WAV (stdlib ``wave``)."""

    media_type = "audio"
    extension = "wav"

    def __init__(self, source, root, **kwargs):
        super().__init__(source, root, **kwargs)
        self._wav = None

    def _prepare(self, first_chunk) -> None:
        self._wav = wave.open(str(self.file_path), "wb")
        self._wav.setnchannels(self.source.channels)
        self._wav.setsampwidth(2)
        self._wav.setframerate(self.source.samplerate)

    def _write(self, chunk: bytes) -> None:
        self._wav.writeframes(chunk)

    def _finish(self) -> None:
        if self._wav is not None:
            self._wav.close()


def next_session_folder(root: str | os.PathLike) -> str:
    """Next free session folder number (1, 2, 3, ...) in the recordings directory."""
    numbers = [int(p.name) for p in Path(root).glob("*") if p.is_dir() and p.name.isdigit()]
    return str(max(numbers, default=0) + 1)


class RecordingManager:
    """Starts/stops recorders for a session and logs them in the database."""

    def __init__(self, db: ExperimentDB, recorders: list[_ThreadedRecorder],
                 combine: bool = False, notifier: Notifier | None = None):
        self.db = db
        self.recorders = recorders
        self.combine = combine
        self.notifier = notifier or (lambda message: logger.error(message))
        self._ids: dict[int, str] = {}
        self._session_id: str | None = None
        self.folder: str | None = None

    def _next_folder(self) -> str:
        return next_session_folder(self.recorders[0].root)

    def start(self, session_id: str) -> None:
        self._session_id = session_id
        self.folder = self._next_folder()
        for recorder in self.recorders:
            path = recorder.start(self.folder)
            self._ids[id(recorder)] = self.db.start_recording(
                session_id, recorder.media_type, path, recorder._start_iso
            )
            if recorder.status == "failed":
                self._close_row(recorder, recorder.stop())
        folder_path = self.recorders[0].root / self.folder
        if folder_path.is_dir():
            (folder_path / "session_id.txt").write_text(session_id + "\n", encoding="utf-8")
            os.chmod(folder_path / "session_id.txt", 0o600)

    def stop(self) -> list[RecordingResult]:
        results, named = [], []
        for recorder in self.recorders:
            if id(recorder) not in self._ids:
                continue
            result = recorder.stop()
            self._close_row(recorder, result)
            results.append(result)
            named.append((recorder.track_name, result))
        if self.combine and named:
            self._combine(named)
        return results

    def _combine(self, named: list) -> None:
        """Create the silent H.264 video and the combined video; log the latter."""
        from conversation_experiment.media_mux import finalize_session_media

        combined = finalize_session_media(named, self.notifier)
        if combined is not None:
            recording_id = self.db.start_recording(
                self._session_id, "video", combined.file_path, combined.start)
            self.db.finish_recording(recording_id, combined.status, combined.end,
                                     combined.duration, combined.error)

    def _close_row(self, recorder, result: RecordingResult) -> None:
        recording_id = self._ids.pop(id(recorder), None)
        if recording_id:
            self.db.finish_recording(
                recording_id, result.status, result.end, result.duration, result.error,
                result.start,
            )

    def status(self) -> dict[str, str]:
        return {r.media_type: r.status for r in self.recorders}


def purge_expired_recordings(
    root: str | os.PathLike, retention_days: int | None, now: datetime | None = None
) -> list[str]:
    """Delete session recording folders older than ``retention_days``.

    ``None`` disables deletion. Returns the removed paths.
    """
    if retention_days is None:
        return []
    import shutil

    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=retention_days)
    removed = []
    for directory in Path(root).glob("*"):
        if directory.is_dir() and datetime.fromtimestamp(
            directory.stat().st_mtime, timezone.utc
        ) < cutoff:
            shutil.rmtree(directory)
            removed.append(str(directory))
    return removed
