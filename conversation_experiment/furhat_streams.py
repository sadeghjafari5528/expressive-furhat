"""Camera and audio streams from the Furhat robot itself (Realtime API).

The robot's own camera and microphone are read over the Furhat Realtime API
(``ws://<robot>:9000/v1/events``, Realtime API access enabled in the robot's web
interface), following Furhat's reference recorder in
https://github.com/FurhatRobotics/realtime-api-examples/tree/main/recorder :

* ``request.camera.start`` -> ``response.camera.data``: ``image`` (base64 JPEG,
  mirrored, so frames are flipped horizontally) and a robot ``timestamp``.
* ``request.audio.start`` -> ``response.audio.data``: ``microphone`` and, if
  requested, ``speaker`` (base64 16-bit little-endian mono PCM) and a ``timestamp``.

All streams are aligned with the robot's timestamps: video is written at a
constant frame rate where frame *k* shows the latest image at ``origin + k/fps``,
and audio gaps are zero-filled so every WAV starts at the same ``origin``. Video
and audio therefore stay in sync even though the robot sends frames at a
variable rate. ``origin`` is the first timestamp seen after connecting and the
laptop time at which it arrived is reported as the recording start.

One websocket connection (:class:`FurhatRealtimeSession`) runs in a background
thread. The views it hands out implement the ``FrameSource`` / ``AudioSource``
interfaces of :mod:`conversation_experiment.recording`. The robot's speaker is a
separate track, so the robot's voice is never mixed with the participant's.
Only physical robots deliver live camera frames; Virtual Furhat does not.
"""

import asyncio
import base64
import collections
import logging
import queue
import threading
import time

from conversation_experiment.database import utc_now
from conversation_experiment.recording import SourceError

logger = logging.getLogger("emotion_experiment.furhat_streams")

CAMERA_EVENT = "response.camera.data"
AUDIO_EVENT = "response.audio.data"
CAMERA_USERS = {"camera", "vision"}  # "camera" = video recording, "vision" = frames for the LLM
MAX_AUDIO_DRIFT_SECONDS = 0.12  # smaller timestamp jitter is ignored, larger gaps are zero-filled


def normalize_timestamp(value) -> float | None:
    """Robot timestamps may be seconds or milliseconds; return seconds."""
    try:
        timestamp = float(value)
    except (TypeError, ValueError):
        return None
    return timestamp / 1000.0 if timestamp > 100_000_000_000 else timestamp


def opencv_jpeg_decoder(jpeg: bytes):
    """Decode a robot JPEG to an un-mirrored BGR numpy frame (needs opencv-python)."""
    import cv2
    import numpy as np

    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise SourceError("Could not decode a camera frame from the robot")
    return cv2.flip(frame, 1)


class FurhatRealtimeSession:
    """One Realtime API connection shared by the camera and audio views."""

    def __init__(
        self,
        host: str,
        auth_key: str | None = None,
        camera_fps: int = 15,
        sample_rate: int = 16000,
        capture_speaker: bool = False,
        client_factory=None,
        connect_timeout: float = 10.0,
    ):
        self.host, self.auth_key = host, auth_key
        self.camera_fps, self.sample_rate = camera_fps, sample_rate
        self.capture_speaker = capture_speaker
        self.connect_timeout = connect_timeout
        self._client_factory = client_factory
        self._client = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._users: set[str] = set()
        self._audio_active = False
        self._camera_active = False
        self._clock_lock = threading.Lock()
        self.origin_ts: float | None = None
        self.origin_utc: str | None = None
        self.latest_ts: float | None = None
        self.last_error: str | None = None
        self.last_frame_monotonic: float | None = None
        self.frames: collections.deque = collections.deque(maxlen=240)  # (timestamp, jpeg)
        self.frames_changed = threading.Condition()
        self._vision_started: float | None = None
        self._vision_frames: list[tuple[float, str, bytes]] = []
        self.mic_queue: queue.Queue = queue.Queue(maxsize=1000)
        self.speaker_queue: queue.Queue = queue.Queue(maxsize=1000)

    # Views ---------------------------------------------------------------
    def camera(self, decoder=opencv_jpeg_decoder) -> "FurhatCameraSource":
        return FurhatCameraSource(self, decoder)

    def microphone(self) -> "FurhatAudioSource":
        return FurhatAudioSource(self, "microphone", self.mic_queue)

    def speaker(self) -> "FurhatAudioSource":
        self.capture_speaker = True  # must be requested before the first audio subscription
        return FurhatAudioSource(self, "speaker", self.speaker_queue)

    def recent_jpegs(self, span: float, count: int, max_age: float = 5.0) -> list[tuple[float, bytes]]:
        """Up to ``count`` robot frames spread over the last ``span`` seconds (newest always included).

        Returns ``[]`` if the camera stream is not delivering frames right now.
        """
        if self.last_frame_monotonic is None or time.monotonic() - self.last_frame_monotonic > max_age:
            return []
        with self.frames_changed:
            frames = list(self.frames)
        if not frames:
            return []
        newest = frames[-1][0]
        window = [f for f in frames if f[0] >= newest - span]
        if len(window) <= count:
            return window
        step = (len(window) - 1) / max(count - 1, 1)
        return [window[round(i * step)] for i in range(count)]

    def begin_vision_turn(self) -> None:
        with self.frames_changed:
            self._vision_started = time.monotonic()
            self._vision_frames = []

    def end_vision_turn(self) -> tuple[float, list[tuple[float, str, bytes]]]:
        with self.frames_changed:
            if self._vision_started is None:
                raise RuntimeError("Vision turn was not started")
            duration = time.monotonic() - self._vision_started
            frames = self._vision_frames
            self._vision_started = None
            self._vision_frames = []
        return duration, frames

    @property
    def connected(self) -> bool:
        return bool(self._client is not None and getattr(self._client, "is_connected", False))

    def _observe(self, timestamp: float) -> None:
        with self._clock_lock:
            if self.origin_ts is None:
                self.origin_ts, self.origin_utc = timestamp, utc_now()
            if self.latest_ts is None or timestamp > self.latest_ts:
                self.latest_ts = timestamp

    # Lifecycle -----------------------------------------------------------
    def acquire(self, user: str) -> None:
        """Connect (if needed) and subscribe to the stream needed by ``user``."""
        with self._lock:
            self._users.add(user)
            try:
                if not self.connected:
                    self._start_loop_and_connect()
                self._call(self._subscribe(user))
            except Exception as error:
                self._users.discard(user)
                raise SourceError(f"Furhat Realtime API unavailable ({self.host}): {error}") from error

    def release(self, user: str) -> None:
        with self._lock:
            self._users.discard(user)
            try:
                if self._loop is not None:
                    self._call(self._unsubscribe(user))
            except Exception as error:
                logger.warning("unsubscribe %s failed: %s", user, error)
            if not self._users:
                self._shutdown()

    def _start_loop_and_connect(self) -> None:
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(target=self._loop.run_forever, daemon=True,
                                            name="furhat-realtime")
            self._thread.start()
        self._call(self._connect())

    def _call(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result(self.connect_timeout)

    def _shutdown(self) -> None:
        try:
            if self._loop is not None:
                self._call(self._disconnect())
        except Exception as error:
            logger.warning("disconnect failed: %s", error)
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5)
            self._loop = self._thread = None
        self._client = None
        self._audio_active = self._camera_active = False
        with self._clock_lock:
            self.origin_ts = self.origin_utc = self.latest_ts = None

    # Coroutines running on the session loop ------------------------------
    async def _connect(self) -> None:
        if self._client_factory is None:
            from furhat_realtime_api import AsyncFurhatClient

            self._client_factory = AsyncFurhatClient
        self._client = self._client_factory(self.host, self.auth_key)
        self._client.add_handler(CAMERA_EVENT, self._on_camera)
        self._client.add_handler(AUDIO_EVENT, self._on_audio)
        self._client.add_handler("error", self._on_error)
        await self._client.connect()
        self._audio_active = self._camera_active = False

    async def _subscribe(self, user: str) -> None:
        # No max_fps / mic_channels: FurhatOS 2.9 rejects these fields as unknown keys,
        # and a rejected request would silently produce no stream at all.
        if user in CAMERA_USERS:
            if not self._camera_active:
                await self._client.request_camera_start()
                self._camera_active = True
        elif not self._audio_active:
            await self._client.request_audio_start(
                sample_rate=self.sample_rate, microphone=True, speaker=self.capture_speaker,
            )
            self._audio_active = True

    async def _unsubscribe(self, user: str) -> None:
        if user in CAMERA_USERS:
            if self._camera_active and not (self._users & CAMERA_USERS):
                await self._client.request_camera_stop()
                self._camera_active = False
        elif self._audio_active and not (self._users & {"microphone", "speaker"}):
            await self._client.request_audio_stop()
            self._audio_active = False

    async def _disconnect(self) -> None:
        if self._client is not None:
            await self._client.disconnect()

    async def _on_error(self, event: dict) -> None:
        self.last_error = str(event.get("message", event))
        logger.error("Furhat robot reported an error: %s", self.last_error)

    async def _on_camera(self, event: dict) -> None:
        image = event.get("image")
        if not image:
            return
        timestamp = normalize_timestamp(event.get("timestamp")) or time.time()
        self._observe(timestamp)
        self.last_frame_monotonic = time.monotonic()
        with self.frames_changed:
            jpeg = base64.b64decode(image)
            self.frames.append((timestamp, jpeg))
            if self._vision_started is not None:
                offset = self.last_frame_monotonic - self._vision_started
                if offset >= 0 and (not self._vision_frames
                                    or int(offset) > int(self._vision_frames[-1][0])):
                    self._vision_frames.append((offset, utc_now(), jpeg))
            self.frames_changed.notify_all()

    async def _on_audio(self, event: dict) -> None:
        timestamp = normalize_timestamp(event.get("timestamp")) or time.time()
        self._observe(timestamp)
        for key, target in (("microphone", self.mic_queue), ("speaker", self.speaker_queue)):
            data = event.get(key)
            if data:
                if target.full():
                    try:
                        target.get_nowait()
                    except queue.Empty:
                        pass
                target.put_nowait((timestamp, base64.b64decode(data)))


class FurhatCameraSource:
    """``FrameSource`` returning robot camera frames at a constant rate on the robot clock."""

    def __init__(self, session: FurhatRealtimeSession, decoder=opencv_jpeg_decoder,
                 first_frame_timeout: float = 10.0, stall_timeout: float = 5.0):
        self.session, self.decoder = session, decoder
        self.first_frame_timeout, self.stall_timeout = first_frame_timeout, stall_timeout
        self._index = 0

    @property
    def origin_utc(self) -> str | None:
        return self.session.origin_utc

    def open(self) -> None:
        with self.session.frames_changed:
            self.session.frames.clear()
        self.session.acquire("camera")

    def read(self):
        session = self.session
        interval = 1.0 / max(session.camera_fps, 1)
        limit = self.stall_timeout if self._index else self.first_frame_timeout
        deadline = time.monotonic() + limit
        with session.frames_changed:
            while True:
                origin = session.origin_ts
                if origin is not None and session.frames:
                    target = origin + self._index * interval
                    if session.frames[-1][0] >= target:
                        break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    detail = f" (robot said: {session.last_error})" if session.last_error else ""
                    raise SourceError(f"Robot camera stream stalled or sent no frames{detail}")
                session.frames_changed.wait(remaining)
            chosen = session.frames[0]
            for candidate in session.frames:
                if candidate[0] <= target:
                    chosen = candidate
                else:
                    break
        self._index += 1
        return self.decoder(chosen[1])

    self_paced = True  # read() blocks until the robot clock reaches the next frame time

    def close(self) -> None:
        self.session.release("camera")


class FurhatAudioSource:
    """``AudioSource`` over the robot's microphone or speaker stream (16-bit mono PCM).

    Chunks are placed on the shared robot timeline: gaps (and silent stretches,
    e.g. the speaker while the robot is quiet) are filled with zeros.
    """

    channels = 1
    self_paced = True

    def __init__(self, session: FurhatRealtimeSession, track: str, source_queue: queue.Queue,
                 poll: float = 0.2, stall_timeout: float = 5.0):
        self.session, self.track, self._queue = session, track, source_queue
        self.poll, self.stall_timeout = poll, stall_timeout
        self.samplerate = session.sample_rate
        self._cursor = 0  # samples written so far
        self._last_data = 0.0

    @property
    def origin_utc(self) -> str | None:
        return self.session.origin_utc

    def open(self) -> None:
        self.samplerate = self.session.sample_rate
        self.session.acquire(self.track)
        self._last_data = time.monotonic()

    def read(self) -> bytes:
        try:
            timestamp, data = self._queue.get(timeout=self.poll)
        except queue.Empty:
            return self._pad_to_latest()
        self._last_data = time.monotonic()
        origin = self.session.origin_ts
        start = round((timestamp - origin) * self.samplerate)
        samples = len(data) // 2
        if self._cursor == 0 and start > 0:
            pass  # first chunk: pad from the shared origin
        elif abs(start - self._cursor) <= int(MAX_AUDIO_DRIFT_SECONDS * self.samplerate):
            start = self._cursor  # ignore small jitter
        start = max(0, start)
        padding = b""
        if start > self._cursor:
            padding = b"\x00\x00" * (start - self._cursor)
            self._cursor = start
        elif start < self._cursor:
            crop = self._cursor - start
            if crop >= samples:
                return b""
            data = data[crop * 2:]
            samples -= crop
        self._cursor += samples
        return padding + data

    def _pad_to_latest(self) -> bytes:
        """No data arrived: keep the track aligned, or fail if the robot went silent."""
        session = self.session
        if not session.connected:
            raise SourceError("Connection to the robot was lost")
        if self.track == "microphone" and time.monotonic() - self._last_data > self.stall_timeout:
            raise SourceError("No microphone audio received from the robot")
        if session.origin_ts is None or session.latest_ts is None:
            return b""
        target = round((session.latest_ts - session.origin_ts) * self.samplerate)
        if target > self._cursor:
            padding = b"\x00\x00" * (target - self._cursor)
            self._cursor = target
            return padding
        return b""

    def close(self) -> None:
        self.session.release(self.track)
