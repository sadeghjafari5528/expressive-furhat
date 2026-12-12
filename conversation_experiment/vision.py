"""Vision input: camera frames from the participant's turn shown to the language model.

In the ``vision`` modality the robot's own camera frames from while the
participant was being listened to are attached to the participant's
latest message, so the robot can see the participant and talk about what it
sees. The frames are:

* taken from the robot's camera stream (:class:`FurhatRealtimeSession`),
* un-mirrored (Furhat's image is mirrored) and shrunk to ``max_width`` pixels,
* sent to the language model only, as base64 JPEG ``image_url`` parts of the
  current user message (history stays text only),
* stored locally with the session so the exact images can be audited.

Images are uploaded to OpenAI, so the runner requires explicit image-upload
consent for this modality. Detectors 1-3 stay text-only in every scenario so
that the measurements are comparable across the four scenarios.
"""

import base64
import logging
import math
from dataclasses import dataclass
from typing import Callable, Protocol

from conversation_experiment.database import utc_now

logger = logging.getLogger("emotion_experiment.vision")

MAX_FRAMES = 10
DEFAULT_WIDTH = 512

VISION_NOTE = (
    "\n\n[Vision]\nYou can see the participant through your camera. The attached images "
    "are frames from the participant's turn, oldest first. Use what you see naturally, "
    "as a friend who is in the room would (for example their expression, posture, what "
    "they hold or wear, or their surroundings), but do not over-describe, do not guess "
    "who they are, and do not mention image files or frames."
)


class FrameProvider(Protocol):
    def acquire(self, user: str) -> None: ...
    def release(self, user: str) -> None: ...
    def recent_jpegs(self, span: float, count: int) -> list[tuple[float, bytes]]: ...
    def begin_vision_turn(self) -> None: ...
    def end_vision_turn(self) -> tuple[float, list[tuple[float, str, bytes]]]: ...


@dataclass
class VisionFrame:
    jpeg: bytes
    captured_at: str

    @property
    def data_url(self) -> str:
        return "data:image/jpeg;base64," + base64.b64encode(self.jpeg).decode()


def opencv_prepare(jpeg: bytes, max_width: int = DEFAULT_WIDTH) -> bytes:
    """Un-mirror and downscale a robot JPEG (needs opencv-python)."""
    import cv2
    import numpy as np

    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("undecodable camera frame")
    frame = cv2.flip(frame, 1)
    height, width = frame.shape[:2]
    if width > max_width:
        frame = cv2.resize(frame, (max_width, round(height * max_width / width)),
                           interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("could not encode camera frame")
    return encoded.tobytes()


class VisionSource:
    """Captures the frames for one turn from a camera-frame provider."""

    def __init__(
        self,
        provider: FrameProvider,
        detail: str = "low",
        prepare: Callable[[bytes], bytes] = opencv_prepare,
    ):
        if detail not in ("low", "high", "auto"):
            raise ValueError("detail must be low, high or auto")
        self.provider = provider
        self.detail, self._prepare = detail, prepare
        self.started = False
        self._turn: tuple[float, list[tuple[float, str, bytes]]] | None = None

    def start(self) -> None:
        self.provider.acquire("vision")
        self.started = True

    def stop(self) -> None:
        if self.started:
            self.provider.release("vision")
            self.started = False

    def begin_turn(self) -> None:
        self._turn = None
        self.provider.begin_vision_turn()

    def end_turn(self) -> None:
        self._turn = self.provider.end_vision_turn()

    def capture(self) -> list[VisionFrame]:
        """Frames for the current turn, oldest first; ``[]`` if the camera is not delivering."""
        if self._turn is None:
            candidates = [(0.0, utc_now(), jpeg)
                          for _, jpeg in self.provider.recent_jpegs(0, 1)]
        else:
            duration, candidates = self._turn
            self._turn = None
            slots = min(MAX_FRAMES, max(1, math.ceil(duration)))
            width = duration / slots if duration > MAX_FRAMES else 1.0
            selected = {}
            for offset, captured, jpeg in candidates:
                slot = min(int(offset / width), slots - 1)
                selected.setdefault(slot, (offset, captured, jpeg))
            candidates = [selected[slot] for slot in sorted(selected)]
        result = []
        for _, captured, jpeg in candidates:
            try:
                result.append(VisionFrame(self._prepare(jpeg), captured))
            except Exception as error:
                logger.warning("skipping a camera frame: %s", error)
        return result
