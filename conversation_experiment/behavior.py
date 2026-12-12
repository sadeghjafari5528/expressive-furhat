"""Emotion-to-behaviour mapping and execution for the Furhat robot.

Only capabilities that the Furhat Remote API really offers are used: named
gestures (``gesture``), the LED strip (``set_led``) and speech (``say``). Furhat
is a head-only robot: there is no posture, locomotion or per-utterance vocal
prosody control through the Remote API, so ``vocal`` and ``posture`` entries are
informational placeholders (``None`` = unsupported) that keep the mapping ready
for other hardware. The verbal channel is controlled through ``verbal_style``,
which the response generator turns into an instruction.

The mapping can be changed without code changes via a JSON file referenced by
``EMOTION_BEHAVIOR_MAP_FILE`` (``{"Joy": {"gestures": ["BigSmile"], ...}}``).
"""

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from conversation_experiment.database import utc_now
from conversation_experiment.tagset import EMOTIONS, validate_label

logger = logging.getLogger("emotion_experiment.behavior")


@dataclass
class BehaviorProfile:
    verbal_style: str
    gestures: list[str] = field(default_factory=list)
    led: dict | None = None  # RGB 0-255 at full intensity
    vocal: str | None = None  # unsupported by the Furhat Remote API
    posture: str | None = None  # unsupported: Furhat has no body


DEFAULT_BEHAVIOR_MAP: dict[str, BehaviorProfile] = {
    "Disappointment": BehaviorProfile(
        "Subdued and slightly deflated; acknowledge that things did not go as hoped.",
        ["ExpressSad"], {"red": 0, "green": 0, "blue": 120},
    ),
    "Disgust": BehaviorProfile(
        "Show clear aversion and distaste towards the topic.",
        ["ExpressDisgust"], {"red": 90, "green": 120, "blue": 0},
    ),
    "Confusion": BehaviorProfile(
        "Sound puzzled and unsure; ask for clarification.",
        ["BrowFrown", "Thoughtful"], {"red": 120, "green": 60, "blue": 0},
    ),
    "Neutral": BehaviorProfile(
        "Calm, matter-of-fact and emotionally flat.", [], {"red": 0, "green": 0, "blue": 0},
    ),
    "Contentment": BehaviorProfile(
        "Relaxed, gentle and quietly satisfied; low energy.",
        ["Smile"], {"red": 0, "green": 120, "blue": 40},
    ),
    "Joy": BehaviorProfile(
        "Energetic, playful and enthusiastic; high energy.",
        ["BigSmile", "Nod"], {"red": 255, "green": 180, "blue": 0},
    ),
    "Surprise": BehaviorProfile(
        "Astonished and caught off guard; react as if something unexpected happened.",
        ["Surprise"], {"red": 160, "green": 160, "blue": 160},
    ),
}


def load_behavior_map(path: str | os.PathLike | None = None) -> dict[str, BehaviorProfile]:
    """Return the mapping, applying JSON overrides if configured."""
    path = path or os.getenv("EMOTION_BEHAVIOR_MAP_FILE")
    mapping = {k: BehaviorProfile(**asdict(v)) for k, v in DEFAULT_BEHAVIOR_MAP.items()}
    if path:
        for label, values in json.loads(Path(path).read_text(encoding="utf-8")).items():
            profile = mapping[validate_label(label)]
            for key, value in values.items():
                if not hasattr(profile, key):
                    raise ValueError(f"Unknown behaviour field {key!r} for {label}")
                setattr(profile, key, value)
    assert set(mapping) == set(EMOTIONS)
    return mapping


@dataclass
class BehaviorRecord:
    commanded_emotion: str | None
    executed_behavior: str | None
    command_payload: dict | None
    success: bool
    error: str | None
    timestamp: str


class BehaviorExecutor:
    """Executes the behaviour mapped to a target emotion on a Furhat-like robot."""

    MIN_GESTURE_INTENSITY = 0.2

    def __init__(self, robot, behavior_map: dict[str, BehaviorProfile] | None = None):
        self.robot = robot
        self.behavior_map = behavior_map or load_behavior_map()

    def verbal_style(self, emotion: str) -> str:
        return self.behavior_map[validate_label(emotion)].verbal_style

    def execute(self, emotion: str, intensity: float = 1.0) -> BehaviorRecord:
        """Run LED + gestures for ``emotion``; failures are recorded, never raised."""
        emotion = validate_label(emotion)
        profile = self.behavior_map[emotion]
        intensity = min(max(intensity, 0.0), 1.0)
        payload: dict = {"emotion": emotion, "intensity": intensity, "commands": []}
        errors = []

        def run(name: str, args: dict, fn) -> None:
            payload["commands"].append({"command": name, **args})
            try:
                fn(**args)
            except Exception as error:
                logger.error("robot command %s failed: %s", name, error)
                errors.append(f"{name}: {type(error).__name__}: {error}")

        if profile.led is not None:
            led = {k: int(v * intensity) for k, v in profile.led.items()}
            run("set_led", led, self.robot.set_led)
        if intensity >= self.MIN_GESTURE_INTENSITY:
            for gesture in profile.gestures:
                run("gesture", {"name": gesture, "blocking": False}, self.robot.gesture)

        return BehaviorRecord(
            commanded_emotion=emotion,
            executed_behavior=", ".join(
                [f"led:{emotion}"] * (profile.led is not None) + profile.gestures
            ) or "none",
            command_payload=payload,
            success=not errors,
            error="; ".join(errors) or None,
            timestamp=utc_now(),
        )
