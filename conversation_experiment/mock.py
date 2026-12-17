"""Mock components so the whole pipeline runs without a robot, devices or API."""

import json
import re
import time

from conversation_experiment.database import utc_now
from conversation_experiment.recording import SourceError
from conversation_experiment.tagset import EMOTIONS

_KEYWORDS = {
    "Disappointment": ("disappoint", "let down", "expected", "unfortunately"),
    "Disgust": ("disgust", "gross", "revolting", "yuck", "smell"),
    "Confusion": ("confus", "don't understand", "what do you mean", "huh"),
    "Surprise": ("wow", "suddenly", "unexpected", "surpris"),
    "Joy": ("amazing", "great", "excited", "love", "happy"),
    "Contentment": ("calm", "peaceful", "relaxed", "content", "cozy"),
}


def keyword_emotion(text: str) -> str:
    lowered = text.lower()
    for emotion, words in _KEYWORDS.items():
        if any(word in lowered for word in words):
            return emotion
    return "Neutral"


class MockLLMBackend:
    """Deterministic stand-in for the experiment's language model.

    ``complete_json`` classifies by keywords; the target-selection payload
    (recognised by its ``user_emotion`` key) returns a calming/complementary
    emotion. ``calls`` records every request for inspection in tests.
    """

    model_name = "mock-llm"

    def __init__(self, fail_json: bool = False, json_override: str | None = None):
        self.calls: list[dict] = []
        self.fail_json = fail_json
        self.json_override = json_override

    def complete_json(self, system: str, user: str) -> str:
        from conversation_experiment.llm import LLMError

        self.calls.append({"kind": "json", "system": system, "user": user})
        if self.fail_json:
            raise LLMError("mock API failure")
        if self.json_override is not None:
            return self.json_override
        payload = json.loads(user)
        if set(payload) == {"conversation_history"}:
            text = payload["conversation_history"][-1]["content"].strip().lower()
            incomplete = text.endswith(("...", "…")) or bool(re.search(
                r"\b(?:and|but|because|so|well|actually|i think|the other thing is)[\s.,]*$",
                text,
            ))
            return json.dumps({"complete": not incomplete})
        if "user_emotion" in payload:
            user_emotion = (payload["user_emotion"] or {}).get("detected_emotion")
            target = {"Disappointment": "Contentment", "Disgust": "Confusion"}.get(
                user_emotion, user_emotion or "Neutral"
            )
            return json.dumps({
                "target_emotion": target, "target_intensity": 0.7,
                "confidence": 0.9, "explanation": "Mock selection.",
            })
        text = payload.get("latest_utterance") or payload.get("robot_response", "")
        return json.dumps({
            "detected_emotion": keyword_emotion(text), "intensity": 0.6,
            "confidence": 0.8, "uncertain": False,
            "explanation": "Mock keyword classification.", "evidence": text[:60],
        })

    def chat(self, messages: list[dict], temperature: float = 0.7) -> str:
        self.calls.append({"kind": "chat", "messages": messages})
        system = messages[0]["content"]
        content = messages[-1]["content"]
        if "[Private conversation guidance]" in system:
            return system.split("Use this next beat naturally, adapting to the participant: ", 1)[1].split("\n", 1)[0]
        if isinstance(content, list):  # vision turn: text part plus image parts
            images = sum(1 for part in content if part.get("type") == "image_url")
            return f"I can see you ({images} frames). Here is my reply."
        for index, emotion in enumerate(EMOTIONS):
            if f"Express the emotion {emotion}" in system:
                # Deliberately avoids the label so Detector 2 cannot just echo it.
                return f"Here is a reply shaped by target number {index}."
        return "I see, tell me more about that."


class MockRobot:
    """Records calls instead of talking to a Furhat; mirrors the used API."""

    def __init__(self, user_inputs: list[str] | None = None,
                 fail_gesture: bool = False, fail_say: bool = False):
        self.user_inputs = list(user_inputs or [])
        self.fail_gesture, self.fail_say = fail_gesture, fail_say
        self.calls: list[tuple[str, dict]] = []

    def say(self, **kwargs):
        self.calls.append(("say", kwargs))
        if self.fail_say:
            raise RuntimeError("mock say failure")
        return {"success": True}

    def gesture(self, **kwargs):
        self.calls.append(("gesture", kwargs))
        if self.fail_gesture:
            raise RuntimeError("mock gesture failure")
        return {"success": True}

    def set_led(self, **kwargs):
        self.calls.append(("set_led", kwargs))
        return {"success": True}

    def react_to_text(self, text: str, emotion: str | None = None):
        self.calls.append(("react_to_text", {"text": text, "emotion": emotion}))

    def listen(self):
        class _Result:
            message = self.user_inputs.pop(0) if self.user_inputs else ""
        return _Result()


class FakeFrame:
    """Minimal stand-in for a numpy frame (only ``shape`` is needed)."""

    shape = (48, 64, 3)


class FakeFrameSource:
    def __init__(self, fail_after: int | None = None, fail_open: bool = False):
        self.fail_after, self.fail_open = fail_after, fail_open
        self.reads = 0

    def open(self) -> None:
        if self.fail_open:
            raise SourceError("no camera")

    def read(self):
        if self.fail_after is not None and self.reads >= self.fail_after:
            raise SourceError("camera unplugged")
        self.reads += 1
        time.sleep(0.005)
        return FakeFrame()

    def close(self) -> None:
        pass


class FakeVideoWriter:
    def __init__(self, path, fps, size):
        self.path, self.frames = path, 0
        open(path, "wb").close()

    def write(self, frame) -> None:
        self.frames += 1

    def release(self) -> None:
        with open(self.path, "wb") as handle:
            handle.write(b"fake-mp4")


class FakeAudioSource:
    samplerate = 8000
    channels = 1

    def __init__(self, fail_after: int | None = None, fail_open: bool = False):
        self.fail_after, self.fail_open = fail_after, fail_open
        self.reads = 0

    def open(self) -> None:
        if self.fail_open:
            raise SourceError("no microphone")

    def read(self) -> bytes:
        if self.fail_after is not None and self.reads >= self.fail_after:
            raise SourceError("microphone unplugged")
        self.reads += 1
        time.sleep(0.005)
        return b"\x00\x00" * 80

    def close(self) -> None:
        pass


class FakeFrameProvider:
    """Camera-frame provider for the vision modality without a robot."""

    def __init__(self, available: bool = True):
        self.available = available
        self.users: set[str] = set()

    def acquire(self, user: str) -> None:
        self.users.add(user)

    def release(self, user: str) -> None:
        self.users.discard(user)

    def recent_jpegs(self, span: float, count: int) -> list[tuple[float, bytes]]:
        if not self.available:
            return []
        return [(float(i), b"\xff\xd8fake-jpeg-%d\xff\xd9" % i) for i in range(count)]

    def begin_vision_turn(self) -> None:
        self.turn_started = time.monotonic()

    def end_vision_turn(self) -> tuple[float, list[tuple[float, str, bytes]]]:
        duration = time.monotonic() - self.turn_started
        frames = [(0.0, utc_now(), b"\xff\xd8fake-jpeg-0\xff\xd9")] if self.available else []
        return duration, frames
