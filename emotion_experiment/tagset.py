"""Central, project-specific seven-emotion tagset.

Every detector, the database and the behaviour mapping import their labels from
here. The labels are fixed; only their operational definitions and examples can
be refined, either by editing ``DEFAULT_DEFINITIONS`` or by pointing the
``EMOTION_DEFINITIONS_FILE`` environment variable (or ``load_definitions(path)``)
to a JSON file of the form::

    {"Joy": {"definition": "...", "examples": ["..."]}, "Neutral": "..."}
"""

import json
import os
from pathlib import Path

EMOTIONS: tuple[str, ...] = (
    "Disappointment",
    "Disgust",
    "Confusion",
    "Neutral",
    "Contentment",
    "Joy",
    "Surprise",
)

DEFAULT_DEFINITIONS: dict[str, dict] = {
    "Disappointment": {
        "definition": (
            "An expectation, hope or plan was not met; the speaker feels let down "
            "or deflated. It is about unmet expectations, not about repulsion "
            "(Disgust) or not understanding (Confusion)."
        ),
        "examples": [
            "I was really looking forward to it, and it turned out to be nothing like I hoped."
        ],
    },
    "Disgust": {
        "definition": (
            "Revulsion or strong aversion towards something offensive, unpleasant "
            "or morally repugnant; a wish to push it away."
        ),
        "examples": ["Ugh, the smell was so revolting I had to leave the room."],
    },
    "Confusion": {
        "definition": (
            "The speaker does not understand something, is puzzled, or is unsure "
            "what is happening or what to do; often questions or hesitation."
        ),
        "examples": ["Wait, I don't get it. What do you mean? That doesn't add up."],
    },
    "Neutral": {
        "definition": (
            "No clear emotional state is expressed; factual, routine or "
            "emotionally flat content. A valid classification, not a missing value."
        ),
        "examples": ["The meeting is at three o'clock in room twelve."],
    },
    "Contentment": {
        "definition": (
            "Calm, quiet satisfaction and peacefulness; low arousal and at ease "
            "with how things are. Differs from Joy by its low energy."
        ),
        "examples": ["It was a lovely, quiet evening and I felt perfectly at ease."],
    },
    "Joy": {
        "definition": (
            "Intense, high-energy positive emotion: delight, excitement, "
            "enthusiasm. Differs from Contentment by its high arousal."
        ),
        "examples": ["That is amazing! I'm so happy, I can't stop smiling!"],
    },
    "Surprise": {
        "definition": (
            "Reaction to something sudden or unexpected, whether pleasant or not; "
            "astonishment or a startled reaction."
        ),
        "examples": ["Oh wow, I did not see that coming at all!"],
    },
}


class InvalidEmotionLabel(ValueError):
    """Raised when a label is not part of the seven-category tagset."""


def canonical_label(value) -> str | None:
    """Return the canonical spelling of ``value`` or ``None`` if not in the tagset."""
    if not isinstance(value, str):
        return None
    lookup = {label.lower(): label for label in EMOTIONS}
    return lookup.get(value.strip().lower())


def validate_label(value) -> str:
    """Return the canonical label or raise ``InvalidEmotionLabel``."""
    label = canonical_label(value)
    if label is None:
        raise InvalidEmotionLabel(
            f"{value!r} is not one of the project emotions: {', '.join(EMOTIONS)}"
        )
    return label


def load_definitions(path: str | os.PathLike | None = None) -> dict[str, dict]:
    """Load definitions, applying overrides from a JSON file if one is given.

    Falls back to ``EMOTION_DEFINITIONS_FILE``. Labels in the file must belong
    to the tagset; missing labels keep their default definition.
    """
    path = path or os.getenv("EMOTION_DEFINITIONS_FILE")
    definitions = {
        label: {"definition": d["definition"], "examples": list(d["examples"])}
        for label, d in DEFAULT_DEFINITIONS.items()
    }
    if not path:
        return definitions
    overrides = json.loads(Path(path).read_text(encoding="utf-8"))
    for label, value in overrides.items():
        canonical = validate_label(label)
        if isinstance(value, str):
            value = {"definition": value}
        definitions[canonical].update(
            {k: v for k, v in value.items() if k in ("definition", "examples")}
        )
    return definitions


def format_tagset(definitions: dict[str, dict] | None = None) -> str:
    """Render the tagset with definitions and examples for use in prompts."""
    definitions = definitions or load_definitions()
    lines = []
    for label in EMOTIONS:
        entry = definitions[label]
        lines.append(f"- {label}: {entry['definition']}")
        for example in entry.get("examples", []):
            lines.append(f'    Example: "{example}"')
    return "\n".join(lines)
