"""The three configurable, versioned prompts.

Prompts contain a ``{tagset}`` placeholder that is replaced at render time with
the labels and operational definitions from :mod:`conversation_experiment.tagset`.
To refine a prompt without touching code, point ``EMOTION_PROMPTS_FILE`` (or
``get_prompt(name, path=...)``) to a JSON file::

    {"USER_EMOTION_PROMPT": {"version": "user-v2", "text": "... {tagset} ..."}}

Every prediction stores the ``version`` of the prompt that produced it.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

from conversation_experiment.tagset import format_tagset

USER_EMOTION_PROMPT = "USER_EMOTION_PROMPT"
ROBOT_RESPONSE_EMOTION_PROMPT = "ROBOT_RESPONSE_EMOTION_PROMPT"
TARGET_EMOTION_SELECTION_PROMPT = "TARGET_EMOTION_SELECTION_PROMPT"


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    text: str

    def render(self, definitions: dict | None = None) -> str:
        return self.text.replace("{tagset}", format_tagset(definitions))


_TAGSET_RULES = """Use ONLY the following seven emotion labels, with exactly this spelling and capitalization. Never use any other label (for example no Sadness, Anger, Happiness or Fear):

{tagset}

Neutral is a valid emotion, not a fallback for missing information. If you cannot classify confidently, still give the single most likely label from the seven, lower "confidence" and set "uncertain" to true. Do not invent an eighth category."""

_DETECTOR_JSON = """Reply with a single JSON object and nothing else:
{
  "detected_emotion": "<one of the seven labels>",
  "intensity": <number from 0 to 1>,
  "confidence": <number from 0 to 1>,
  "uncertain": <true or false>,
  "explanation": "<one short, evidence-based sentence>",
  "evidence": "<short quote from the text that supports the label>"
}"""

DEFAULT_PROMPTS: dict[str, Prompt] = {
    USER_EMOTION_PROMPT: Prompt(
        USER_EMOTION_PROMPT,
        "user-emotion-v1",
        """You are an emotion recognition component in a human-robot conversation study.
Task: identify the emotion that the HUMAN PARTICIPANT expresses in their latest utterance.

""" + _TAGSET_RULES + """

Guidelines:
- Judge the emotional state the user expresses, not merely the emotional topic. Mentioning a negative event does not mean the user is disappointed.
- Use the conversation history only as context; classify the latest utterance.
- Distinguish Disappointment (unmet expectation) from Disgust (revulsion) and Confusion (not understanding).
- Distinguish Contentment (calm, low energy) from Joy (excited, high energy).
- Use Neutral when there is insufficient evidence of another category.
- Do not force a confident prediction on ambiguous input; set "uncertain" instead.
- Give only a concise, evidence-based explanation; do not reveal step-by-step reasoning.

The user message is a JSON object with "latest_utterance" and "conversation_history".

""" + _DETECTOR_JSON,
    ),
    ROBOT_RESPONSE_EMOTION_PROMPT: Prompt(
        ROBOT_RESPONSE_EMOTION_PROMPT,
        "robot-response-emotion-v1",
        """You are an emotion recognition component in a human-robot conversation study.
Task: identify the emotion that the ROBOT actually expresses in the response text it produced.

""" + _TAGSET_RULES + """

Guidelines:
- Evaluate only the emotion conveyed by the robot's words (tone, word choice, punctuation, content). You are not told what the robot was supposed to express and you must not guess it.
- Classify the robot's response, not the user's emotion. The conversation history is context only.
- Distinguish Contentment (calm, low energy) from Joy (excited, high energy).
- Distinguish Disappointment (unmet expectation) from Disgust (revulsion) and Confusion (not understanding).
- Use Neutral only when the response conveys no clear emotion.
- Give only a concise, evidence-based explanation; do not reveal step-by-step reasoning.

The user message is a JSON object with "robot_response" and "conversation_history".

""" + _DETECTOR_JSON,
    ),
    TARGET_EMOTION_SELECTION_PROMPT: Prompt(
        TARGET_EMOTION_SELECTION_PROMPT,
        "target-emotion-selection-v1",
        """You are the emotion planning component of a social robot in a human-robot conversation study.
Task: before the robot replies, choose the emotion the robot should express in its NEXT response.

""" + _TAGSET_RULES + """

Guidelines:
- Choose the emotion that is most contextually appropriate for the robot's next response.
- The target does not have to match the user's emotion; do not mechanically mirror it. For example, a disappointed user may be best met with Contentment (calm reassurance) depending on context.
- Take the user's detected emotion, the conversation history and the robot's previous response into account.
- Give only a concise, evidence-based explanation; do not reveal step-by-step reasoning.

The user message is a JSON object with "latest_utterance", "user_emotion", "conversation_history" and optionally "previous_robot_response" and "previous_robot_emotion".

Reply with a single JSON object and nothing else:
{
  "target_emotion": "<one of the seven labels>",
  "target_intensity": <number from 0 to 1>,
  "confidence": <number from 0 to 1>,
  "explanation": "<one short sentence>"
}""",
    ),
}


def get_prompt(name: str, path: str | os.PathLike | None = None) -> Prompt:
    """Return the named prompt, applying a JSON override file if configured."""
    if name not in DEFAULT_PROMPTS:
        raise KeyError(f"Unknown prompt {name!r}; choose from {list(DEFAULT_PROMPTS)}")
    path = path or os.getenv("EMOTION_PROMPTS_FILE")
    if path:
        overrides = json.loads(Path(path).read_text(encoding="utf-8"))
        if name in overrides:
            default = DEFAULT_PROMPTS[name]
            entry = overrides[name]
            return Prompt(
                name,
                entry.get("version", default.version + "-custom"),
                entry.get("text", default.text),
            )
    return DEFAULT_PROMPTS[name]
