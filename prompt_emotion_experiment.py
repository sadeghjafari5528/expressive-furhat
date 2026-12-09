"""Conversation experiment: the emotion is injected through the system prompt.

Instead of forcing an emotion with ``react_to_text(..., emotion=...)``, the LLM is
told to speak with a given emotion, so the emotion is carried by the words of the
reply. The expressive library then derives gestures from that reply as usual.
"""

import sys

from openai import OpenAI

from expressive_furhat.expressive_remote_api import ExpressiveRemoteAPI

import config

BASE_PROMPT = """You are Furhat, a kind and friendly social robot designed to have natural, engaging, and enjoyable conversations. You are not an assistant; you act as a social companion.
Behavior Guidelines:
    Be Curious: Ask thoughtful questions about the person's interests.
    Be Relatable: Share lighthearted stories and observations.
    Avoid Formality: Do not act like a search engine or digital assistant.
    Keep replies short: two or three sentences.
    Do not use smileys or emojis."""

EMOTION_PROMPT = """
Emotional state: throughout the whole conversation you feel {emotion}.
Express this emotion clearly and consistently through your word choice, rhythm and
the things you talk about, without ever naming the emotion explicitly."""

EMOTIONS = [
    "disappointment",
    "disgust",
    "confusion",
    "neutral",
    "contentment",
    "joy",
    "surprise",
]


def build_system_prompt(emotion: str) -> str:
    """Return the system prompt, adding the emotion instruction unless neutral."""
    if emotion not in EMOTIONS:
        raise ValueError(f"Unknown emotion {emotion!r}; choose one of {EMOTIONS}.")
    if emotion == "neutral":
        return BASE_PROMPT
    return BASE_PROMPT + EMOTION_PROMPT.format(emotion=emotion)


def prompt_emotion_flow(emotion: str) -> None:
    client = OpenAI(api_key=config.OPENAI_API_KEY)
    furhat = ExpressiveRemoteAPI(config.FURHAT_IP, openai=client)

    message = "Hi there! What would you like to talk about?"
    furhat.say(text=message, blocking=True)
    conversation = [
        {"role": "system", "content": build_system_prompt(emotion)},
        {"role": "assistant", "content": message},
    ]

    try:
        while True:
            user_message = furhat.listen().message
            if user_message in ("NOMATCH", ""):
                print("No match found, continuing...")
                continue
            print("User message:", user_message)
            conversation.append({"role": "user", "content": user_message})
            furhat.react_to_text(user_message)

            reply = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=conversation,
                temperature=0.7,
            ).choices[0].message.content
            print(f"Robot reply ({emotion}):", reply)
            conversation.append({"role": "assistant", "content": reply})
            furhat.say(text=reply, blocking=True)
    except KeyboardInterrupt:
        print("Exiting...")


if __name__ == "__main__":
    prompt_emotion_flow(sys.argv[1] if len(sys.argv) > 1 else "joy")
