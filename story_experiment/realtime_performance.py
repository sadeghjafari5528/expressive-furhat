"""Compare GPT-4o mini's story emotion predictions with the intended labels."""

import sys
from pathlib import Path

from openai import OpenAI

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config


STORIES = {
    "disgust": config.disgust_story,
    "disappointment": config.disappointment_story,
    "neutral": config.neutral_story,
    "confusion": config.confusion_story,
    "surprise": config.surprise_story,
    "contentment": config.contentment_story,
    "joy": config.joy_story,
}


def predict_emotion(client: OpenAI, story: list[str]) -> str:
    """Predict the dominant emotion of a complete story."""
    if not story or not any(sentence.strip() for sentence in story):
        raise ValueError("The story must not be empty.")

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Identify the dominant emotion of the story. "
                    "Choose exactly one of these labels: "
                    f"{', '.join(STORIES)}. "
                    "Reply with only the label."
                ),
            },
            {"role": "user", "content": "\n".join(story)},
        ],
        temperature=0,
    )
    content = response.choices[0].message.content if response.choices else None
    prediction = content.strip().lower() if content else ""
    if prediction not in STORIES:
        raise ValueError(f"Unexpected emotion prediction: {content!r}")
    return prediction


def main() -> None:
    client = OpenAI(api_key=config.OPENAI_API_KEY)
    for actual_emotion, story in STORIES.items():
        predicted_emotion = predict_emotion(client, story)
        print(f"Actual emotion: {actual_emotion}")
        print(f"Predicted emotion: {predicted_emotion}\n")


if __name__ == "__main__":
    main()