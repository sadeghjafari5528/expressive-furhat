from unittest.mock import Mock, patch

import pytest

import story_experiment.realtime_performance as realtime_performance


def test_predict_emotion_sends_story_without_actual_label():
    client = Mock()
    client.chat.completions.create.return_value.choices = [
        Mock(message=Mock(content=" Joy \n"))
    ]
    story = ["A wonderful day.", "Everyone celebrated."]

    assert realtime_performance.predict_emotion(client, story) == "joy"
    request = client.chat.completions.create.call_args.kwargs
    assert request["model"] == "gpt-4o-mini"
    assert request["messages"][1]["content"] == "\n".join(story)
    assert len(request["messages"]) == 2


@pytest.mark.parametrize("content", [None, "", "happiness"])
def test_predict_emotion_rejects_invalid_response(content):
    client = Mock()
    client.chat.completions.create.return_value.choices = [
        Mock(message=Mock(content=content))
    ]
    with pytest.raises(ValueError, match="Unexpected emotion prediction"):
        realtime_performance.predict_emotion(client, ["A story."])


def test_main_prints_actual_and_predicted_emotions(capsys):
    with patch.object(realtime_performance, "OpenAI"), patch.object(
        realtime_performance, "STORIES", {"disgust": ["A story."]}
    ), patch.object(realtime_performance, "predict_emotion", return_value="joy"):
        realtime_performance.main()

    assert capsys.readouterr().out == (
        "Actual emotion: disgust\nPredicted emotion: joy\n\n"
    )
