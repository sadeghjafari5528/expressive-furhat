import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

import story_experiment.realtime_performance as realtime_performance


def test_direct_script_resolves_root_config(tmp_path):
    script = Path(realtime_performance.__file__).resolve()
    code = (
        "import runpy, sys; "
        "sys.path.insert(0, sys.argv[1]); "
        "runpy.run_path(sys.argv[2], run_name='import_check')"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(script.parent), str(script)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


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
