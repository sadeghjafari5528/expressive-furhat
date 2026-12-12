import inspect
import json
from unittest.mock import Mock

import pytest
from openai import APITimeoutError, RateLimitError

from conversation_experiment import prompts, tagset
from conversation_experiment.detectors import (
    ResponseValidationError,
    RobotResponseEmotionDetector,
    TargetEmotionSelector,
    UserEmotionDetector,
    parse_detection,
    parse_target_selection,
)
from conversation_experiment.llm import LLMError, OpenAIBackend
from conversation_experiment.mock import MockLLMBackend

SEVEN = ["Disappointment", "Disgust", "Confusion", "Neutral", "Contentment", "Joy", "Surprise"]


def detection_json(**overrides):
    data = {
        "detected_emotion": "Joy", "intensity": 0.8, "confidence": 0.9,
        "uncertain": False, "explanation": "ok", "evidence": "yay",
    }
    data.update(overrides)
    return json.dumps(data)


def test_tagset_is_exactly_the_seven_project_emotions():
    assert list(tagset.EMOTIONS) == SEVEN
    assert set(tagset.DEFAULT_DEFINITIONS) == set(SEVEN)
    assert tagset.canonical_label(" joy ") == "Joy"
    for foreign in ("Sadness", "Anger", "Happiness", "Fear", ""):
        assert tagset.canonical_label(foreign) is None
        with pytest.raises(tagset.InvalidEmotionLabel):
            tagset.validate_label(foreign)


def test_definitions_are_configurable_but_labels_are_not(tmp_path):
    path = tmp_path / "defs.json"
    path.write_text(json.dumps({"Joy": "Custom joy definition"}))
    assert tagset.load_definitions(path)["Joy"]["definition"] == "Custom joy definition"
    assert tagset.load_definitions(path)["Neutral"] == tagset.DEFAULT_DEFINITIONS["Neutral"]
    path.write_text(json.dumps({"Sadness": "x"}))
    with pytest.raises(tagset.InvalidEmotionLabel):
        tagset.load_definitions(path)


def test_all_prompts_use_the_central_tagset_and_have_versions():
    for name, prompt in prompts.DEFAULT_PROMPTS.items():
        rendered = prompt.render()
        assert prompt.version
        assert "{tagset}" not in rendered
        for label in SEVEN:
            assert f"- {label}:" in rendered, (name, label)


def test_prompt_override_file(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({prompts.USER_EMOTION_PROMPT: {"version": "v9", "text": "X {tagset}"}}))
    prompt = prompts.get_prompt(prompts.USER_EMOTION_PROMPT, path)
    assert prompt.version == "v9" and prompt.text == "X {tagset}"
    assert prompts.get_prompt(prompts.ROBOT_RESPONSE_EMOTION_PROMPT, path).version == "robot-response-emotion-v1"


def test_parse_detection_accepts_valid_output_and_fenced_json():
    parsed = parse_detection("```json\n" + detection_json(detected_emotion="joy") + "\n```")
    assert parsed["detected_emotion"] == "Joy"
    assert parsed["uncertain"] is False


def test_low_confidence_sets_uncertain_flag_not_a_new_label():
    parsed = parse_detection(detection_json(confidence=0.2))
    assert parsed["uncertain"] is True and parsed["detected_emotion"] == "Joy"


@pytest.mark.parametrize("raw", [
    "not json",
    "[1, 2]",
    detection_json(detected_emotion="Sadness"),
    detection_json(intensity=1.5),
    detection_json(confidence="high"),
    detection_json(uncertain="no"),
    detection_json(explanation=None),
])
def test_parse_detection_rejects_invalid_output(raw):
    with pytest.raises(ResponseValidationError):
        parse_detection(raw)


def test_parse_target_selection_validates_label():
    ok = json.dumps({"target_emotion": "Contentment", "target_intensity": 0.7,
                     "confidence": 0.9, "explanation": "calm"})
    assert parse_target_selection(ok)["target_emotion"] == "Contentment"
    with pytest.raises(ResponseValidationError):
        parse_target_selection(ok.replace("Contentment", "Happiness"))


def test_user_detector_success_records_model_and_prompt_version():
    backend = MockLLMBackend()
    result = UserEmotionDetector(backend).detect("This is amazing!", [{"role": "robot", "content": "Hi"}])
    assert result.success and result.detected_emotion == "Joy"
    assert result.model_name == "mock-llm"
    assert result.prompt_version == "user-emotion-v1"
    assert json.loads(backend.calls[0]["user"])["latest_utterance"] == "This is amazing!"


def test_detector_failure_never_invents_an_emotion():
    for backend in (MockLLMBackend(fail_json=True), MockLLMBackend(json_override="garbage"),
                    MockLLMBackend(json_override=detection_json(detected_emotion="Anger"))):
        result = UserEmotionDetector(backend).detect("hello")
        assert not result.success
        assert result.detected_emotion is None and result.error


def test_robot_detector_has_no_target_input():
    params = inspect.signature(RobotResponseEmotionDetector.detect).parameters
    assert list(params) == ["self", "response_text", "history"]
    backend = MockLLMBackend()
    RobotResponseEmotionDetector(backend).detect("I feel calm.", [])
    assert set(json.loads(backend.calls[0]["user"])) == {"robot_response", "conversation_history"}


def test_target_selector_uses_user_emotion_and_may_differ_from_it():
    backend = MockLLMBackend()
    user = UserEmotionDetector(backend).detect("I'm so disappointed")
    selection = TargetEmotionSelector(backend).select("I'm so disappointed", user, [])
    assert selection.success and selection.target_emotion == "Contentment"
    payload = json.loads(backend.calls[-1]["user"])
    assert payload["user_emotion"]["detected_emotion"] == "Disappointment"


def test_every_detector_only_emits_tagset_labels():
    backend = MockLLMBackend()
    for text in ["gross", "huh?", "wow", "so happy", "calm day", "table", "disappointed"]:
        user = UserEmotionDetector(backend).detect(text)
        robot = RobotResponseEmotionDetector(backend).detect(text)
        target = TargetEmotionSelector(backend).select(text, user)
        assert {user.detected_emotion, robot.detected_emotion, target.target_emotion} <= set(SEVEN)


def _openai_error(cls):
    return cls(request=Mock()) if cls is APITimeoutError else cls(
        "x", response=Mock(status_code=429, headers={}), body=None)


def _client_returning(*outcomes):
    client = Mock()
    responses = []
    for outcome in outcomes:
        if isinstance(outcome, Exception):
            responses.append(outcome)
        else:
            responses.append(Mock(choices=[Mock(message=Mock(content=outcome))]))
    client.chat.completions.create.side_effect = responses
    return client


def test_backend_retries_rate_limits_and_timeouts_then_succeeds():
    sleeps = []
    client = _client_returning(_openai_error(RateLimitError), _openai_error(APITimeoutError), "{}")
    backend = OpenAIBackend(client, sleep=sleeps.append)
    assert backend.complete_json("s", "u") == "{}"
    assert len(sleeps) == 2
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "gpt-4o-mini" and kwargs["temperature"] == 0
    assert kwargs["response_format"] == {"type": "json_object"}


def test_backend_raises_llm_error_after_retries_and_detector_records_failure():
    client = _client_returning(*[_openai_error(RateLimitError)] * 3)
    backend = OpenAIBackend(client, max_retries=2, sleep=lambda s: None)
    with pytest.raises(LLMError):
        backend.complete_json("s", "u")
    client = _client_returning(*[_openai_error(RateLimitError)] * 2)
    result = UserEmotionDetector(OpenAIBackend(client, max_retries=1, sleep=lambda s: None)).detect("hi")
    assert not result.success and "RateLimitError" in result.error
