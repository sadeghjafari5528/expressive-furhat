import json

import pytest

from conversation_experiment import BASELINE
from conversation_experiment.database import ExperimentDB
from conversation_experiment.detectors import RobotResponseEmotionDetector, UserEmotionDetector
from conversation_experiment.llm import LLMError
from conversation_experiment.mock import MockLLMBackend, MockRobot
from conversation_experiment.pipeline import ExperimentRunner, ResponseGenerator
from conversation_experiment.run_experiment import listen_for_turn
from conversation_experiment.turn_completion import UserTurnCompletionDetector


class ScriptedBackend:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def complete_json(self, system, user):
        self.calls.append((system, json.loads(user)))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def message(role, content):
    return {"role": role, "content": content}


@pytest.mark.parametrize(("text", "answer"), [
    ("What time is it?", True),
    ("Yes", True),
    ("I was thinking about", False),
    ("Well...", False),
    ("The other thing is", False),
    ("Maybe", False),
])
def test_model_boolean_is_returned_for_representative_messages(text, answer):
    backend = ScriptedBackend(json.dumps({"complete": answer}))
    detector = UserTurnCompletionDetector(backend)
    history = [message("robot", "What would you like to discuss?"), message("user", text)]
    assert detector.is_user_turn_complete(history) is answer
    assert backend.calls[0][1] == {"conversation_history": history}


def test_same_short_answer_can_depend_on_previous_context():
    backend = ScriptedBackend('{"complete": true}', '{"complete": false}')
    detector = UserTurnCompletionDetector(backend)
    first = [message("assistant", "Is that right?"), message("user", "Yes")]
    second = [message("robot", "Tell me your whole story."), message("user", "Yes")]
    assert detector.is_user_turn_complete(first) is True
    assert detector.is_user_turn_complete(second) is False
    assert [call[1]["conversation_history"] for call in backend.calls] == [first, second]


@pytest.mark.parametrize("history", [
    None, [], {}, "text", [None], [{"role": "user"}],
    [message("user", "")], [message("user", "  ")],
    [message("robot", "hello")], [message("system", "hello"), message("user", "hi")],
    [message("user", 3)],
])
def test_invalid_history_waits_without_calling_model(history, caplog):
    backend = ScriptedBackend()
    assert UserTurnCompletionDetector(backend).is_user_turn_complete(history) is False
    assert not backend.calls
    assert caplog.records


@pytest.mark.parametrize("response", [
    "true", "not json", "{}", '{"complete": 1}', '{"complete": "true"}',
    '{"complete": true, "explanation": "done"}', LLMError("unavailable"),
])
def test_invalid_response_or_backend_error_waits_and_logs(response, caplog):
    detector = UserTurnCompletionDetector(ScriptedBackend(response))
    assert detector.is_user_turn_complete([message("user", "Hello")]) is False
    assert caplog.records


def test_listening_accumulates_fragments_and_keeps_context_and_window(monkeypatch):
    backend = ScriptedBackend('{"complete": false}', '{"complete": true}')
    robot = MockRobot(["I think", "NOMATCH", "we should go"])
    timestamps = iter(["t1", "t2", "t3", "t4", "t5", "t6"])
    monkeypatch.setattr("conversation_experiment.run_experiment.utc_now", lambda: next(timestamps))

    class Vision:
        def __init__(self):
            self.events = []

        def begin_turn(self):
            self.events.append("begin")

        def end_turn(self):
            self.events.append("end")

    vision = Vision()
    history = [message("robot", "What do you think?")]
    text, window = listen_for_turn(robot, history, UserTurnCompletionDetector(backend), vision)
    assert text == "I think we should go"
    assert window == ("t1", "t6")
    assert backend.calls[1][1]["conversation_history"] == history + [
        message("user", "I think"), message("user", "we should go")
    ]
    assert history == [message("robot", "What do you think?")]
    assert vision.events == ["begin", "end"]


def test_disabled_detector_preserves_single_fragment_behavior():
    robot = MockRobot(["", "hello", "another fragment"])
    assert listen_for_turn(robot, [], None)[0] == "hello"
    assert robot.user_inputs == ["another fragment"]


def test_mock_backend_supports_turn_completion():
    backend = MockLLMBackend()
    detector = UserTurnCompletionDetector(backend)
    assert detector.is_user_turn_complete([message("user", "Well...")]) is False
    assert detector.is_user_turn_complete([message("user", "Thank you")]) is True


def test_listening_and_runner_record_one_combined_turn():
    backend = MockLLMBackend()
    robot = MockRobot(["I think", "we should go"])
    db = ExperimentDB(":memory:")
    runner = ExperimentRunner(
        db=db, condition=BASELINE, robot=robot,
        generator=ResponseGenerator(backend),
        user_detector=UserEmotionDetector(backend),
        robot_detector=RobotResponseEmotionDetector(backend),
        participant_id="P01", consent_status="granted",
    )
    runner.start()
    runner.opening("What do you think?")
    text, window = listen_for_turn(robot, runner.history, UserTurnCompletionDetector(backend))
    assert db.query("SELECT * FROM conversation_turns") == []
    assert [name for name, _ in robot.calls] == ["say"]
    result = runner.run_turn(text, window)
    runner.end()
    assert result.user_text == "I think we should go"
    assert db.query("SELECT user_transcription FROM conversation_turns")[0]["user_transcription"] == text
    assert runner.history[-2:] == [message("user", text), message("robot", result.reply)]


def test_empty_listen_resets_vision_before_first_fragment():
    class Vision:
        def __init__(self):
            self.events = []

        def begin_turn(self):
            self.events.append("begin")

        def end_turn(self):
            self.events.append("end")

    vision = Vision()
    listen_for_turn(MockRobot(["NOMATCH", "hi"]), [], None, vision)
    assert vision.events == ["begin", "end", "begin", "end"]
