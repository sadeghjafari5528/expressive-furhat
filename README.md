# Expressive Furhat

A Python library that enhances the Furhat robot's expressiveness through AI-generated gestures and natural gaze aversion.
This implementation is a drop-in replacement for the standard `furhat-remote-api` library.

## Paper Reference

> **Expressive Furhat: Generating Real-Time Facial Expressions for Human-Robot Dialogue with LLMs**  
> Giulio Antonio Abbo, Ruben Janssens, Seppe Van de Vreken, and Tony Belpaeme  
> _To be presented at the 21st ACM/IEEE International Conference on Human-Robot Interaction (HRI 2026)_
>
> _Paper reference will be added upon publication._

## Features

- **Gaze Aversion**: The robot looks away from users during speech, mimicking natural human conversational behaviour
- **AI-Generated Gestures**: Multi-stage LLM pipeline that detects mood changes and generates appropriate facial expressions and head movements
- **Easy Integration**: Drop-in replacement for `FurhatRemoteAPI` with minimal code changes
- **Thread-Safe**: All expressive features run efficiently in background threads
- **Configurable**: Customizable timing, gesture intensity, and LLM models (supports OpenAI and Ollama)

## Requirements

- Python 3.10 or higher (tested on Python 3.13.7)
- Furhat robot or Furhat SDK simulation (free version 2.8.4 or higher from: https://www.furhatrobotics.com/requestsdk)
- OpenAI API key (or Ollama for local LLM execution)

## Installation

### 1. Install Dependencies

Clone this repository and install the required Python packages, or install via PyPI (`pip install expressive-furhat`).

```bash
git clone <repository-url>
cd seppeGenEM
pip install -r requirements.txt
```

### 2. Set Up Furhat

- Start your Furhat robot or launch the Furhat SDK simulation
- Enable Remote APIs in Furhat settings (Instructions: https://docs.furhat.io/remote-api/)
- If using a physical robot, note its IP address (default is `localhost` for simulation)

### 3. Configure API Keys

Set your OpenAI API key in the code or as an environment variable, or configure Ollama for local LLM usage.

### Compare story emotions

With `OPENAI_API_KEY` set (in the environment or `.env`), run
`python -m story_experiment.realtime_performance` from the repository root to predict the dominant emotion of each
configured story with GPT-4o mini. The script prints the configured actual
label and the predicted label; only the story text and possible labels are
sent to the model. This makes one OpenAI API request per story.

## Usage

The included `main.py` provides an example of how to use the `ExpressiveRemoteAPI`, which wraps all the functionalities in a single class. Here is a minimal example.

```python
from furhat_remote_api import FurhatRemoteAPI
from openai import OpenAI
from expressive_furhat.expressive_remote_api import ExpressiveRemoteAPI

client = OpenAI(api_key=api_key)
furhat = ExpressiveRemoteAPI(furhat_ip, openai=client)

message = "Hi there! What would you like to talk about?"
conversation = [
    {"role": "system", "content": "You are Furhat, a kind and friendly social robot"},
    {"role": "assistant", "content": message},
]
furhat.say(text=message, blocking=True)

user_message = furhat.listen().message
conversation.append({"role": "user", "content": user_message})
furhat.react_to_text(user_message)
```

The `ExpressiveRemoteAPI` extends `FurhatRemoteAPI` with:

- Automatic gaze aversion when using `say()` method
- Gesture generation triggered by conversation context
- Conversation history tracking for contextual expressiveness

Additionally, `BackgroundGesturesThread`, `GazeAversionThread`, and `GestureGeneration` can be used independently for more granular control.

## Emotion experiment (baseline vs. explicit target emotion)

`conversation_experiment/` compares two conditions on the Furhat robot (the project's robot is a Furhat head, not a four-legged robot; its Remote API only offers gestures, LEDs and speech):

- **baseline**: default expressive behaviour (`react_to_text` without emotion). No target emotion exists anywhere in the response path. Detector 1 (user emotion) and Detector 2 (robot-expressed emotion) only observe, in background threads.
- **explicit_target**: Detector 1 → Detector 3 (target emotion + intensity) → the target is passed to response generation, to `react_to_text(..., emotion=target)` and to the emotion-to-behaviour mapping → Detector 2 independently measures the emotion the robot actually expressed (it never receives the target).

All detectors use the seven project emotions defined in `conversation_experiment/tagset.py` (Disappointment, Disgust, Confusion, Neutral, Contentment, Joy, Surprise). Definitions, the three prompts (`prompts.py`) and the behaviour mapping (`behavior.py`) can be overridden with JSON files via `EMOTION_DEFINITIONS_FILE`, `EMOTION_PROMPTS_FILE` and `EMOTION_BEHAVIOR_MAP_FILE`. Every prediction stores the model name and prompt version.

The conversation experiment uses `gpt-5.4` by default for response generation
and its detectors, including turn completion. Change `DEFAULT_MODEL` in
`conversation_experiment/llm.py` to select another compatible model. API access,
cost and latency depend on the selected model.

Run these commands from the repository root:
```bash
# Needs OPENAI_API_KEY and FURHAT_IP (e.g. in .env).
python -m conversation_experiment.run_experiment --condition baseline --participant P01
python -m conversation_experiment.run_experiment --condition explicit_target --participant P02
python conversation_experiment/run_experiment.py --condition baseline --participant P01 --scenario_emotion surprise

# Continuous recording from the Furhat robot's own camera and microphone
# (pip install -r conversation_experiment/requirements-experiment.txt; enable the Realtime API in the robot's web interface)
python -m conversation_experiment.run_experiment --condition explicit_target --participant P03 \
    --record-video --record-audio --record-robot-voice

# Use the laptop's webcam / microphone instead
python -m conversation_experiment.run_experiment --condition baseline --participant P05 \
    --record-video --video-source laptop --record-audio --audio-source laptop

# No robot, API key or devices needed (type the participant's text)
python -m conversation_experiment.run_experiment --condition explicit_target --participant P04 --mock

# Opt in to context-aware turn completion before the robot responds
python -m conversation_experiment.run_experiment --condition baseline --participant P01 --turn-completion

# Export CSV/JSON (also available with --export-dir after a session)
python -m conversation_experiment.export --db experiment.db --out exports/

# Analyse recorded sessions and write tables, figures and a report to analysis/
.conda/bin/python conversation_experiment/analyze_experiment.py
```

### Optional narrative scenarios

Without `--scenario_emotion`, the conversation is unchanged. Set it to one of
`disappointment`, `disgust`, `confusion`, `neutral`, `contentment`, `joy`, or
`surprise` (case-insensitive) to introduce an independent, low-stakes narrative.
Neutral is a scenario, not the same as omitting the option. The cover story and
opening are spoken at the start; hidden guidance is sent only to the response
generator, never to the three emotion detectors. Spoken conversation remains
available to the detectors as normal context. After four planned responses,
up to two backup beats are used only if no successful user detection matched
the scenario emotion; the session then continues as a free conversation.
The existing `--max-turns` still limits the whole session.

The SQLite session and turn rows store the scenario separately from the robot's
explicit target; older databases are migrated on opening. Analysis includes
session-level match counts and rates in `sessions_overview.csv` and pooled
rates in `elicitation_by_scenario_emotion.csv`. Rates use successful user
detections as the denominator, including uncertain predictions, and are not
proof that a participant experienced an emotion. Old databases can be analysed
without migration and are treated as having no scenario. For a position-balanced
cyclic order, use `counterbalanced_order(participant_index)` from
`conversation_experiment.scenarios` with consecutive integer indices; this
balances positions, not all carryover effects.

Run scenarios only with appropriate institutional approval, participant consent,
and a post-session debrief; the robot should respect requests to change topic.

`--turn-completion` sends the conversation history to the existing language model
after each recognized speech fragment. The robot continues listening until the
model reports a complete user turn; fragments are combined into one recorded turn.
Empty input, malformed model responses, and model errors do not trigger a response;
errors are logged and the robot waits for another fragment. Pending fragments are
discarded if the session is interrupted. This adds a model call and latency per
fragment. The mock backend uses a simple approximation, not the real model.
For other integrations, instantiate `UserTurnCompletionDetector(backend)` from
`conversation_experiment.turn_completion` and call `is_user_turn_complete(history)`
with a list of `{"role": "user" | "robot" | "assistant", "content": text}` messages,
ending in the latest user fragment. It returns a Boolean and treats invalid history
or uncertain/invalid model output as incomplete.

### Four scenarios: text/vision × baseline/explicit target

To activate vision, install the experiment dependencies with
`pip install -r conversation_experiment/requirements-experiment.txt`, enable the
Realtime API on a physical Furhat robot, and configure `FURHAT_IP` and
`OPENAI_API_KEY`. Then run from the repository root:

```bash
.conda/bin/python -m conversation_experiment.run_experiment --condition baseline \
    --modality vision --participant P04 \
    --record-video --record-audio --record-robot-voice
```

Use `--condition explicit_target` instead for the explicit-target condition.
The runner assumes participant consent is already obtained and logs it as granted;
for vision, this includes sending camera images to the language model provider. Vision uses
the robot's camera even if `--video-source laptop` is selected for recording;
the recording flags can be omitted if recording is not needed. The command above
uses the Python interpreter in the project's `.conda` environment.

`--condition` (`baseline` = implicit, default expressive behaviour with no target emotion; `explicit_target`) is combined with `--modality`:

| Scenario | Command |
|---|---|
| text, baseline | `python -m conversation_experiment.run_experiment --condition baseline --participant P01` |
| text, explicit target | `python -m conversation_experiment.run_experiment --condition explicit_target --participant P02` |
| vision, baseline | `python -m conversation_experiment.run_experiment --condition baseline --modality vision --participant P03` |
| vision, explicit target | `python -m conversation_experiment.run_experiment --condition explicit_target --modality vision --participant P04` |

In the `vision` modality the language model also receives frames from the robot's own camera attached to the participant's latest message. One frame is sampled per second while listening; for turns longer than 10 seconds, the full turn is divided into 10 equal time slots and at most one frame is selected per slot (maximum 10 images). Missing camera frames may result in fewer images. Image detail defaults to `low` (`--vision-detail`). **These images are uploaded to the language model provider**; the runner assumes consent to upload them and records this as `image_upload_consent`. The exact frames sent are saved in `recordings/<n>/vision/` and logged in the `vision_inputs` table; the `modality` column is in `comparison_dataset.csv`. The three emotion detectors stay text-only in every scenario so results are comparable. If no frames are available or the model rejects images, the turn falls back to text only and the failure is logged.

The former `--vision-frames` and `--vision-span` options have been removed because sampling now follows the length of each turn. When using `ExperimentRunner` directly, call `vision.begin_turn()` before listening and `vision.end_turn()` immediately afterward, before `run_turn()`. Without a listening window, vision uses at most the latest frame.

Data are stored in SQLite (`experiment.db`, sessions, turns, detections, targets, behaviours, recordings, turn segments, vision inputs). `comparison_dataset.csv` has one row per turn with `user_emotion`, `target_emotion`, `robot_emotion`, intensities, confidences and `response_latency`. Recordings go to `recordings/<n>/` (n = 1, 2, 3, ... per session; `session_id.txt` inside gives the database session id): `audio.wav` (audio only), `video_silent.mp4` (video without sound), `combined.mp4` (video with sound, robot voice mixed in when `--record-robot-voice` is used), plus `robot_voice.wav` and `.timestamps.csv` sidecars. A `clips/` folder in the same session folder holds one video+audio clip per conversation turn (`001_robot.mp4`, `002_user.mp4`, ... each with a `.txt` of the words spoken, plus `clips.csv` and the `turn_segments` table in the database); clip edges are trimmed to the actual speech. Use `--no-clips` to skip them. The silent and combined videos are H.264 and need `ffmpeg` (`brew install ffmpeg`); use `--no-combine` to keep only the raw recordings. Recording happens only after consent, with owner-only permissions; recordings are never sent to an API (only transcribed text is). Use `--retention-days` or `RECORDING_RETENTION_DAYS` to delete old recordings.

Limitations: by default video and audio come from the robot itself through the Furhat Realtime API (`ws://<robot>:9000`), following Furhat's [reference recorder](https://github.com/FurhatRobotics/realtime-api-examples/tree/main/recorder): camera frames are un-mirrored, and video (constant frame rate) and audio (zero-filled gaps) are aligned on the robot's own timestamps, so they stay in sync. FFmpeg is not needed. Set `FURHAT_AUTH_KEY` in `.env` if the robot requires an access key. Only a physical robot delivers live camera frames, not Virtual Furhat. The robot's speaker can be recorded as a separate track (`--record-robot-voice`, file `*_robot_voice.wav`), so participant and robot speech are not mixed. The recording start stored in the database is the laptop time at which the first robot frame/audio arrived (robot and laptop clocks are not compared). The laptop sources (`--video-source laptop`, `--audio-source laptop`) use a single microphone that picks up both (echo). Furhat has no posture/locomotion or vocal-prosody control, so the mapping uses gestures, LED colour and a verbal style instruction. There is no experimenter dashboard because the project has no UI; the console prints the detected user/target emotions and recording status, and alerts the experimenter on failures.

## Documentation

For detailed documentation see the inline documentation in the `expressive_furhat/` folder.

## Project Structure

```
├── expressive_furhat/          # Main library code
│   ├── expressive_remote_api.py   # Main API wrapper
│   ├── gaze_aversion.py           # Gaze control thread
│   ├── gesture_generation.py      # LLM-based gesture pipeline
│   ├── background_gestures.py     # Gesture caching and playback
│   └── prompts.py                 # LLM system prompts
├── conversation_experiment/   # Baseline vs. explicit-target emotion experiment
│   └── run_experiment.py       # Run one experimental session
├── main.py                     # Tutorial and demo
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Contributing

Contributions are welcome! Feel free to open issues or submit pull requests. Make sure to follow the existing code style and keep the documentation and tests up to date.

## Testing

Run the test suite using `pytest`:

```bash
pip install pytest
pytest tests/
```
