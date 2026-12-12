import csv
import math
import shutil
import struct
import subprocess
import time
import wave

import pytest

from conversation_experiment import BASELINE
from conversation_experiment.clips import make_turn_clips, speech_bounds
from conversation_experiment.database import ExperimentDB, utc_now
from conversation_experiment.detectors import RobotResponseEmotionDetector, UserEmotionDetector
from conversation_experiment.mock import MockLLMBackend, MockRobot
from conversation_experiment.pipeline import ExperimentRunner, ResponseGenerator
from conversation_experiment.recording import AudioRecorder, RecordingManager, VideoRecorder

RATE = 8000


def write_wav(path, seconds, tone=None):
    """Silence, with a loud tone during ``tone=(start, end)`` seconds."""
    samples = []
    for n in range(int(seconds * RATE)):
        t = n / RATE
        loud = tone and tone[0] <= t < tone[1]
        samples.append(int(8000 * math.sin(2 * math.pi * 440 * t)) if loud else 0)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1), wav.setsampwidth(2), wav.setframerate(RATE)
        wav.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def test_speech_bounds_finds_the_spoken_part(tmp_path):
    path = tmp_path / "a.wav"
    write_wav(path, 4.0, tone=(1.0, 2.0))
    start, end = speech_bounds(path, 0.0, 4.0)
    assert 0.95 <= start <= 1.1 and 1.95 <= end <= 2.1
    start, end = speech_bounds(path, 0.5, 3.0)  # window offsets are on the file's timeline
    assert 0.95 <= start <= 1.1
    write_wav(path, 2.0)
    assert speech_bounds(path, 0.0, 2.0) is None  # silence: nothing to trim to


def test_runner_logs_user_and_robot_segments():
    db = ExperimentDB(":memory:")
    backend, robot = MockLLMBackend(), MockRobot()
    runner = ExperimentRunner(
        db=db, condition=BASELINE, robot=robot, generator=ResponseGenerator(backend),
        user_detector=UserEmotionDetector(backend), robot_detector=RobotResponseEmotionDetector(backend),
        participant_id="P", consent_status="granted")
    runner.start()
    runner.opening("Hello!")
    runner.run_turn("hi there", listen_window=("2026-01-01T00:00:00+00:00", "2026-01-01T00:00:02+00:00"))
    runner.end()
    rows = db.query("SELECT speaker, text, turn_id FROM turn_segments ORDER BY start_timestamp")
    assert {(r["speaker"], r["text"]) for r in rows} == {
        ("robot", "Hello!"), ("user", "hi there"), ("robot", "I see, tell me more about that.")}
    assert next(r for r in rows if r["text"] == "Hello!")["turn_id"] is None


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


class FrameSource:
    def open(self):
        pass

    def read(self):
        import numpy as np

        time.sleep(0.02)
        return np.full((48, 64, 3), 100, np.uint8)

    def close(self):
        pass


class ToneAudioSource:
    """Silence with tones at 1.0-1.8 s and 3.2-4.0 s after opening."""

    samplerate, channels = RATE, 1

    def open(self):
        self.t0, self.n = time.monotonic(), 0

    def read(self):
        time.sleep(0.05)
        samples = []
        for _ in range(int(RATE * 0.05)):
            t = self.n / RATE
            samples.append(int(8000 * math.sin(2 * math.pi * 440 * t)) if 1.0 <= t < 1.8 or 3.2 <= t < 4.0 else 0)
            self.n += 1
        return struct.pack(f"<{len(samples)}h", *samples)

    def close(self):
        pass


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                          "csv=p=0", str(path)], capture_output=True, check=True)
    return float(out.stdout)


@needs_ffmpeg
def test_clips_are_cut_per_turn_and_trimmed_to_speech(tmp_path):
    pytest.importorskip("cv2")
    db = ExperimentDB(":memory:")
    alerts = []
    manager = RecordingManager(
        db, [VideoRecorder(FrameSource(), tmp_path, fps=25, track_name="video_silent"),
             AudioRecorder(ToneAudioSource(), tmp_path, track_name="audio")],
        combine=True, notifier=alerts.append)
    sid = db.create_session("P", BASELINE, "granted")
    manager.start(sid)
    time.sleep(0.1)
    media_start = db.query("SELECT start_timestamp FROM media_recordings WHERE media_type='audio'")[0]["start_timestamp"]
    first_start = utc_now()
    time.sleep(2.4)
    first_end = utc_now()
    second_start = utc_now()
    time.sleep(2.0)
    second_end = utc_now()
    db.add_segment(sid, None, "user", "I am the participant", first_start, first_end)
    db.add_segment(sid, None, "robot", "I am the robot", second_start, second_end)
    manager.stop()

    clips = make_turn_clips(db, sid, alerts.append)
    assert not alerts, alerts
    assert [c.name for c in clips] == ["001_user.mp4", "002_robot.mp4"]
    for clip in clips:
        # the 0.8 s tone plus 2 x 0.3 s padding, far shorter than the 2.0-2.4 s windows
        assert 1.2 < duration(clip) < 1.9
    assert clips[0].with_suffix(".txt").read_text().strip() == "I am the participant"
    assert clips[1].with_suffix(".txt").read_text().strip() == "I am the robot"
    folder = clips[0].parent
    assert folder.name == "clips"
    manifest = list(csv.DictReader(open(folder / "clips.csv")))
    assert [r["speaker"] for r in manifest] == ["user", "robot"]
    rows = db.query("SELECT clip_status, clip_path FROM turn_segments")
    assert {r["clip_status"] for r in rows} == {"created"}


def test_no_clips_without_combined_video_alerts(tmp_path):
    db = ExperimentDB(":memory:")
    sid = db.create_session("P", BASELINE, "granted")
    db.add_segment(sid, None, "user", "hello", "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:01+00:00")
    alerts = []
    assert make_turn_clips(db, sid, alerts.append) == []
    assert alerts and "No combined video" in alerts[0]
