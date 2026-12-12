import json
import shutil
import subprocess
import time

import pytest

from conversation_experiment import media_mux
from conversation_experiment.database import ExperimentDB
from conversation_experiment.mock import FakeAudioSource
from conversation_experiment.recording import AudioRecorder, RecordingManager, VideoRecorder

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")


class ColourFrameSource:
    def open(self):
        pass

    def read(self):
        import numpy as np

        time.sleep(0.02)
        return np.full((48, 64, 3), 128, np.uint8)

    def close(self):
        pass


def streams(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name",
         "-of", "json", str(path)], capture_output=True, check=True)
    return [(s["codec_type"], s["codec_name"]) for s in json.loads(out.stdout)["streams"]]


def record(tmp_path, notifier=None, voice=False):
    pytest.importorskip("cv2")
    db = ExperimentDB(":memory:")
    recorders = [
        VideoRecorder(ColourFrameSource(), tmp_path, fps=25, track_name="video_silent"),
        AudioRecorder(FakeAudioSource(), tmp_path, track_name="audio"),
    ]
    if voice:
        recorders.append(AudioRecorder(FakeAudioSource(), tmp_path, track_name="robot_voice"))
    manager = RecordingManager(db, recorders, combine=True, notifier=notifier)
    session_id = db.create_session("P", "baseline", "granted")
    manager.start(session_id)
    time.sleep(1.0)
    manager.stop()
    return db, tmp_path / "1", session_id


def test_session_yields_audio_silent_video_and_combined_video(tmp_path):
    db, folder, sid = record(tmp_path)
    assert (folder / "audio.wav").is_file()
    assert streams(folder / "video_silent.mp4") == [("video", "h264")]
    assert streams(folder / "combined.mp4") == [("video", "h264"), ("audio", "aac")]
    rows = {r["file_path"].rsplit("/", 1)[-1]: r for r in db.query("SELECT * FROM media_recordings")}
    assert rows["combined.mp4"]["recording_status"] == "completed"
    assert rows["video_silent.mp4"]["recording_status"] == "completed"
    assert rows["audio.wav"]["recording_status"] == "completed"


def test_robot_voice_is_mixed_into_the_combined_video(tmp_path):
    _, folder, sid = record(tmp_path, voice=True)
    assert streams(folder / "combined.mp4") == [("video", "h264"), ("audio", "aac")]
    assert (folder / "robot_voice.wav").is_file()


def test_missing_ffmpeg_keeps_raw_recordings_and_alerts(tmp_path, monkeypatch):
    monkeypatch.setattr(media_mux, "ffmpeg_path", lambda: None)
    alerts = []
    db, folder, sid = record(tmp_path, notifier=alerts.append)
    assert (folder / "video_silent.mp4").is_file()
    assert not (folder / "combined.mp4").exists()
    assert alerts and "ffmpeg not found" in alerts[0]


def test_failed_encode_is_reported_and_stored(tmp_path, monkeypatch):
    def broken(command):
        raise media_mux.MuxError("boom")

    monkeypatch.setattr(media_mux, "_run", broken)
    alerts = []
    record(tmp_path, notifier=alerts.append)
    assert alerts and "boom" in alerts[0]
