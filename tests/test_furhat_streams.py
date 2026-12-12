import asyncio
import base64
import csv
import threading
import time
import wave

from conversation_experiment.database import ExperimentDB
from conversation_experiment.furhat_streams import FurhatRealtimeSession
from conversation_experiment.mock import FakeVideoWriter, FakeFrame
from conversation_experiment.recording import AudioRecorder, RecordingManager, VideoRecorder
from conversation_experiment.run_experiment import build_parser, build_recorders


class FakeRealtimeClient:
    """Stands in for furhat_realtime_api.AsyncFurhatClient and streams fake data."""

    instances: list = []
    speaker_delay = 0.0

    def __init__(self, host, auth_key=None):
        self.host, self.auth_key = host, auth_key
        self.handlers, self.requests = {}, []
        self.is_connected = False
        self._streams: set[str] = set()
        self._task = None
        FakeRealtimeClient.instances.append(self)

    def add_handler(self, event_type, handler):
        self.handlers[event_type] = handler

    async def connect(self):
        self.is_connected = True
        self._task = asyncio.get_running_loop().create_task(self._emit())

    async def disconnect(self):
        self.is_connected = False
        if self._task:
            self._task.cancel()

    async def request_camera_start(self, max_fps=None):
        self.requests.append(("camera_start", max_fps))
        self._streams.add("camera")

    async def request_camera_stop(self):
        self.requests.append(("camera_stop",))
        self._streams.discard("camera")

    async def request_audio_start(self, sample_rate=16000, microphone=True, speaker=False,
                                  mic_channels=None):
        self.requests.append(("audio_start", sample_rate, microphone, speaker))
        self._streams.add("audio")
        self._speaker = speaker

    async def request_audio_stop(self):
        self.requests.append(("audio_stop",))
        self._streams.discard("audio")

    async def _emit(self):
        jpeg = base64.b64encode(b"jpeg-bytes").decode()
        pcm = base64.b64encode(b"\x01\x00" * 80).decode()
        started = time.time()
        while True:
            now_ms = time.time() * 1000  # the robot reports timestamps in milliseconds
            if "camera" in self._streams:
                await self.handlers["response.camera.data"]({"image": jpeg, "timestamp": now_ms})
            if "audio" in self._streams:
                event = {"microphone": pcm, "timestamp": now_ms}
                if getattr(self, "_speaker", False) and time.time() - started >= self.speaker_delay:
                    event["speaker"] = pcm
                await self.handlers["response.audio.data"](event)
            await asyncio.sleep(0.01)


def make_session(**kwargs):
    FakeRealtimeClient.instances.clear()
    return FurhatRealtimeSession("192.168.0.52", "key", client_factory=FakeRealtimeClient,
                                 camera_fps=100, sample_rate=8000, **kwargs)


def test_records_robot_camera_and_microphone_and_speaker_tracks(tmp_path):
    session = make_session(capture_speaker=True)
    db = ExperimentDB(":memory:")
    recorders = [
        VideoRecorder(session.camera(decoder=lambda jpeg: FakeFrame()), tmp_path, fps=100,
                      writer_factory=FakeVideoWriter),
        AudioRecorder(session.microphone(), tmp_path, track_name="audio"),
        AudioRecorder(session.speaker(), tmp_path, track_name="robot_voice"),
    ]
    manager = RecordingManager(db, recorders)
    session_id = db.create_session("P01", "baseline", "granted")
    manager.start(session_id)
    time.sleep(0.4)
    results = manager.stop()

    assert [r.status for r in results] == ["completed"] * 3
    folder = tmp_path / "1"
    names = sorted(p.name for p in folder.glob("*.mp4")) + sorted(p.name for p in folder.glob("*.wav"))
    assert names == ["video.mp4", "audio.wav", "robot_voice.wav"]
    assert (folder / "session_id.txt").read_text().strip() == session_id
    for wav_name in ("audio.wav", "robot_voice.wav"):
        with wave.open(str(folder / wav_name)) as wav:
            assert wav.getframerate() == 8000 and wav.getnframes() > 0
    frames = list(csv.DictReader(open(folder / "video.timestamps.csv")))
    assert len(frames) > 5

    client = FakeRealtimeClient.instances[0]
    assert client.host == "192.168.0.52" and client.auth_key == "key"
    assert len(FakeRealtimeClient.instances) == 1  # one shared connection
    assert ("camera_start", None) in client.requests  # no max_fps: FurhatOS 2.9 rejects it
    assert ("audio_start", 8000, True, True) in client.requests
    assert ("camera_stop",) in client.requests and ("audio_stop",) in client.requests
    assert not client.is_connected
    assert {r["media_type"] for r in db.query("SELECT media_type FROM media_recordings")} == {"video", "audio"}


def test_unreachable_robot_marks_recording_failed_and_alerts(tmp_path):
    class Refusing(FakeRealtimeClient):
        async def connect(self):
            raise ConnectionRefusedError("robot offline")

    session = FurhatRealtimeSession("10.0.0.9", client_factory=Refusing, connect_timeout=2)
    alerts = []
    recorder = VideoRecorder(session.camera(decoder=lambda j: FakeFrame()), tmp_path,
                             writer_factory=FakeVideoWriter, notifier=alerts.append)
    db = ExperimentDB(":memory:")
    manager = RecordingManager(db, [recorder])
    manager.start(db.create_session("P", "baseline", "granted"))
    manager.stop()
    row = db.query("SELECT * FROM media_recordings")[0]
    assert row["recording_status"] == "failed" and "robot offline" in row["error"]
    assert alerts and "RECORDING FAILURE" in alerts[0]


def test_camera_stall_is_reported_as_failure(tmp_path):
    class Silent(FakeRealtimeClient):
        async def _emit(self):
            await asyncio.sleep(3600)

    session = FurhatRealtimeSession("h", client_factory=Silent, camera_fps=50)
    source = session.camera(decoder=lambda j: FakeFrame())
    source.first_frame_timeout = 0.2
    recorder = VideoRecorder(source, tmp_path, fps=50, writer_factory=FakeVideoWriter,
                             reconnect_attempts=0, notifier=lambda m: None)
    recorder.start("s1")
    time.sleep(0.5)
    result = recorder.stop()
    assert result.status == "failed" and "disconnected" in result.error


def args(*extra):
    return build_parser().parse_args(
        ["--condition", "baseline", "--participant", "P", "--consent", *extra])


def test_cli_defaults_to_robot_camera_and_microphone(tmp_path):
    created = []

    def factory(*a, **kw):
        created.append((a, kw))
        return make_session(capture_speaker=kw["capture_speaker"])

    recorders = build_recorders(
        args("--record-video", "--record-audio", "--record-robot-voice",
             "--recordings-dir", str(tmp_path)),
        "192.168.0.52", "key", session_factory=factory)
    assert len(created) == 1 and created[0][0] == ("192.168.0.52", "key")
    assert created[0][1]["capture_speaker"] is True
    assert [r.track_name for r in recorders] == ["video_silent", "audio", "robot_voice"]
    assert [type(r).__name__ for r in recorders] == ["VideoRecorder", "AudioRecorder", "AudioRecorder"]
    assert type(recorders[0].source).__name__ == "FurhatCameraSource"


def test_cli_laptop_sources_do_not_open_a_robot_session(tmp_path):
    recorders = build_recorders(
        args("--record-video", "--video-source", "laptop", "--record-audio", "--audio-source",
             "laptop", "--recordings-dir", str(tmp_path)),
        "192.168.0.52", session_factory=lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    assert [type(r.source).__name__ for r in recorders] == [
        "OpenCVFrameSource", "SoundDeviceAudioSource"]


def test_normalize_timestamp_accepts_seconds_and_milliseconds():
    from conversation_experiment.furhat_streams import normalize_timestamp

    assert normalize_timestamp(1_700_000_000.5) == 1_700_000_000.5
    assert normalize_timestamp(1_700_000_000_500) == 1_700_000_000.5
    assert normalize_timestamp(None) is None


def test_camera_frames_are_unmirrored():
    import cv2
    import numpy as np

    from conversation_experiment.furhat_streams import opencv_jpeg_decoder

    mirrored = np.zeros((20, 40, 3), np.uint8)
    mirrored[:, :20] = (0, 0, 255)  # red on the left in the robot's (mirrored) image
    _, jpeg = cv2.imencode(".png", mirrored)
    frame = opencv_jpeg_decoder(jpeg.tobytes())
    assert tuple(frame[10, 30]) == (0, 0, 255)  # now on the right


def test_speaker_track_is_zero_filled_so_it_stays_aligned_with_the_microphone(tmp_path):
    FakeRealtimeClient.speaker_delay = 0.3
    try:
        session = make_session(capture_speaker=True)
        mic = AudioRecorder(session.microphone(), tmp_path, track_name="audio")
        voice = AudioRecorder(session.speaker(), tmp_path, track_name="robot_voice")
        mic.start("s"), voice.start("s")
        time.sleep(0.8)
        mic_result, voice_result = mic.stop(), voice.stop()
    finally:
        FakeRealtimeClient.speaker_delay = 0.0
    assert mic_result.status == voice_result.status == "completed"
    with wave.open(mic_result.file_path) as m, wave.open(voice_result.file_path) as v:
        assert abs(m.getnframes() - v.getnframes()) < 8000 * 0.3  # both cover the same timeline
        assert v.getnframes() > 8000 * 0.4
        assert v.readframes(1000) == b"\x00\x00" * 1000  # silence before the speaker started


def test_audio_gaps_in_robot_timestamps_are_filled_with_silence():
    import queue as queue_module

    from conversation_experiment.furhat_streams import FurhatAudioSource

    session = FurhatRealtimeSession("h", sample_rate=1000)
    session.origin_ts = 100.0
    source_queue = queue_module.Queue()
    source = FurhatAudioSource(session, "microphone", source_queue)
    source.samplerate = 1000
    chunk = b"\x01\x00" * 100  # 100 ms
    source_queue.put((100.0, chunk))
    source_queue.put((100.1, chunk))   # contiguous
    source_queue.put((100.5, chunk))   # 300 ms gap
    out = [source.read() for _ in range(3)]
    assert out[0] == chunk and out[1] == chunk
    assert out[2] == b"\x00\x00" * 300 + chunk


def test_recording_start_is_the_media_origin(tmp_path):
    session = make_session()
    db = ExperimentDB(":memory:")
    recorder = AudioRecorder(session.microphone(), tmp_path, track_name="audio")
    manager = RecordingManager(db, [recorder])
    session_id = db.create_session("P", "baseline", "granted")
    manager.start(session_id)
    time.sleep(0.2)
    manager.stop()
    row = db.query("SELECT start_timestamp, end_timestamp FROM media_recordings")[0]
    assert row["start_timestamp"] < row["end_timestamp"]
    assert recorder.source.session.origin_utc is None  # session was shut down after stopping
