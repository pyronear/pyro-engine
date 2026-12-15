# Copyright (C) 2022-2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.


import io
import threading
import time
from types import SimpleNamespace
from typing import ClassVar

import numpy as np

from pyro_camera_api.services import anonymizer_rtsp, stream
from pyro_camera_api.services.anonymizer_rtsp import EncoderWorker, LastFrameStore, RTSPDecoderWorker

WIDTH, HEIGHT = 4, 2
FRAME = bytes(WIDTH * HEIGHT * 3)


class FakeFfmpeg:
    """Stands for one ffmpeg process: gives `stdout_bytes` then ends, records what it is fed."""

    launched: ClassVar[list["FakeFfmpeg"]] = []

    def __init__(self, _cmd, **_kwargs):
        self.stdout = io.BytesIO(self.stdout_bytes)
        self.stderr = io.BytesIO(b"")
        self.stdin = self
        self.written: list[bytes] = []
        self.terminated = False
        FakeFfmpeg.launched.append(self)

    stdout_bytes = FRAME

    def write(self, data):
        self.written.append(data)
        return len(data)

    def close(self):
        pass

    def terminate(self):
        self.terminated = True

    def kill(self):
        pass

    def wait(self, **_kwargs):
        return 0


def wait_for(condition, timeout=2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


def fake_ffmpeg(monkeypatch, module):
    FakeFfmpeg.launched = []
    monkeypatch.setattr(module.subprocess, "Popen", FakeFfmpeg)
    monkeypatch.setattr(module, "RESTART_PAUSE_S", 0.01)


def test_decoder_relaunches_ffmpeg_when_it_ends(monkeypatch):
    fake_ffmpeg(monkeypatch, anonymizer_rtsp)
    store = LastFrameStore()
    decoder = RTSPDecoderWorker(rtsp_url="rtsp://cam", width=WIDTH, height=HEIGHT, store=store)
    decoder.start()
    try:
        # Each fake ffmpeg gives one frame then ends, as a camera that drops does
        assert wait_for(lambda: len(FakeFfmpeg.launched) >= 3)
        assert store.get() is not None
    finally:
        decoder.stop()
    assert not decoder._thread.is_alive()


def test_encoder_skips_the_frame_of_a_previous_stream(monkeypatch):
    fake_ffmpeg(monkeypatch, anonymizer_rtsp)
    store = LastFrameStore()
    store.update(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))  # left by the previous stream
    time.sleep(0.01)
    encoder = EncoderWorker(
        frame_store=store,
        box_store=anonymizer_rtsp.BoxStore(),
        width=WIDTH,
        height=HEIGHT,
        srt_out="srt://x",
        target_fps=100,
    )
    encoder.start()
    try:
        assert wait_for(lambda: FakeFfmpeg.launched)
        time.sleep(0.1)
        assert FakeFfmpeg.launched[0].written == []

        store.update(np.ones((HEIGHT, WIDTH, 3), dtype=np.uint8))
        assert wait_for(lambda: FakeFfmpeg.launched[0].written)
    finally:
        encoder.stop()


def test_stop_reaches_a_pipeline_with_a_dead_decoder():
    release = threading.Event()
    alive = threading.Thread(target=release.wait, daemon=True)
    alive.start()
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()

    stopped = []
    decoder = SimpleNamespace(_thread=dead, stop=lambda: stopped.append("decoder"))
    encoder = SimpleNamespace(_thread=alive, stop=lambda: stopped.append("encoder"))
    workers = {"cam": stream.Pipeline(decoder=decoder, encoder=encoder)}
    app = SimpleNamespace(state=SimpleNamespace(stream_workers=workers, stream_processes={}))
    try:
        assert stream._stop_first_running_stream(app) == "cam"
        assert stopped == ["encoder", "decoder"]
        assert workers == {}
    finally:
        release.set()


def test_restream_relaunches_ffmpeg_until_terminated(monkeypatch):
    fake_ffmpeg(monkeypatch, stream)
    proc = stream.RestreamProcess(["ffmpeg"], "cam")
    assert wait_for(lambda: len(FakeFfmpeg.launched) >= 3)
    assert stream.is_process_running(proc)

    proc.terminate()
    proc.wait(timeout=2)
    assert not stream.is_process_running(proc)
    launched = len(FakeFfmpeg.launched)
    time.sleep(0.05)
    assert len(FakeFfmpeg.launched) == launched


def test_restream_retries_when_ffmpeg_cannot_be_launched(monkeypatch):
    fake_ffmpeg(monkeypatch, stream)
    attempts = []

    def failing_then_fine(cmd, **kwargs):
        attempts.append(cmd)
        if len(attempts) == 1:
            raise OSError("no more processes")
        return FakeFfmpeg(cmd, **kwargs)

    monkeypatch.setattr(stream.subprocess, "Popen", failing_then_fine)
    proc = stream.RestreamProcess(["ffmpeg"], "cam")
    try:
        assert wait_for(lambda: FakeFfmpeg.launched)
    finally:
        proc.terminate()
        proc.wait(timeout=2)
