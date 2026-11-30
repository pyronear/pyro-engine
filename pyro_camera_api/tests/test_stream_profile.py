# Copyright (C) 2022-2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.


from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from pyro_camera_api.api import routes_stream
from pyro_camera_api.core import config
from pyro_camera_api.services import stream
from pyro_camera_api.services.anonymizer_rtsp import EncoderWorker, build_decoder_cmd


@pytest.mark.parametrize(
    ("default", "cfg", "expected"),
    [
        ("sub", {}, "sub"),
        ("main", {}, "main"),
        ("sub", {"stream_profile": "main"}, "main"),
        ("main", {"stream_profile": "sub"}, "sub"),
        ("main", {"stream_profile": "typo"}, "sub"),
        # the main stream path of a camera with a custom path is unknown
        ("main", {"rtsp_path": "11"}, "sub"),
        ("main", {"rtsp_channel": "202"}, "sub"),
        ("main", {"channel": "202"}, "sub"),
    ],
)
def test_stream_profile(monkeypatch, default, cfg, expected):
    monkeypatch.setattr(config, "STREAM_PROFILE", default)

    assert config.stream_profile(cfg) == expected


@pytest.mark.parametrize(
    ("brand", "path"),
    [
        ("reolink", "/h264Preview_01_main"),
        ("linovision", "/Streaming/Channels/101"),
        ("hikvision", "/Streaming/Channels/101"),
    ],
)
def test_main_rtsp_input_url(monkeypatch, brand, path):
    monkeypatch.setattr(config, "CAM_USER", "user")
    monkeypatch.setattr(config, "CAM_PWD", "pwd")

    assert (
        config.build_rtsp_input_url("192.0.2.10", {"brand": brand}, main=True)
        == f"rtsp://user:pwd@192.0.2.10:554{path}"
    )


def test_main_restream_command_decodes_in_hardware_and_scales_down():
    cmd = stream.build_ffmpeg_restream_cmd("rtsp://cam/main", "srt://server", main=True)

    assert cmd.index("-hwaccel") < cmd.index("-i")
    assert cmd[cmd.index("-vf") + 1] == "select=st(0\\,max(ld(0)\\,key)),fps=10,scale=-2:1080"
    assert [cmd[cmd.index(opt) + 1] for opt in ("-b:v", "-maxrate", "-bufsize")] == ["1500k"] * 3


def test_sub_restream_command_is_unchanged():
    cmd = stream.build_ffmpeg_restream_cmd("rtsp://cam/sub", "srt://server")

    assert "-hwaccel" not in cmd
    assert "-vf" not in cmd
    assert cmd[cmd.index("-b:v") + 1] == "700k"


def test_main_decoder_command_restarts_timestamps_after_the_dropped_frames():
    cmd = build_decoder_cmd("rtsp://cam/main", 1920, 1080, main=True)

    assert cmd[1:3] == ["-hwaccel", "drm"]
    assert cmd[cmd.index("-vf") + 1].endswith(",setpts=PTS-STARTPTS")
    assert "-vf" not in build_decoder_cmd("rtsp://cam/sub", 640, 360)


@pytest.mark.parametrize(
    ("driver", "has_device", "expected"),
    [
        ("rpi-hevc-dec", True, True),
        ("rpivid", True, True),
        ("rpi-hevc-dec", False, False),
        ("pispbe-input", True, False),
    ],
)
def test_hevc_decoder_available(monkeypatch, tmp_path, driver, has_device, expected):
    (tmp_path / "sys" / "video19").mkdir(parents=True)
    (tmp_path / "sys" / "video19" / "name").write_text(f"{driver}\n")
    (tmp_path / "dev").mkdir()
    if has_device:
        (tmp_path / "dev" / "video19").touch()
    monkeypatch.setattr(stream, "V4L_SYSFS", tmp_path / "sys")
    monkeypatch.setattr(stream, "DEV", tmp_path / "dev")

    assert stream.hevc_decoder_available() is expected


@pytest.mark.parametrize(
    ("decoder", "profile", "url"), [(True, "main", "rtsp://cam/main"), (False, "sub", "rtsp://cam/sub")]
)
def test_start_stream_falls_back_to_the_sub_stream_without_the_decoder(decoder, profile, url):
    streams = {
        "cam": {
            "input_url": "rtsp://cam/sub",
            "main_input_url": "rtsp://cam/main",
            "profile": "main",
            "output_url": "srt://x",
        }
    }
    request = MagicMock(app=SimpleNamespace(state=SimpleNamespace(stream_workers={}, stream_processes={})))
    module = "pyro_camera_api.api.routes_stream."
    with (
        patch.dict(module + "STREAMS", streams, clear=True),
        patch.dict(module + "RAW_CONFIG", {"cam": {}}, clear=True),
        patch(module + "cancel_focus_and_wait", return_value=True),
        patch(module + "_read_zoom", return_value=0),
        patch(module + "hevc_decoder_works", return_value=decoder),
        patch(module + "threading.Thread"),
        patch(module + "subprocess.Popen") as popen,
    ):
        response = routes_stream.start_stream("cam", request)

    cmd = popen.call_args.args[0]
    assert response["profile"] == profile
    assert cmd[cmd.index("-i") + 1] == url
    assert ("-hwaccel" in cmd) is decoder


def test_encoder_skips_a_frame_left_by_a_stream_of_another_size():
    frames = MagicMock()
    frames.get.return_value = SimpleNamespace(array_bgr=np.zeros((360, 640, 3), np.uint8), ts=1.0)
    encoder = EncoderWorker(frame_store=frames, box_store=MagicMock(), width=1920, height=1080, srt_out="srt://x")
    encoder._proc = MagicMock()
    encoder._open = lambda: None
    encoder._close = lambda: None
    frames.get.side_effect = lambda: (encoder._stop.set(), frames.get.return_value)[1]

    encoder._run()

    encoder._proc.stdin.write.assert_not_called()


FLAT = bytes([81]) * (64 * 36)
PICTURE = bytes(range(256)) * 9


@pytest.mark.parametrize(
    ("device", "stdout", "expected", "cached"),
    [
        (True, PICTURE * 3, True, True),
        # FFmpeg build not matching the kernel: every frame fails and comes out flat
        (True, FLAT * 3, False, False),
        (True, PICTURE + FLAT, False, False),
        # camera not answering: nothing learnt, the next stream checks again
        (True, b"", False, None),
        (False, PICTURE * 3, False, False),
    ],
)
def test_hevc_decoder_works(monkeypatch, device, stdout, expected, cached):
    monkeypatch.setattr(stream, "_hevc_decoder_ok", None)
    monkeypatch.setattr(stream, "hevc_decoder_available", lambda: device)
    with patch("pyro_camera_api.services.stream.subprocess.run", return_value=SimpleNamespace(stdout=stdout)) as run:
        assert stream.hevc_decoder_works("rtsp://cam/main") is expected
        calls = run.call_count
        assert stream.hevc_decoder_works("rtsp://cam/main") is expected

    assert stream._hevc_decoder_ok is cached
    # a conclusive check is not run again
    assert run.call_count == (calls if cached is not None else calls + 1)
