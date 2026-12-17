# Copyright (C) 2022-2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import importlib

import pytest

from pyro_camera_api.core import config
from pyro_camera_api.core.config import build_rtsp_input_url
from pyro_camera_api.services.stream import build_ffmpeg_restream_cmd


@pytest.mark.parametrize(
    ("cfg", "expected_path"),
    [
        ({"brand": "ctronics", "rtsp_path": "11"}, "/11"),
        ({"brand": "ctronics", "rtsp_path": "/11"}, "/11"),
        ({"brand": "linovision", "rtsp_path": "Streaming/Channels/102"}, "/Streaming/Channels/102"),
    ],
)
def test_build_rtsp_input_url_normalizes_path_and_uses_camera_credentials(monkeypatch, cfg, expected_path):
    monkeypatch.setattr("pyro_camera_api.core.config.CAM_USER", "global user")
    monkeypatch.setattr("pyro_camera_api.core.config.CAM_PWD", "global/password")
    cfg.update({"username": "camera user", "password": "camera/password"})

    assert build_rtsp_input_url("192.0.2.10", cfg) == (
        f"rtsp://camera%20user:camera%2Fpassword@192.0.2.10:554{expected_path}"
    )


def test_build_rtsp_input_url_falls_back_to_global_credentials(monkeypatch):
    monkeypatch.setattr("pyro_camera_api.core.config.CAM_USER", "global user")
    monkeypatch.setattr("pyro_camera_api.core.config.CAM_PWD", "global/password")

    assert build_rtsp_input_url("192.0.2.10", {"brand": "ctronics", "rtsp_path": "11"}) == (
        "rtsp://global%20user:global%2Fpassword@192.0.2.10:554/11"
    )


def test_srt_output_url_gives_ffmpeg_the_latency_in_microseconds(monkeypatch):
    monkeypatch.setattr(config, "MEDIAMTX_SERVER_IP", "192.0.2.1")
    monkeypatch.setattr(config, "SRT_LATENCY_MS", 400)

    assert config.build_srt_output_url({"name": "site_cam_01"}) == (
        "srt://192.0.2.1:8890?pkt_size=1316&mode=caller&latency=400000&streamid=publish:site-cam"
    )


def test_srt_output_url_keeps_a_full_streamid():
    url = config.build_srt_output_url({"streamid": "#!::r=cam,m=publish,u=user,s=secret"})

    assert url.endswith("&streamid=%23!::r=cam,m=publish,u=user,s=secret")


@pytest.mark.parametrize(("env", "expected"), [({}, 250), ({"SRT_LATENCY_MS": "600"}, 600)])
def test_srt_latency_comes_from_the_environment(monkeypatch, env, expected):
    monkeypatch.delenv("SRT_LATENCY_MS", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    try:
        latency_ms = importlib.reload(config).SRT_LATENCY_MS
        assert latency_ms == expected
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_restream_command_caps_the_bitrate():
    cmd = build_ffmpeg_restream_cmd("rtsp://cam/sub", "srt://server")

    assert cmd[cmd.index("-maxrate") + 1] == "700k"
    assert cmd[cmd.index("-bufsize") + 1] == "700k"
