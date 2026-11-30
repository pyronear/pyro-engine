# Copyright (C) 2022-2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.


from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.parse import quote, urlencode

from dotenv import load_dotenv

SRT_PKT_SIZE = 1316
SRT_MODE = "caller"
SRT_PORT_START = 8890
SRT_STREAMID_PREFIX = "publish"

FFMPEG_PARAMS: dict[str, object] = {
    "discardcorrupt": True,
    "low_delay": True,
    "rtsp_transport": "tcp",
    "video_codec": "libx264",
    "b_frames": 0,
    "gop_size": 14,
    "bitrate": "700k",
    # Cap the rate over 1 s: without it a camera move sends bursts of several times the bitrate
    "maxrate": "700k",
    "bufsize": "700k",
    "framerate": 10,
    "preset": "veryfast",
    "tune": "zerolatency",
    "audio_disabled": True,
    "output_format": "mpegts",
}
# Overrides for the "main" stream profile: the camera main stream scaled down to 1080p
FFMPEG_MAIN_PARAMS: dict[str, object] = {
    "height": 1080,
    "gop_size": 20,
    "bitrate": "1500k",
    "maxrate": "1500k",
    "bufsize": "1500k",
}


def normalize_stream_name(name: str) -> str:
    name = name.lower().replace("_", "-")
    return re.sub(r"-\d{1,2}$", "", name)


load_dotenv()
CAM_USER: str = os.getenv("CAM_USER", "")
CAM_PWD: str = os.getenv("CAM_PWD", "")
MEDIAMTX_SERVER_IP = os.getenv("MEDIAMTX_SERVER_IP")
# Time SRT has to resend a lost packet before the receiver gives up on it. It adds to the delay seen
# by the viewer, so keep it at 2 to 4 times the round trip time of the uplink.
SRT_LATENCY_MS = int(os.getenv("SRT_LATENCY_MS", "250"))
# "sub": the camera sub stream (360p on Reolink). "main": the main stream scaled down to 1080p, far
# sharper, which needs the HEVC hardware decoder of the Pi and about twice the uplink.
STREAM_PROFILE = os.getenv("STREAM_PROFILE", "sub")

CREDENTIALS_PATH = Path("/usr/src/app/data/credentials.json")

RAW_CONFIG = {}
if CREDENTIALS_PATH.exists():
    try:
        with Path(CREDENTIALS_PATH).open("r", encoding="utf8") as f:
            RAW_CONFIG = json.load(f)
    except Exception:
        RAW_CONFIG = {}


def stream_profile(cfg: dict) -> str:
    """Profile of a camera: its own "stream_profile", else STREAM_PROFILE.

    A camera with a custom RTSP path or channel stays on it, since its main stream path is unknown.
    """
    if any(key in cfg for key in ("rtsp_path", "rtsp_channel", "channel")):
        return "sub"
    return "main" if cfg.get("stream_profile", STREAM_PROFILE) == "main" else "sub"


def build_rtsp_input_url(ip: str, cfg: dict, main: bool = False) -> str:
    username = quote(str(cfg.get("username", CAM_USER)), safe="")
    password = quote(str(cfg.get("password", CAM_PWD)), safe="")
    adapter = (cfg.get("adapter") or cfg.get("brand") or "").lower()

    if main:
        hik = "linovision" in adapter or "hikvision" in adapter
        path = "/Streaming/Channels/101" if hik else "/h264Preview_01_main"
    elif "linovision" in adapter or "hikvision" in adapter:
        channel = str(cfg.get("rtsp_channel", cfg.get("channel", "102")))
        path = cfg.get("rtsp_path", f"/Streaming/Channels/{channel}")
    else:
        path = cfg.get("rtsp_path", "/h264Preview_01_sub")

    return f"rtsp://{username}:{password}@{ip}:554/{str(path).lstrip('/')}"


def build_srt_output_url(cfg: dict) -> str:
    id_or_name = cfg.get("streamid") or cfg.get("stream_name") or cfg.get("name", "stream")

    if id_or_name.startswith(("#!::", "publish:")) or ":" in id_or_name:
        streamid = id_or_name
        safe_chars = ":,=/!"
    else:
        streamid = f"{SRT_STREAMID_PREFIX}:{normalize_stream_name(id_or_name)}"
        safe_chars = ":"

    query = urlencode(
        {
            "pkt_size": SRT_PKT_SIZE,
            "mode": SRT_MODE,
            # ffmpeg reads this option in microseconds
            "latency": SRT_LATENCY_MS * 1000,
            "streamid": streamid,
        },
        safe=safe_chars,
    )
    return f"srt://{MEDIAMTX_SERVER_IP}:{SRT_PORT_START}?{query}"


STREAMS: dict[str, dict] = {}

if RAW_CONFIG:
    for ip, cfg in RAW_CONFIG.items():
        STREAMS[ip] = {
            "input_url": build_rtsp_input_url(ip, cfg),
            "main_input_url": build_rtsp_input_url(ip, cfg, main=True),
            "profile": stream_profile(cfg),
            "output_url": build_srt_output_url(cfg),
        }
