# Copyright (C) 2022-2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

from __future__ import annotations

import logging
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional, cast

from pyro_camera_api.camera.protocols import FocusControl
from pyro_camera_api.camera.registry import CAMERA_REGISTRY
from pyro_camera_api.core.config import FFMPEG_MAIN_PARAMS, FFMPEG_PARAMS
from pyro_camera_api.services.anonymizer_rtsp import (
    FROM_FIRST_KEYFRAME,
    AnonymizerWorker,
    BoxStore,
    EncoderWorker,
    LastFrameStore,
    RTSPDecoderWorker,
)
from pyro_camera_api.utils.time_utils import seconds_since_last_command

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger(__name__)


@dataclass
class Pipeline:
    """Simple container for a decoder plus encoder worker."""

    decoder: RTSPDecoderWorker
    encoder: EncoderWorker


# Optional global app reference for the idle stopper
_APP: Optional["FastAPI"] = None

# Serializes stream startup and every stop path. Without it, two concurrent
# start_stream calls can both pass the idempotent check and spawn two
# pipelines for the same camera; the untracked duplicate keeps streaming
# invisibly, so stream-aware guards (focus, patrol) believe no stream is
# running. Reentrant because start_stream stops the previous stream while
# holding it.
STREAM_LOCK = threading.RLock()

# Zoom each camera had when its stream started, restored when the stream stops.
# Static varifocal cameras carry a zoom set by hand as their detection framing,
# so resetting them to 0 would lose it.
_pre_stream_zoom: dict[str, int] = {}


def save_pre_stream_zoom(camera_id: str) -> None:
    """Remember the camera's current zoom, or 0 when it cannot tell.

    A value still saved means the camera's last stream died without a stop
    (or failed to start): its zoom was never restored and the camera may still
    sit at the stream zoom, so the first saved value is kept.
    """
    # ponytail: a dead stream's zoom is restored only at its next stream stop
    if camera_id in _pre_stream_zoom:
        return
    try:
        zoom = (cast(FocusControl, CAMERA_REGISTRY[camera_id]).get_focus_level() or {}).get("zoom")
    except Exception as exc:
        logger.warning("[%s] Failed to read zoom before stream, %s", camera_id, exc)
        zoom = None
    _pre_stream_zoom[camera_id] = zoom if isinstance(zoom, int) else 0


def _restore_zoom(camera_id: str) -> None:
    """Best-effort return to the pre-stream zoom; failures are logged only."""
    zoom = _pre_stream_zoom.pop(camera_id, 0)
    cam = CAMERA_REGISTRY.get(camera_id)
    if cam is None or not hasattr(cam, "start_zoom_focus"):
        return
    try:
        cast(FocusControl, cam).start_zoom_focus(position=zoom)
        logger.info("[%s] Zoom reset to position %s after stream stop", camera_id, zoom)
    except Exception as exc:
        logger.warning("[%s] Failed to reset zoom, %s", camera_id, exc)


def set_app_for_stream(app: "FastAPI") -> None:
    """
    Store the FastAPI app so that background helpers like stop_stream_if_idle
    can operate without a Request object.
    """
    global _APP
    _APP = app


def is_camera_streaming(camera_id: str, app: Optional["FastAPI"] = None) -> bool:
    """
    True if a live pipeline or ffmpeg restream is running for this camera.

    Single source of truth for stream-activity checks. Uses the app stored by
    set_app_for_stream when none is passed, so it works outside request context.
    """
    app = app if app is not None else _APP
    if app is None:
        return False
    try:
        if is_pipeline_running(get_workers(app).get(camera_id)):
            return True
        return is_process_running(get_processes(app).get(camera_id))
    except Exception as exc:
        logger.debug("Could not check stream state for %s: %s", camera_id, exc)
        return False


def get_workers(app: "FastAPI") -> dict[str, Pipeline]:
    """Return the mapping camera_id -> Pipeline from app.state."""
    return cast(dict[str, Pipeline], getattr(app.state, "stream_workers", {}))


def get_processes(app: "FastAPI") -> dict[str, subprocess.Popen]:
    """Return the mapping camera_id -> ffmpeg process from app.state."""
    return cast(dict[str, subprocess.Popen], getattr(app.state, "stream_processes", {}))


def get_stores(app: "FastAPI") -> tuple[LastFrameStore, BoxStore, AnonymizerWorker]:
    """
    Return the shared frame and box stores plus the anonymizer worker
    from app.state.
    """
    frames = cast(LastFrameStore, app.state.frames)
    boxes = cast(BoxStore, app.state.boxes)
    anonym = cast(AnonymizerWorker, app.state.anonymizer)
    return frames, boxes, anonym


# ---------------------------------------------------------------------------
# Helpers for pipelines and ffmpeg processes
# ---------------------------------------------------------------------------


def is_thread_alive(obj: object) -> bool:
    """Return True if obj has a live _thread attribute."""
    try:
        thr = getattr(obj, "_thread", None)
        return isinstance(thr, threading.Thread) and thr.is_alive()
    except Exception:
        return False


def is_pipeline_running(p: Optional[Pipeline]) -> bool:
    """Return True if both decoder and encoder threads are alive."""
    if p is None:
        return False
    return is_thread_alive(p.decoder) and is_thread_alive(p.encoder)


def is_process_running(proc: Optional[subprocess.Popen]) -> bool:
    """Return True if an ffmpeg process is still running."""
    return bool(proc and proc.poll() is None)


def log_ffmpeg_output(proc: subprocess.Popen, camera_id: str) -> None:
    """Log ffmpeg stderr lines for a given camera."""
    if not proc.stderr:
        return
    for line in iter(proc.stderr.readline, b""):
        if not line:
            break
        logger.debug("[ffmpeg %s] %s", camera_id, line.decode(errors="ignore").rstrip())


# Names of the Raspberry Pi HEVC decoder in /sys/class/video4linux (Pi 5, Pi 4)
HEVC_DECODERS = {"rpi-hevc-dec", "rpivid"}
V4L_SYSFS = Path("/sys/class/video4linux")
DEV = Path("/dev")


def hevc_decoder_available() -> bool:
    """True when the HEVC hardware decoder of the Pi is passed to this container."""
    for name in V4L_SYSFS.glob("video*/name"):
        try:
            if name.read_text().strip() in HEVC_DECODERS and (DEV / name.parent.name).exists():
                return True
        except OSError:
            continue
    return False


# Set once the decode check below has seen a real picture: the kernel and FFmpeg of a running
# container do not change. A failed check is not kept, a camera in full darkness is flat too.
_hevc_decoder_ok = False
_CHECK_SIZE = (64, 36)


def hevc_decoder_works(input_url: str) -> bool:
    """True when the hardware decoder gives real pictures of this main stream.

    An FFmpeg build that does not match the kernel of the Pi fails on every frame without an error
    and hands back flat green pictures, so the device being there is not enough: a few frames are
    decoded, and a flat one means the decoder cannot be used for this stream.
    """
    global _hevc_decoder_ok
    if _hevc_decoder_ok:
        return True
    if not hevc_decoder_available():
        return False

    width, height = _CHECK_SIZE
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-hwaccel", "drm", "-rtsp_transport", "tcp", "-i", input_url]
    cmd += ["-vf", f"{FROM_FIRST_KEYFRAME},scale={width}:{height},format=gray", "-frames:v", "3"]
    cmd += ["-f", "rawvideo", "pipe:1"]
    try:
        frames = subprocess.run(cmd, capture_output=True, timeout=20, check=False).stdout
    except subprocess.TimeoutExpired:
        frames = b""

    last = frames[-width * height :]
    if len(frames) < width * height:
        logger.warning("HEVC decoder check got no frame from the camera")
    elif min(last) == max(last):
        logger.warning(
            "HEVC hardware decoder returns flat frames: FFmpeg and kernel do not match, or the image is black"
        )
    else:
        _hevc_decoder_ok = True
    return _hevc_decoder_ok


def main_video_filter(fps: int, height: int) -> str:
    return f"{FROM_FIRST_KEYFRAME},fps={fps},scale=-2:{height}"


def build_ffmpeg_restream_cmd(input_url: str, output_url: str, main: bool = False) -> list[str]:
    """
    Build an ffmpeg command that restreams RTSP to SRT without decode in Python.

    Uses FFMPEG_PARAMS from config, with safe defaults if keys are missing. With `main`, the input
    is the camera main stream: it is decoded by the hardware decoder and scaled down.
    """
    params = FFMPEG_PARAMS if isinstance(FFMPEG_PARAMS, dict) else {}
    if main:
        params = {**params, **FFMPEG_MAIN_PARAMS}

    def get(key: str, default):
        return params.get(key, default)

    cmd: list[str] = ["ffmpeg", "-hide_banner", "-loglevel", "warning"]
    if main:
        cmd += ["-hwaccel", "drm"]
    if get("discardcorrupt", True):
        cmd += ["-fflags", "discardcorrupt+nobuffer"]
    if get("low_delay", True):
        cmd += ["-flags", "low_delay"]

    cmd += ["-rtsp_transport", get("rtsp_transport", "tcp"), "-i", input_url]
    if main:
        cmd += ["-vf", main_video_filter(int(get("framerate", 10)), int(get("height", 1080)))]
    cmd += [
        "-c:v",
        get("video_codec", "libx264"),
        "-bf",
        str(get("b_frames", 0)),
        "-g",
        str(get("gop_size", 14)),
        "-b:v",
        get("bitrate", "700k"),
        "-maxrate",
        get("maxrate", "700k"),
        "-bufsize",
        get("bufsize", "700k"),
        "-r",
        str(get("framerate", 10)),
        "-preset",
        get("preset", "veryfast"),
        "-tune",
        get("tune", "zerolatency"),
        "-flush_packets",
        "1",
    ]
    if get("audio_disabled", True):
        cmd.append("-an")

    cmd += ["-f", get("output_format", "mpegts"), output_url]
    return cmd


# ---------------------------------------------------------------------------
# Stop logic used by both endpoints and idle stopper
# ---------------------------------------------------------------------------


def stop_any_running_stream(app: Optional["FastAPI"]) -> Optional[str]:
    """
    Stop one active stream, whether decoder plus encoder pipeline
    or a plain ffmpeg restream process, then restore the zoom the camera had
    when its stream started.

    Priority is to stop pipelines first, then processes.
    Returns the camera_id that was stopped or None if nothing was running.
    """
    with STREAM_LOCK:
        stopped = _stop_first_running_stream(app)
        if stopped:
            _restore_zoom(stopped)
        return stopped


def _stop_first_running_stream(app: Optional["FastAPI"]) -> Optional[str]:
    global _APP

    if app is None:
        app = _APP

    if app is None:
        return None

    workers = get_workers(app)
    for camera_id, pipeline in list(workers.items()):
        if is_pipeline_running(pipeline):
            try:
                pipeline.encoder.stop()
            except Exception as exc:
                logger.warning("Failed to stop encoder for %s, %s", camera_id, exc)
            try:
                pipeline.decoder.stop()
            except Exception as exc:
                logger.warning("Failed to stop decoder for %s, %s", camera_id, exc)
            workers.pop(camera_id, None)
            return camera_id

    procs = get_processes(app)
    for camera_id, proc in list(procs.items()):
        if is_process_running(proc):
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except Exception:
                    proc.kill()
            except Exception as exc:
                logger.warning("Failed to stop ffmpeg for %s, %s", camera_id, exc)
            procs.pop(camera_id, None)
            return camera_id

    return None


# ---------------------------------------------------------------------------
# Idle stopper thread entry point
# ---------------------------------------------------------------------------


def stop_stream_if_idle(
    check_interval_seconds: float = 10.0,
    idle_timeout_seconds: float = 120.0,
) -> None:
    """
    Background loop that checks last command time and stops the current stream
    if the system has been idle for more than idle_timeout_seconds.

    This expects set_app_for_stream(app) to have been called once at startup.
    """
    while True:
        time.sleep(check_interval_seconds)
        try:
            if seconds_since_last_command() > idle_timeout_seconds:
                stopped = stop_any_running_stream(app=None)
                if stopped:
                    logger.info("Stream for %s stopped due to inactivity", stopped)
        except Exception as exc:
            logger.warning("Idle stopper error, %s", exc)
