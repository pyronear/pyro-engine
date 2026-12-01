# Copyright (C) 2022-2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.


from __future__ import annotations

import logging
import subprocess
import threading
from typing import cast

from fastapi import APIRouter, HTTPException, Request

from pyro_camera_api.camera.focus_manager import cancel_focus_and_wait
from pyro_camera_api.camera.protocols import FocusControl
from pyro_camera_api.camera.registry import CAMERA_REGISTRY, FOCUS_CANCEL_EVENTS
from pyro_camera_api.core.config import FFMPEG_MAIN_PARAMS, RAW_CONFIG, STREAMS
from pyro_camera_api.services.anonymizer_rtsp import EncoderWorker, RTSPDecoderWorker
from pyro_camera_api.services.stream import (
    Pipeline,
    build_ffmpeg_restream_cmd,
    get_processes,
    get_stores,
    get_workers,
    hevc_decoder_works,
    is_pipeline_running,
    is_process_running,
    log_ffmpeg_output,
    stop_any_running_stream,
)
from pyro_camera_api.utils.redact import redact_url
from pyro_camera_api.utils.time_utils import update_command_time

router = APIRouter()
logger = logging.getLogger(__name__)

# Zoom each camera had when its stream started, restored when the stream stops.
# Static varifocal cameras carry a zoom set by hand as their detection framing,
# so resetting them to 0 would lose it.
_pre_stream_zoom: dict[str, int] = {}


def _read_zoom(camera_ip: str) -> int:
    """Current zoom position of a camera, or 0 when it cannot tell."""
    try:
        zoom = (cast(FocusControl, CAMERA_REGISTRY[camera_ip]).get_focus_level() or {}).get("zoom")
    except Exception as exc:
        logger.warning("[%s] Failed to read zoom before stream, %s", camera_ip, exc)
        return 0
    return zoom if isinstance(zoom, int) else 0


# Serializes stream startup: without it, two concurrent start_stream calls
# can both pass the idempotent check and spawn two pipelines for the same
# camera. The untracked duplicate keeps streaming invisibly, so stream-aware
# guards (focus, patrol) believe no stream is running.
_START_STREAM_LOCK = threading.Lock()


@router.post("/start_stream/{camera_ip}")
def start_stream(camera_ip: str, request: Request):
    """
    Start live video streaming for a given camera.

    Two streaming modes are supported:
    - anonymizer mode: runs a decoder/encoder pipeline that overlays anonymized masks
    - restream mode: forwards video from RTSP to SRT via ffmpeg without anonymization

    Only one live stream is allowed across all cameras at a time.
    If a stream is already active for another camera, it is automatically stopped before starting the new stream.

    Returns:
        JSON response indicating the streaming mode used and whether another stream was stopped.
    """
    update_command_time()

    if camera_ip not in STREAMS:
        raise HTTPException(status_code=404, detail=f"No stream config for camera {camera_ip}")

    with _START_STREAM_LOCK:
        app = request.app
        workers = get_workers(app)
        procs = get_processes(app)

        # idempotent if already running
        if is_pipeline_running(workers.get(camera_ip)) or is_process_running(procs.get(camera_ip)):
            logger.info("Stream for %s already running", camera_ip)
            return {"message": f"Stream for {camera_ip} already running"}

        # Abort any running focus search on this camera and wait for it to release
        # the move lock, so the viewer never sees a sweep or a lens restoration.
        # Done before stopping the current stream: on timeout we return 409 without
        # having torn down a stream that was working on another camera.
        if not cancel_focus_and_wait(camera_ip):
            raise HTTPException(
                status_code=409,
                detail=f"Focus operation still running on {camera_ip}, retry in a few seconds",
            )

        # The cancel event stays set after cancel_focus_and_wait so no new focus
        # search can sneak in before the pipeline below is registered as active.
        # It must be cleared on every exit path once the stream is visible (or
        # startup failed), otherwise autofocus would be blocked forever.
        try:
            stopped_cam = stop_any_running_stream(app)
            _pre_stream_zoom[camera_ip] = _read_zoom(camera_ip)
            cfg_stream = STREAMS[camera_ip]
            use_main: bool = cfg_stream.get("profile") == "main"
            if use_main and not hevc_decoder_works(cfg_stream["main_input_url"]):
                # Decoding the 4K main stream in software does not hold real time on every Pi
                logger.warning("[%s] No working HEVC hardware decoder, streaming the sub stream instead", camera_ip)
                use_main = False
            input_url: str = cfg_stream["main_input_url" if use_main else "input_url"]
            output_url: str = cfg_stream["output_url"]
            profile = "main" if use_main else "sub"

            anonym_cfg = RAW_CONFIG.get(camera_ip, {})
            anonym_enabled: bool = bool(anonym_cfg.get("anonymizer", False))

            # anonymizer mode
            if anonym_enabled:
                frames, boxes, anonym = get_stores(app)

                width: int = int(cfg_stream.get("width", 1920 if use_main else 640))
                height: int = int(cfg_stream.get("height", 1080 if use_main else 360))
                fps: int = int(cfg_stream.get("fps", 10))
                rtsp_transport: str = cfg_stream.get("rtsp_transport", "tcp")

                try:
                    anonym._conf = float(cfg_stream.get("conf", getattr(anonym, "_conf", 0.35)))
                except Exception as exc:
                    logger.warning("Failed to parse conf from stream config, using default: %s", exc)

                decoder = RTSPDecoderWorker(
                    rtsp_url=input_url,
                    width=width,
                    height=height,
                    fps=fps,
                    rtsp_transport=rtsp_transport,
                    store=frames,
                    main=use_main,
                )
                # 1 s rate cap in both profiles, at the bitrate of the main profile when it is used
                main_rate = str(FFMPEG_MAIN_PARAMS["bitrate"])
                encoder = EncoderWorker(
                    frame_store=frames,
                    box_store=boxes,
                    width=width,
                    height=height,
                    srt_out=output_url,
                    target_fps=fps,
                    bitrate=main_rate if use_main else "700k",
                    maxrate=main_rate if use_main else "900k",
                    bufsize=main_rate if use_main else "800k",
                )

                workers[camera_ip] = Pipeline(decoder=decoder, encoder=encoder)
                logger.info("[%s] Start pipeline, rtsp %s, srt %s", camera_ip, redact_url(input_url), output_url)
                decoder.start()
                encoder.start()

                return {
                    "message": f"Stream started for {camera_ip}",
                    "previous_stream": stopped_cam or "None",
                    "mode": "anonymizer",
                    "profile": profile,
                }

            # restream mode
            cmd = build_ffmpeg_restream_cmd(input_url=input_url, output_url=output_url, main=use_main)
            logger.info("[%s] Starting ffmpeg restream to %s", camera_ip, output_url)
            logger.debug("[%s] ffmpeg command: %s", camera_ip, " ".join(redact_url(part) for part in cmd))
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            procs[camera_ip] = proc
            threading.Thread(target=log_ffmpeg_output, args=(proc, camera_ip), daemon=True).start()

            return {
                "message": f"Stream started for {camera_ip}",
                "previous_stream": stopped_cam or "None",
                "mode": "restream",
                "profile": profile,
            }
        finally:
            FOCUS_CANCEL_EVENTS[camera_ip].clear()


@router.post("/stop_stream")
def stop_stream(request: Request):
    """
    Stop the currently running live stream, regardless of which camera is streaming.

    After stopping streaming, a best-effort zoom reset restores the zoom the
    camera had when the stream started (0 if unknown), for cameras that support
    zoom control. Failures during zoom reset are ignored.

    Returns:
        JSON confirmation and camera IP whose stream was stopped,
        or a message indicating that no stream was active.
    """
    update_command_time()
    app = request.app
    # Same lock as startup: a concurrent start_stream for this camera must not
    # have its freshly saved zoom popped by this stop.
    with _START_STREAM_LOCK:
        stopped_cam = stop_any_running_stream(app)
        if not stopped_cam:
            return {"message": "No active stream was running"}
        cam = CAMERA_REGISTRY.get(stopped_cam)
        if cam:
            zoom = _pre_stream_zoom.pop(stopped_cam, 0)
            try:
                cast(FocusControl, cam).start_zoom_focus(position=zoom)
                logger.info("[%s] Zoom reset to position %s after stream stop", stopped_cam, zoom)
            except Exception as exc:
                logger.warning("[%s] Failed to reset zoom, %s", stopped_cam, exc)
    return {"message": f"Stream for {stopped_cam} stopped. Zoom reset if supported.", "camera_ip": stopped_cam}


@router.get("/status")
def stream_status(request: Request):
    """
    Return an overview of active streaming processes.

    A stream may be powered by:
        - a decoder/encoder pipeline (anonymizer mode)
        - an ffmpeg restream process (restream mode)

    Returns:
        Dict listing camera IDs with active anonymizer pipelines and/or FFmpeg processes,
        or a message if no stream is running.
    """
    app = request.app
    workers = get_workers(app)
    procs = get_processes(app)
    active_workers = [cam_id for cam_id, p in workers.items() if is_pipeline_running(p)]
    active_procs = [cam_id for cam_id, pr in procs.items() if is_process_running(pr)]
    if active_workers or active_procs:
        return {"active_pipelines": active_workers, "active_ffmpeg": active_procs}
    return {"message": "No stream is running"}


@router.get("/is_stream_running/{camera_ip}")
def is_stream_running(camera_ip: str, request: Request):
    """
    Check whether the given camera is currently streaming.

    Returns:
        JSON object containing the camera IP and a boolean flag indicating whether
        an anonymizer pipeline or an FFmpeg process is active for this camera.
    """
    app = request.app
    workers = get_workers(app)
    procs = get_processes(app)
    running = bool(is_pipeline_running(workers.get(camera_ip)) or is_process_running(procs.get(camera_ip)))
    return {"camera_ip": camera_ip, "running": running}
