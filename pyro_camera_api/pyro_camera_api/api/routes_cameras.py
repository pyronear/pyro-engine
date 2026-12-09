# Copyright (C) 2022-2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.


from __future__ import annotations

import logging
import time
from io import BytesIO
from typing import List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from PIL import Image
from PIL.Image import Resampling

from pyro_camera_api.camera.base import Frame
from pyro_camera_api.camera.registry import CAMERA_REGISTRY
from pyro_camera_api.core.config import RAW_CONFIG
from pyro_camera_api.services.anonymizer import paint_boxes_black, scale_and_clip_boxes
from pyro_camera_api.utils.time_utils import update_command_time

LANCZOS = Resampling.LANCZOS

router = APIRouter()
logger = logging.getLogger(__name__)

Box = Tuple[int, int, int, int]
# /frame serves HD by default: enough to look at a capture, a tenth of the pixels of a 4K one
DEFAULT_FRAME_WIDTH = 1280


@router.get("/cameras_list")
def list_cameras():
    """
    Return the list of configured camera identifiers.

    The identifiers come from the loaded RAW_CONFIG mapping and correspond
    to the keys used in CAMERA_REGISTRY and in the API endpoints.
    """
    return {"camera_ids": list(RAW_CONFIG.keys())}


@router.get("/camera_infos")
def get_camera_infos():
    """
    Return metadata for all configured cameras.

    Each entry includes the camera identifier, IP address, adapter name,
    camera type, human readable name, azimuths, and preset poses, based on
    the RAW_CONFIG content.
    """
    camera_infos = []
    for cam_id, conf in RAW_CONFIG.items():
        camera_infos.append({
            "id": conf.get("id", cam_id),
            "camera_id": cam_id,
            "ip": conf.get("ip_address", cam_id),
            "adapter": conf.get("adapter", "unknown"),
            "type": conf.get("type", "Unknown"),
            "name": conf.get("name", cam_id),
            "azimuths": conf.get("azimuths", []),
            "poses": conf.get("poses", []),
        })
    return {"cameras": camera_infos}


def _capture_impl(
    request: Request,
    camera_ip: str,
    patrol_id: Optional[int],
    anonymize: bool,
    max_age_ms: Optional[int],
    strict: bool,
    width: Optional[int],
    quality: int,
) -> Response:
    """
    Internal helper that captures a frame and applies optional anonymization.

    The function retrieves the target camera from CAMERA_REGISTRY, captures
    a snapshot, optionally applies anonymization using the latest detected
    boxes stored on app.state, optionally resizes the image by width while
    preserving aspect ratio, and returns the result as a JPEG response.

    Parameters
    ----------
    request:
        The incoming FastAPI request, used to access shared state such
        as frames and detection boxes.
    camera_ip:
        Identifier of the camera, usually the IP address used as key
        in CAMERA_REGISTRY and RAW_CONFIG.
    patrol_id:
        Optional preset pose to use before capturing, if supported by
        the camera implementation.
    anonymize:
        If true, black rectangles are drawn over regions defined by
        the latest detection boxes.
    max_age_ms:
        Maximum age in milliseconds allowed for the detection boxes.
        If the boxes are older than this value they are ignored.
    strict:
        If true and no recent boxes are available while anonymize is
        requested, the call fails with HTTP 503.
    width:
        Optional target width for the output image in pixels. Height
        is computed from the original aspect ratio.
    quality:
        JPEG quality parameter from 1 to 100. Higher means better quality
        and larger file size.

    Returns
    -------
    Response
        A FastAPI Response containing the JPEG encoded image.
    """
    update_command_time()

    cam = CAMERA_REGISTRY.get(camera_ip)
    if cam is None:
        raise HTTPException(status_code=404, detail="Unknown camera")

    img: Optional[Image.Image] = cam.capture(patrol_id=patrol_id)
    if img is None:
        raise HTTPException(status_code=500, detail="Failed to capture image")

    if anonymize:
        boxes_px_to_apply: List[Box] = []

        try:
            boxes_store = getattr(request.app.state, "boxes", None)
            frames_store = getattr(request.app.state, "frames", None)

            if boxes_store is None:
                logger.warning("boxes store not available on app.state")
            else:
                latest_boxes, ts_src = boxes_store.get()
                fresh = True
                if max_age_ms is not None:
                    fresh = (time.time() - ts_src) * 1000.0 <= max_age_ms

                if latest_boxes and fresh:
                    if frames_store is not None and frames_store.get() is not None:
                        pkt = frames_store.get()
                        src_h, src_w = pkt.array_bgr.shape[:2]
                        boxes_px_to_apply = scale_and_clip_boxes(
                            latest_boxes,
                            src_w,
                            src_h,
                            img.width,
                            img.height,
                        )
                    else:
                        boxes_px_to_apply = scale_and_clip_boxes(
                            latest_boxes,
                            img.width,
                            img.height,
                            img.width,
                            img.height,
                        )

        except Exception as exc:
            logger.warning("Using latest boxes failed: %s", exc)

        if boxes_px_to_apply:
            img = paint_boxes_black(img, boxes_px_to_apply)
        elif strict:
            raise HTTPException(status_code=503, detail="No recent boxes available for anonymization")

    if width is not None:
        try:
            aspect_ratio = img.height / img.width
            new_height = int(width * aspect_ratio)
            img = img.resize((width, new_height), LANCZOS)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to resize image: {exc}")

    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    return Response(buffer.getvalue(), media_type="image/jpeg")


@router.get("/capture")
def capture(
    request: Request,
    camera_ip: str,
    patrol_id: Optional[int] = Query(default=None),
    anonymize: bool = Query(default=True, description="Apply anonymization using latest boxes"),
    max_age_ms: Optional[int] = Query(
        default=None,
        description="Only use boxes if not older than this many milliseconds",
    ),
    strict: bool = Query(
        default=False,
        description="If true and no recent boxes are available, return 503",
    ),
    width: Optional[int] = Query(
        default=None,
        description="Resize output image to this width while preserving aspect ratio. If not provided, no resize is applied.",
    ),
    quality: int = Query(
        default=95,
        ge=1,
        le=100,
        description="JPEG quality that controls compression level. Higher means better quality and larger file size.",
    ),
):
    """
    Capture a snapshot from the requested camera.

    This endpoint captures a single image from the specified camera, optionally
    moves to a preset position, applies anonymization based on the latest
    detection boxes, and optionally resizes the image by width.

    Query parameters control anonymization, freshness of detection boxes,
    strict behavior when no boxes are available, target output width,
    and JPEG quality which controls compression.
    The response is always a JPEG image.
    """
    return _capture_impl(
        request=request,
        camera_ip=camera_ip,
        patrol_id=patrol_id,
        anonymize=anonymize,
        max_age_ms=max_age_ms,
        strict=strict,
        width=width,
        quality=quality,
    )


def _encode(image: Image.Image, quality: int) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _frame_response(frame: Frame, body: Optional[bytes] = None) -> Response:
    headers = {"X-Frame-Id": frame.id, "X-Captured-At": frame.captured_at}
    return Response(frame.jpeg if body is None else body, media_type="image/jpeg", headers=headers)


@router.get("/latest_image")
def get_latest_image(
    camera_ip: str,
    pose: int,
    quality: Optional[int] = Query(
        default=None,
        ge=1,
        le=100,
        description="Re-encode the image at this JPEG quality. By default the stored JPEG is returned as it is.",
    ),
    max_age_s: float = Query(
        default=300.0,
        gt=0,
        description="Images stored longer ago than this are treated as missing.",
    ),
):
    """
    Return the last stored image for a given camera and pose.

    Each pose keeps its last captures as JPEG: the bytes the camera sent when it sent a JPEG,
    else one encoding at quality 95. If there is no image for the requested pose, or it is older
    than max_age_s (for example a hung patrol thread), the endpoint returns HTTP 204 with an
    empty body. X-Frame-Id identifies the capture for /frame.

    Adapters with consume_on_read serve each frame once. X-Captured-At is the capture time when
    the adapter knows it, else the time the image was stored.
    """
    cam = CAMERA_REGISTRY.get(camera_ip)
    if cam is None:
        raise HTTPException(status_code=404, detail="Unknown camera")

    # Served once; a stale frame is taken too, so the adapter can store the next one.
    frame = cam.take_frame(pose) if cam.consume_on_read else cam.latest_frames().get(pose)
    if frame is None or time.monotonic() - frame.stored_at > max_age_s:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    return _frame_response(frame, None if quality is None else _encode(frame.decode(), quality))


@router.get("/frames")
def list_frames(camera_ip: str, pose: int):
    """List the stored captures of a pose, oldest first."""
    cam = CAMERA_REGISTRY.get(camera_ip)
    if cam is None:
        raise HTTPException(status_code=404, detail="Unknown camera")
    return {"frames": [{"id": f.id, "captured_at": f.captured_at, "size": len(f.jpeg)} for f in cam.frames(pose)]}


@router.get("/frame")
def get_frame(
    camera_ip: str,
    pose: int,
    frame_id: Optional[str] = Query(default=None, description="Id of the capture, as listed by /frames."),
    index: int = Query(
        default=-1,
        le=-1,
        description="Without frame_id: position from the end, -1 for the last capture, -2 for the one before.",
    ),
    original: bool = Query(default=False, description="Return the capture as stored, at its full resolution."),
    crop: Optional[str] = Query(
        default=None,
        pattern=r"^\d+,\d+,\d+,\d+$",
        description="left,top,right,bottom in pixels of the stored image, cut at native resolution.",
    ),
    width: Optional[int] = Query(
        default=None,
        ge=1,
        description=f"Resize to this width, keeping the aspect ratio. Default {DEFAULT_FRAME_WIDTH}, or no resize for a crop.",
    ),
    quality: int = Query(default=90, ge=1, le=100, description="JPEG quality of a resized or cropped image."),
):
    """
    Return one stored capture, by id or by position from the end (index=-1 is the last one).

    By default the image is resized to HD (1280 wide), decoded on the fly: a 4K capture is about
    1 MB. Use `width` and `quality` for another size or compression, `crop` for a native resolution
    region, `original=true` for the capture as stored. An image is never enlarged. HTTP 404 once
    the capture left the buffer, or when the pose has fewer captures than asked.
    """
    cam = CAMERA_REGISTRY.get(camera_ip)
    if cam is None:
        raise HTTPException(status_code=404, detail="Unknown camera")
    frames = cam.frames(pose)
    if frame_id is None:
        frame = frames[index] if len(frames) >= -index else None
    else:
        frame = next((f for f in frames if f.id == frame_id), None)
    if frame is None:
        raise HTTPException(status_code=404, detail="Unknown or expired frame")
    if original:
        return _frame_response(frame)

    image = Image.open(BytesIO(frame.jpeg))
    if crop is None:
        width = min(width or DEFAULT_FRAME_WIDTH, image.width)
        if width == image.width:
            return _frame_response(frame)
        # A reduced-size decode is enough for a resize
        image.draft("RGB", (width, max(1, round(image.height * width / image.width))))
    else:
        left, top, right, bottom = (int(v) for v in crop.split(","))
        if not (left < right <= image.width and top < bottom <= image.height):
            raise HTTPException(status_code=422, detail=f"crop outside the {image.width}x{image.height} image")
        image = image.crop((left, top, right, bottom))
        width = min(width or image.width, image.width)
    image = image.convert("RGB")
    if width != image.width:
        image = image.resize((width, max(1, round(image.height * width / image.width))), LANCZOS)
    return _frame_response(frame, _encode(image, quality))
