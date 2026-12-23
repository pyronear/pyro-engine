# Copyright (C) 2022-2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.


from __future__ import annotations

import logging
import time
from typing import cast

logger = logging.getLogger(__name__)

from fastapi import APIRouter, HTTPException

from pyro_camera_api.camera import maintenance
from pyro_camera_api.camera.base import FocusAbortedError, FocusMixin, PTZMixin
from pyro_camera_api.camera.focus_manager import focus_abort_requested, stream_is_active
from pyro_camera_api.camera.protocols import FocusControl
from pyro_camera_api.camera.registry import CAMERA_REGISTRY, MOVE_LOCKS
from pyro_camera_api.utils.time_utils import update_command_time

router = APIRouter()


@router.post("/manual")
def manual_focus(camera_ip: str, position: int):
    """
    Set a manual focus level for a camera in [0,1000].

    The camera must support manual focus via FocusMixin.
    `position` is applied directly to the camera's focus motor.
    """
    update_command_time()

    cam = CAMERA_REGISTRY.get(camera_ip)
    if cam is None:
        raise HTTPException(status_code=404, detail="Camera not found")

    if not isinstance(cam, FocusMixin):
        raise HTTPException(status_code=400, detail="Camera does not support manual focus")

    try:
        result = cam.set_manual_focus(position)
    except RuntimeError as exc:
        logger.warning("Manual focus unavailable for %s: %s", camera_ip, exc)
        raise HTTPException(status_code=503, detail="Focus service unavailable") from exc

    return {
        "status": "manual_focus",
        "camera_ip": camera_ip,
        "position": position,
        "result": result,
    }


@router.post("/set_autofocus")
def toggle_autofocus(camera_ip: str, disable: bool = True):
    """
    Enable or disable autofocus mode on a camera.

    When `disable` is True autofocus is turned off and manual control can be applied.
    When `disable` is False autofocus is activated if supported by the adapter.
    """
    update_command_time()

    cam = CAMERA_REGISTRY.get(camera_ip)
    if cam is None:
        raise HTTPException(status_code=404, detail="Camera not found")

    if not hasattr(cam, "set_auto_focus"):
        raise HTTPException(status_code=400, detail="Camera does not support autofocus control")

    result = cast(FocusControl, cam).set_auto_focus(disable)

    return {
        "status": "autofocus",
        "camera_ip": camera_ip,
        "disabled": disable,
        "result": result,
    }


@router.get("/status")
def get_focus_status(camera_ip: str):
    """
    Return the current autofocus and zoom information exposed by the camera.

    The adapter must implement get_focus_level which typically returns
    the current focus position and zoom position encoded in a device specific structure.
    """
    update_command_time()

    cam = CAMERA_REGISTRY.get(camera_ip)
    if cam is None:
        raise HTTPException(status_code=404, detail="Camera not found")

    if not hasattr(cam, "get_focus_level"):
        raise HTTPException(status_code=400, detail="Camera does not expose focus status")

    try:
        data = cast(FocusControl, cam).get_focus_level()
    except RuntimeError as exc:
        logger.warning("Focus status unavailable for %s: %s", camera_ip, exc)
        raise HTTPException(status_code=503, detail="Focus service unavailable") from exc
    if not data:
        raise HTTPException(status_code=500, detail="Could not retrieve focus level")

    return {"camera_ip": camera_ip, "focus_data": data}


@router.post("/focus_finder")
def run_focus_optimization(camera_ip: str, save_images: bool = False):
    """
    Run the autofocus search algorithm and return the optimal focus position.

    This operation is supported only on PTZ cameras implementing FocusMixin.
    If the camera exposes PTZ presets the algorithm tries moving to the second
    preset before the optimization step when available.
    The optional `save_images` parameter allows storing captured frames generated
    during the autofocus process.

    Live streaming has priority: the search is refused (409) while a stream is
    active, and a stream started mid-search aborts it (409). The per-camera
    move lock is held for the whole search so stream startup can wait for a
    clean abort (409 when the camera is already busy). A maintenance refuses and
    aborts the search the same way.
    """
    update_command_time()

    cam = CAMERA_REGISTRY.get(camera_ip)
    if cam is None:
        raise HTTPException(status_code=404, detail="Camera not found")

    if not isinstance(cam, FocusMixin):
        raise HTTPException(status_code=400, detail="Camera does not support autofocus")

    if getattr(cam, "cam_type", "static") == "static":
        raise HTTPException(status_code=400, detail="Autofocus is not supported for static cameras")

    if stream_is_active(camera_ip):
        raise HTTPException(status_code=409, detail="Stream active, focus optimization refused")

    if maintenance.remaining() > 0:
        raise HTTPException(status_code=409, detail="Maintenance in progress, focus optimization refused")

    lock = MOVE_LOCKS[camera_ip]
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Camera busy, focus optimization refused")
    try:
        # Re-check under the lock: a stream or a maintenance may have started in between
        if focus_abort_requested(camera_ip):
            raise HTTPException(status_code=409, detail="Stream or maintenance active, focus optimization refused")

        if isinstance(cam, PTZMixin):
            cam_poses = getattr(cam, "cam_poses", None)
            if cam_poses and len(cam_poses) > 1:
                pose1 = cam_poses[1]
                try:
                    cam.move_camera("ToPos", idx=pose1, speed=50)
                    time.sleep(1)
                except Exception as exc:
                    logger.warning("Could not move camera to pose %s before focus: %s", pose1, exc)

        best_position = cast(FocusControl, cam).focus_finder(
            save_images=save_images,
            should_abort=lambda: focus_abort_requested(camera_ip),
        )
    except FocusAbortedError:
        raise HTTPException(status_code=409, detail="Focus search aborted by a stream or a maintenance")
    finally:
        lock.release()

    return {
        "camera_ip": camera_ip,
        "best_focus_position": best_position,
        "status": "focus_updated",
    }
