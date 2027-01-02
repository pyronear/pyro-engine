# Copyright (C) 2022-2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.


"""Resolve the local pose -> azimuth mapping from the platform API.

credentials.json no longer carries azimuths, only local pose presets and
platform pose ids. The platform stores each pose's azimuth together with its
``patrol_id`` (the local pose preset index), so the mapping is fetched with the
camera's own token from ``GET /api/v1/poses/`` and applied to the adapters that
dead-reckon their azimuth (Reolink-style). An ``azimuths`` list present in
credentials.json still takes precedence (legacy configs).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Dict, List, Tuple

import requests

from pyro_camera_api.camera.base import PTZMixin
from pyro_camera_api.camera.registry import CAMERA_REGISTRY, RAW_CONFIG

logger = logging.getLogger(__name__)

RETRY_INTERVAL_S = 60.0
MAX_INCOMPLETE_BACKOFF_S = 3600.0


def _fetch_pose_azimuths(
    api_url: str,
    token: str,
    timeout: float = 10.0,
    *,
    log_skipped: bool = True,
) -> Tuple[Dict[int, float], List[object]]:
    """Fetch poses and return ``(patrol_id -> azimuth, skipped_pose_ids)``."""
    url = api_url.rstrip("/") + "/api/v1/poses/"
    resp = requests.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=timeout)
    resp.raise_for_status()
    mapping: Dict[int, float] = {}
    skipped_ids: List[object] = []
    for pose in resp.json():
        patrol_id = pose.get("patrol_id")
        if patrol_id is None:
            pose_id = pose.get("id")
            skipped_ids.append(pose_id)
            if log_skipped:
                logger.warning("Pose %s has no patrol_id, skipping", pose_id)
            continue
        mapping[int(patrol_id)] = float(pose["azimuth"]) % 360.0
    return mapping, skipped_ids


def fetch_pose_azimuths(api_url: str, token: str, timeout: float = 10.0) -> Dict[int, float]:
    """Fetch the authenticated camera's active poses and map patrol_id -> azimuth."""
    mapping, _ = _fetch_pose_azimuths(api_url, token, timeout=timeout, log_skipped=True)
    return mapping


def _resolve_camera_azimuths(
    cam: PTZMixin,
    mapping: Dict[int, float],
    *,
    log_missing: bool = True,
) -> Tuple[bool, List[int]]:
    """Apply ``mapping`` to ``cam`` and return ``(resolved, missing_poses)``."""
    poses = cam.cam_poses
    missing = [p for p in poses if p not in mapping]
    if missing:
        if log_missing:
            logger.warning("Poses %s have no azimuth in the platform API (mapping: %s)", missing, mapping)
        return False, missing
    cam.cam_azimuths = [mapping[p] for p in poses]
    return True, []


def resolve_camera_azimuths(cam: PTZMixin, mapping: Dict[int, float]) -> bool:
    """Set cam.cam_azimuths aligned with cam.cam_poses from the fetched mapping.

    Returns False (and leaves the camera untouched) when any local pose has no
    azimuth in the mapping, so a partial list can never desynchronize the
    pose-index-based lookup used by the adapters.
    """
    resolved, _ = _resolve_camera_azimuths(cam, mapping, log_missing=True)
    return resolved


def _cameras_needing_azimuths() -> List[str]:
    """Tracked-azimuth PTZ cameras with poses but no azimuth mapping yet."""
    out = []
    for key, cam in CAMERA_REGISTRY.items():
        if not isinstance(cam, PTZMixin) or cam.azimuth_source != "tracked":
            continue
        if not cam.cam_poses or cam.cam_azimuths:
            continue
        out.append(key)
    return out


def _clear_camera_state(
    key: str,
    last_skipped_poses: Dict[str, Tuple[str, ...]],
    last_missing_azimuths: Dict[str, Tuple[int, ...]],
    incomplete_streak: Dict[str, int],
    next_retry_at: Dict[str, float],
) -> None:
    last_skipped_poses.pop(key, None)
    last_missing_azimuths.pop(key, None)
    incomplete_streak.pop(key, None)
    next_retry_at.pop(key, None)


def azimuth_sync_loop(stop_flag: threading.Event) -> None:
    """Background loop: fetch pose azimuths until every camera is resolved.

    Runs at startup and retries every RETRY_INTERVAL_S on network or HTTP
    errors so an unreachable platform API at boot only delays azimuth
    availability instead of failing camera registration. When the API answers
    with incomplete pose data, retries back off exponentially up to
    MAX_INCOMPLETE_BACKOFF_S and identical warnings are logged only once per
    change. Exits once nothing is left to resolve.
    """
    api_url = os.environ.get("API_URL", "")
    if not api_url:
        if _cameras_needing_azimuths():
            logger.warning("API_URL not set; pose azimuths cannot be fetched, azimuth will stay unknown")
        return

    no_token: set[str] = set()
    last_skipped_poses: Dict[str, Tuple[str, ...]] = {}
    last_missing_azimuths: Dict[str, Tuple[int, ...]] = {}
    incomplete_streak: Dict[str, int] = {}
    next_retry_at: Dict[str, float] = {}

    while not stop_flag.is_set():
        pending = [k for k in _cameras_needing_azimuths() if k not in no_token]
        if not pending:
            logger.info("Azimuth sync complete")
            return

        now = time.monotonic()
        for key in pending:
            if next_retry_at.get(key, 0.0) > now:
                continue

            cam = CAMERA_REGISTRY[key]
            token = RAW_CONFIG.get(key, {}).get("token")
            if not token:
                logger.warning("[%s] No token in credentials.json; cannot fetch pose azimuths", key)
                no_token.add(key)
                _clear_camera_state(key, last_skipped_poses, last_missing_azimuths, incomplete_streak, next_retry_at)
                continue
            try:
                mapping, skipped_ids = _fetch_pose_azimuths(api_url, token, log_skipped=False)
            except Exception as exc:
                logger.warning("[%s] Failed to fetch pose azimuths, will retry: %s", key, exc)
                incomplete_streak.pop(key, None)
                next_retry_at[key] = time.monotonic() + RETRY_INTERVAL_S
                continue

            if skipped_ids:
                skipped_by_key = {f"{type(pid).__name__}:{pid!r}": pid for pid in skipped_ids}
                skipped_key = tuple(sorted(skipped_by_key))
                if skipped_key != last_skipped_poses.get(key):
                    for pid_key in skipped_key:
                        logger.warning("[%s] Pose %s has no patrol_id, skipping", key, skipped_by_key[pid_key])
                    last_skipped_poses[key] = skipped_key
            else:
                last_skipped_poses.pop(key, None)

            if not isinstance(cam, PTZMixin):
                next_retry_at[key] = time.monotonic() + RETRY_INTERVAL_S
                continue

            resolved, missing = _resolve_camera_azimuths(cam, mapping, log_missing=False)
            if resolved:
                logger.info(
                    "[%s] Pose azimuths resolved from platform API: %s",
                    key,
                    dict(zip(cam.cam_poses, cam.cam_azimuths, strict=True)),
                )
                _clear_camera_state(key, last_skipped_poses, last_missing_azimuths, incomplete_streak, next_retry_at)
                continue

            missing_key = tuple(missing)
            if missing_key != last_missing_azimuths.get(key):
                logger.warning(
                    "[%s] Poses %s have no azimuth in the platform API (mapping: %s)",
                    key,
                    missing,
                    mapping,
                )
                last_missing_azimuths[key] = missing_key

            streak = incomplete_streak.get(key, 0)
            delay = min(RETRY_INTERVAL_S * (2**streak), MAX_INCOMPLETE_BACKOFF_S)
            incomplete_streak[key] = streak + 1
            next_retry_at[key] = time.monotonic() + delay

        remaining = [k for k in _cameras_needing_azimuths() if k not in no_token]
        if not remaining:
            logger.info("Azimuth sync complete")
            return

        wait_s = max(0.0, min(next_retry_at.get(k, 0.0) for k in remaining) - time.monotonic())
        stop_flag.wait(wait_s)
