# Copyright (C) 2022-2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import io
import logging
import math
import shutil
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
from PIL import Image
from pyro_predictor import Predictor
from pyro_predictor.utils import box_iou, nms
from pyroclient import client
from requests.exceptions import RequestException
from requests.models import Response

from pyroengine.occlusion import FIRST, MIN_FRAMES, TRACK, agreed_shift, groups, matching_point, origin, strays
from pyroengine.registration import ReferenceBank
from pyroengine.temporal_client import TemporalClient

__all__ = ["ContextCrop", "Engine"]

# Client errors worth retrying later; every other 4xx is a permanent rejection of the payload, except a 404
# that does not come from the API (see Engine._is_api_404).
RETRYABLE_STATUS = frozenset({408, 425, 429})
# pyroclient refuses a detection with more boxes, so the whole frame would be dropped.
MAX_UPLOAD_BBOXES = 5
# Boxes sent to the temporal model, as pyro-api's temporal service detects them (confidence 0.1).
# Its NMS at IoU 0.2 is not repeated: the classifier already drops every overlapping box.
TEMPORAL_BOX_CONF = 0.1
# Frame size limit of the temporal service (MAX_FRAME_BYTES): a larger native frame is scored resized.
TEMPORAL_MAX_FRAME_BYTES = 4 * 1024 * 1024
# Crop refinement: small boxes are re-detected on a native crop of the original frame, at the model input
# size so the crop is not resized. Larger boxes are already well seen on the resized frame, and a box above
# a third of the crop could be dropped by the model's max_bbox_size filter on the crop.
REFINE_CROP = 1024
REFINE_MAX_BOX = REFINE_CROP / 3
REFINE_MAX_BOXES = 5  # ~0.5 s per crop on a Raspberry Pi 5

# Native crops sent to the API (NATIVE_CROPS): one region of the stored capture per box, in the format of
# the uploaded frame, so the same model can be trained on both. A box that does not fit gets a larger
# 16:9 region, resized down to this size.
NATIVE_CROP_SIZE = (1280, 720)
# pyroclient refuses a detection with a larger native crop, so the whole frame would be dropped.
MAX_NATIVE_CROP_BYTES = 1024 * 1024
# Captures whose id is remembered: far more than the camera API keeps (FRAME_BUFFER_SIZE, 16 per pose)
MAX_FRAME_REFS = 1024

logger = logging.getLogger(__name__)

# Context crop kept in RAM instead of the full-resolution frame. The region keeps a wide field of
# view (CONTEXT_PADDING -> 3x the preds-union side, floor CONTEXT_MIN_SIDE) so crops stay stable
# even when smoke drifts a lot with the wind. RAM is bounded by downscaling the stored pixels above
# CONTEXT_MAX_SIDE instead of narrowing the field of view: small regions keep full resolution (no
# detail loss), large ones are downscaled, which is fine since the final crop is 224x224 anyway.
CONTEXT_PADDING = 2.0
CONTEXT_MIN_SIDE = 1024
# Pixel cap on the stored region. The final 224x224 crop is cut from the frozen box (~0.4x the
# field of view), so this only needs to stay above ~560 px to avoid upscaling that crop; 1024 keeps
# a ~410 px source for the largest detection while bounding RAM.
CONTEXT_MAX_SIDE = 1024
CONTEXT_JPEG_QUALITY = 95
# Padding applied around a bbox cluster for the final 224x224 detection crops.
CROP_PADDING = 0.20
# After a failed frame save (key unplugged, I/O error), wait this long before touching the backup folder again:
# with the systemd automount each probe of a missing key can block for the device timeout (10 s).
BACKUP_RETRY_PERIOD = 300
# JPEG quality of the uploaded 224x224 detection crop: a bit lower when it was downscaled from a
# larger region, a bit higher for small crops kept near native size (still without chroma subsampling).
CROP_JPEG_QUALITY_LARGE = 90
CROP_JPEG_QUALITY_SMALL = 95
# Fraction of a bbox that must fall inside a frozen event crop box to reuse it; below this
# (e.g. a plume that outgrew its box) a new frozen box is added so the crop re-anchors once.
MIN_BBOX_COVERAGE = 0.8


@dataclass(frozen=True)
class ContextCrop:
    """JPEG region of a full-resolution frame, kept in RAM instead of the whole frame.

    (left, top, right, bottom) is the region's box in full-frame pixel coords. The stored JPEG may
    be downscaled below that box size to cap RAM, so coordinates are mapped using the decoded JPEG
    size, not the box size.
    """

    jpeg: bytes
    left: int
    top: int
    right: int
    bottom: int
    full_w: int
    full_h: int


class Engine(Predictor):
    """Manages predictions and API interactions for wildfire alerts.

    Extends Predictor with pyroclient API integration: heartbeats, image uploads, alert staging and caching.

    Args:
        hub_repo: repository on HF Hub to load the ONNX model from
        conf_thresh: confidence threshold to send an alert
        api_url: url of the pyronear API
        cam_creds: api credentials for each camera, the dictionary should be as the one in the example
        alert_relaxation: number of consecutive positive detections required to send the first alert, and also
            the number of consecutive negative detections before stopping the alert
        frame_size: Resize frame to frame_size before sending it to the api in order to save bandwidth (H, W)
        cache_backup_period: number of minutes between each cache backup to disk
        frame_saving_period: Send one frame over N to the api for our dataset
        cache_size: maximum number of alerts to save in cache
        day_time_strategy: strategy to define if it's daytime
        save_captured_frames: save all captured frames for debugging
        save_detections_frames: Save all locally detection frames locally
        backup_folder: folder where saved frames go (default: <cache_folder>/backup). It is never created by
            the engine: when missing (e.g. unmounted USB key), frames are not saved
        camera_shift: measure how much each pose moved from its reference image and send it with the alerts,
            and mask the events that start at an occlusion point of the pose (moved by that shift)
        occlusion_tol: (x, y) distance, relative to the frame, from an occlusion point within which an event is masked
        kwargs: keyword args of Classifier

    Examples:
        >>> from pyroengine import Engine
        >>> cam_creds ={
        >>> "cam_id_1": {'login':'log1', 'password':'pwd1'},
        >>> "cam_id_2": {'login':'log2', 'password':'pwd2'},
        >>> }
        >>> pyroEngine = Engine(None, 0.25, 'https://api.pyronear.org', cam_creds, 48.88, 2.38)
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        conf_thresh: float = 0.35,
        model_conf_thresh: float = 0.05,
        api_url: Optional[str] = None,
        cam_creds: Optional[Dict[str, Dict[str, str]]] = None,
        nb_consecutive_frames: int = 5,
        frame_size: Optional[Tuple[int, int]] = None,
        cache_backup_period: int = 60,
        frame_saving_period: Optional[int] = None,
        cache_size: int = 100,
        cache_folder: str = "data/",
        backup_size: int = 80000,
        jpeg_quality: int = 80,
        day_time_strategy: Optional[str] = None,
        save_captured_frames: Optional[bool] = False,
        save_detections_frames: Optional[bool] = False,
        backup_folder: Optional[str] = None,
        send_last_image_period: int = 3600,  # 1H
        heartbeat_period: int = 60,  # 1 min
        last_bbox_mask_fetch_period: int = 3600,  # 1H
        temporal_api_url: Optional[str] = None,
        temporal_window: int = 10,
        temporal_min_frames: int = 4,
        temporal_job_timeout: float = 120.0,
        temporal_min_score: float = 0.2,
        crop_refine: bool = False,
        camera_shift: bool = False,
        occlusion_tol: Tuple[float, float] = (0.02, 0.005),
        temporal_native_frames: bool = False,
        **kwargs: Any,  # ruff: ignore[any-type]
    ) -> None:
        cam_ids = list(cam_creds.keys()) if isinstance(cam_creds, dict) else None
        # Temporal validation: when set, each alert event of a camera pose is scored the way pyro-api
        # scores a sequence: its first `temporal_window` frames with a detection, from the
        # `temporal_min_frames`-th on, then the verdict on the full window holds for the rest of the
        # event. Boxes covered by a tube scoring above `temporal_min_score` are uploaded with that
        # probability, the API applies its own threshold; the other boxes are dropped. A job still
        # pending after `temporal_job_timeout` seconds fails open: frames are sent without scores
        # until the service answers again. The API then scores a sequence the device never scored;
        # one already scored keeps its last device verdict.
        # Set before super().__init__, which already builds the per-camera states.
        self.temporal = TemporalClient(temporal_api_url) if temporal_api_url else None
        self.temporal_window = temporal_window
        self.temporal_min_frames = temporal_min_frames
        self.temporal_job_timeout = temporal_job_timeout
        self.temporal_min_score = temporal_min_score
        self.crop_refine = crop_refine
        self.camera_shift = camera_shift
        self.occlusion_tol = occlusion_tol
        # cam_key -> anchor and recent references of the pose, to measure the camera shift
        self.shift_banks: Dict[str, ReferenceBank] = {}
        # camera ip -> (lat, lon) from the API, to find the sun times of the bank's slots
        self.cam_coords: Dict[str, Tuple[float, float]] = {}
        # Score events on the camera frame at its native size instead of the resized one: the model cuts
        # its patches from normalized boxes, so small or distant smoke keeps the detail the resize loses.
        self.temporal_native_frames = temporal_native_frames

        # Set by the caller to send native crops: reads the JPEG of a region (left, top, right, bottom
        # in pixels, resized down to `width`) of a stored capture, None when it is no longer available.
        self.native_crop_reader: Optional[Callable[[str, str, Tuple[int, int, int, int], int], Optional[bytes]]] = None
        # (cam_key, capture timestamp) -> (frame id, native width, native height)
        self._frame_refs: Dict[Tuple[str, str], Tuple[str, int, int]] = {}
        super().__init__(
            model_path=model_path,
            conf_thresh=conf_thresh,
            model_conf_thresh=model_conf_thresh,
            nb_consecutive_frames=nb_consecutive_frames,
            frame_size=frame_size,
            cam_ids=cam_ids,
            **kwargs,
        )

        # API Setup
        self.api_client: dict[str, Any] = {}
        if isinstance(api_url, str) and isinstance(cam_creds, dict):
            # Instantiate clients for each camera
            for id_, (camera_token, _) in cam_creds.items():
                ip = id_.split("_")[0]
                if ip not in self.api_client:
                    self.api_client[ip] = client.Client(camera_token, api_url)

        # Cache & relaxation
        self.frame_saving_period = frame_saving_period
        self.jpeg_quality = jpeg_quality
        self.cache_backup_period = cache_backup_period
        self.day_time_strategy = day_time_strategy
        self.save_captured_frames = save_captured_frames
        self.save_detections_frames = save_detections_frames
        self.cam_creds = cam_creds
        self.send_last_image_period = send_last_image_period
        self.heartbeat_period = heartbeat_period
        self._last_heartbeat: Dict[str, float] = {}  # camera ip -> time.monotonic() of the last attempt
        self.last_bbox_mask_fetch_period = last_bbox_mask_fetch_period

        # Local backup
        self._backup_size = backup_size
        self._backup_folder = Path(backup_folder) if backup_folder else Path(cache_folder) / "backup"
        self._last_backup_clean = -3600.0
        self._backup_unavailable = False  # already warned, do not log on every frame
        self._backup_retry_at = 0.0  # time.monotonic() before which saving is skipped after a failure

        # Augment states with API-specific fields. Anchor the daily pose timestamp at
        # construction so a startup after noon does not trigger an immediate send;
        # the next noon crossing is the first one that fires.
        init_now = datetime.now()
        for state in self._states.values():
            state["last_image_sent"] = None
            state["last_bbox_mask_fetch"] = None
            state["last_pose_image_sent"] = init_now
            state["event_crop_boxes"] = []
            self._init_temporal_state(state)

        # Occlusion points: cam_key -> {point id: (x, y, key of the reference image it was placed on)}
        self.occlusion_points: Dict[str, Dict[str, Tuple[float, float, str]]] = {}

        # Restore pending alerts cache
        self._alerts: deque = deque(maxlen=cache_size)
        self._cache = Path(cache_folder)  # with Docker, the path has to be a bind volume
        if not self._cache.is_dir():
            raise ValueError(f"Cache folder does not exist: {self._cache}")

    def _new_state(self) -> Dict[str, Any]:
        state = super()._new_state()
        state["last_image_sent"] = None
        state["last_bbox_mask_fetch"] = None
        # Without temporal scoring: recent boxes of the ongoing event when it is masked, False when it is not,
        # None before it starts
        state["masked"] = None
        state["last_pose_image_sent"] = datetime.now()
        state["event_crop_boxes"] = []
        self._init_temporal_state(state)
        return state

    def _init_temporal_state(self, state: Dict[str, Any]) -> None:
        # Events being scored or uploaded, oldest first: the ongoing one last, after those that ended
        # while their verdict was pending. Each event keeps its own frames, outside the detection
        # window, so none is evicted before its verdict and no frame counts in another event.
        state["temporal_events"] = []
        # Capture timestamps an event already took: the lead-up of the next event skips them.
        state["temporal_seen"] = deque(maxlen=state["last_predictions"].maxlen)
        # Native JPEG of the frames in the detection window, by capture timestamp (temporal_native_frames).
        state["native_jpegs"] = {}

    @staticmethod
    def _frame_id(cam_key: str, ts: str) -> str:
        """Frame id sent to the temporal service: the capture timestamp (microsecond precision), so a
        resubmitted frame keeps its id and the service can reuse its cached embedding."""
        return f"{cam_key}_{ts.replace(':', '-')}"

    def _new_event(self, state: Dict[str, Any]) -> Dict[str, Any]:
        event = {
            "frames": [],  # prediction entries in capture order, lead-up frames first, oldest sent ones pruned
            "base": 0,  # frames pruned from the front: frame indexes below count them
            "window": [],  # (frame_id, jpeg, boxes) of the first temporal_window distinct detection frames
            "crop_boxes": [],  # frozen crop boxes of this event
            "submitted": 0,  # window length of the last submission
            "job": None,  # (job_id, submitted_at, window length, frame count) while a verdict is pending
            "scored": 0,  # frames up to this index are covered by the last verdict
            "scored_window": 0,  # window length of the last verdict, 0 before the first one
            "tubes": [],  # [(xyxy box, probability)] of the last verdict, above temporal_min_score
            "bypass": False,  # fail open: frames go out unscored until a verdict is back
            "masked": False,  # recent boxes when it starts at an occlusion point: dropped, never scored
            "ended": False,
        }
        state["event_crop_boxes"] = event["crop_boxes"]  # the ongoing event's, for the context crops
        return event

    def _track_event(self, cam_key: str) -> None:
        """Add the frame just predicted to the ongoing event, or mark that event ended.

        A new event also takes the lead-up frames still in the detection window. A frame with a
        detection (predictor output) joins the scoring window when it is captured, with its raw
        boxes from TEMPORAL_BOX_CONF: what pyro-api scores. Frames without a detection carried weak
        0.05 boxes that pushed the score up, and so did a longer window. A frame whose JPEG repeats
        one already in the window (the camera API served the last capture again) is not scored twice.
        """
        state = self._states[cam_key]
        events = state["temporal_events"]
        event = events[-1] if events and not events[-1]["ended"] else None
        if not state["ongoing"]:
            if event is not None:
                event["ended"] = True
            return
        if event is not None and event["masked"] and not self._keeps_mask(cam_key, event["masked"]):
            event["ended"] = True  # another smoke appeared: it starts an event of its own
            event = None
        entries = list(state["last_predictions"])
        if event is None:
            event = self._new_event(state)
            events.append(event)
            entries = [e for e in entries if e[3] not in state["temporal_seen"]]
            event["masked"] = self._masked(cam_key, entries) or False
        else:
            entries = entries[-1:]
        window = event["window"]
        for entry in entries:
            context_crop, preds, bboxes, ts, _, jpeg = entry
            state["temporal_seen"].append(ts)
            event["frames"].append(entry)
            if bboxes and context_crop is not None:
                # Freeze the fire locations on capture, not when the frames go out (an event held
                # behind an earlier one): the next context crops must cover them.
                self._update_event_crop_boxes(
                    cam_key, [b[:4] for b in bboxes], context_crop.full_w, context_crop.full_h
                )
            # Chosen once, before the duplicate check: a resubmitted frame keeps the same bytes under its id.
            jpeg = state["native_jpegs"].get(ts, jpeg)
            if bboxes and jpeg is not None and len(window) < self.temporal_window and all(jpeg != f[1] for f in window):
                boxes = np.round(preds[preds[:, 4] >= TEMPORAL_BOX_CONF, :5], 4).tolist()
                # The service rejects degenerate boxes (rounded/clipped to zero width or height at the image edge)
                window.append((self._frame_id(cam_key, ts), jpeg, [b for b in boxes if b[0] < b[2] and b[1] < b[3]]))

    def _advance_events(self, cam_key: str, cam_id: str) -> None:
        """Advance the camera's events, oldest first: a later one is scored meanwhile, but goes out after them."""
        state = self._states[cam_key]
        pending: list = []
        for event in state["temporal_events"]:
            if not self._advance_event(cam_key, cam_id, event, stage=not pending):
                pending.append(event)
        state["temporal_events"] = pending

    def close_events(self) -> None:
        """End the ongoing events and forget the detection window of every camera.

        Alerts already staged still go out, and a closed event still gets its temporal verdict
        (one too short to be scored is dropped, as any event that ends).
        """
        for state in self._states.values():
            for event in state["temporal_events"]:
                event["ended"] = True
            state["last_predictions"].clear()
            state["native_jpegs"].clear()
            state["ongoing"] = False
            state["event_crop_boxes"] = []

    def advance_temporal_events(self) -> None:
        """Read the pending temporal verdicts and stage their alerts without a new frame, while inference is paused."""
        for cam_id, state in self._states.items():
            if state["temporal_events"]:
                self._advance_events(cam_id, cam_id)

    def _advance_event(self, cam_key: str, cam_id: str, event: Dict[str, Any], stage: bool = True) -> bool:
        """Read the event's verdict, submit its grown window, stage or drop what the verdict covers
        (with `stage`: an earlier event still unresolved holds the uploads of the later ones).

        Nothing is submitted before the window holds ``temporal_min_frames`` frames; then a window
        that grew is submitted as soon as no verdict is pending, the event ended or not. A verdict
        covers the frames captured up to its submission. One with a tube above
        ``temporal_min_score`` stages them with the tube probabilities; one without holds them for
        the next verdict. The verdict on the full window (``temporal_window`` frames), or on the
        last window of an ended event, is final: it applies to every frame of the event, later ones
        included, and a negative one drops them. An event that ended before it could be scored is
        dropped. Failing open (transport error, failed job, job pending longer than
        ``temporal_job_timeout``) sends the frames unscored; an ongoing event still submits its
        window every round, so the first verdict once the service is back resumes scoring.

        Returns True once the event ended and every frame of it was staged or dropped.
        """
        if event["masked"]:
            self._stage_event_frames(cam_key, cam_id, event, len(event["frames"]), None, drop=True)
            self._prune_event(event)
            return event["ended"]
        self._poll_verdict(cam_id, event)
        self._submit_window(cam_id, event)
        frames = event["frames"]
        if stage:
            if event["bypass"]:
                self._stage_event_frames(cam_key, cam_id, event, len(frames), None)
            elif event["scored_window"]:
                final = event["scored_window"] >= self.temporal_window or (
                    event["ended"] and event["job"] is None and event["submitted"] == len(event["window"])
                )
                stop = len(frames) if final else max(0, event["scored"] - event["base"])
                if event["tubes"]:
                    self._stage_event_frames(cam_key, cam_id, event, stop, event["tubes"])
                elif final:
                    self._stage_event_frames(cam_key, cam_id, event, stop, None, drop=True)
            elif event["ended"] and event["job"] is None:
                self._stage_event_frames(cam_key, cam_id, event, len(frames), None, drop=True)
        self._prune_event(event)
        return event["ended"] and event["job"] is None and all(e[4] for e in frames)

    def _prune_event(self, event: Dict[str, Any]) -> None:
        """Bound the event's memory: forget the sent frames beyond the tracked-boxes lookback, and drop
        the oldest held frames past 3 windows (a verdict that never comes, or a camera API serving the
        same capture over and over, which never grows the window)."""
        frames = event["frames"]
        held = [i for i, e in enumerate(frames) if not e[4]]
        # ponytail: oldest held frames are lost past the cap; spool them to disk if real events hit it
        for i in held[: max(0, len(held) - 3 * self.temporal_window)]:
            frames[i] = (None, frames[i][1], [], frames[i][3], True, None)
        first_held = next((i for i, e in enumerate(frames) if not e[4]), len(frames))
        cut = max(0, first_held - self.temporal_window - 1)
        del frames[:cut]
        event["base"] += cut

    def _poll_verdict(self, cam_id: str, event: Dict[str, Any]) -> None:
        if event["job"] is None or self.temporal is None:
            return
        job_id, submitted_at, window_len, frame_count = event["job"]
        verdict: Dict[str, Any] = {}
        tubes: list = []
        try:
            result = self.temporal.result(job_id)
            status = result["status"]
            if status == "pending" and time.monotonic() - submitted_at < self.temporal_job_timeout:
                logger.debug("[%s] Temporal verdict pending, alert held", cam_id)
                return
            if status == "done":
                verdict = result["verdict"]
                tubes = [
                    tube
                    for tube in map(self._parse_tube, verdict.get("tubes", []))
                    if tube[1] > self.temporal_min_score
                ]
        except (RequestException, AttributeError, KeyError, TypeError, ValueError) as e:
            # A malformed reply fails open too: raising here would block the pose on every round.
            self._fail_open(cam_id, event, f"service unavailable or malformed reply ({e!r})")
            return
        event["job"] = None
        if status != "done":
            reason = f"job still pending after {self.temporal_job_timeout:.0f}s" if status == "pending" else None
            self._fail_open(cam_id, event, reason or f"job failed ({result.get('error')})")
            return
        if event["bypass"]:
            logger.info("[%s] Temporal service back, scoring resumed", cam_id)
            event["bypass"] = False
        event["tubes"] = tubes
        event["scored"] = frame_count
        event["scored_window"] = window_len
        if tubes:
            logger.info(
                "[%s] Temporal model scored %d tube(s) on %d frames (max probability: %.2f%%)",
                cam_id,
                len(tubes),
                window_len,
                100 * max(p for _, p in tubes),
            )
        else:
            logger.info(
                "[%s] Temporal model rejected the alert on %d frames (tubes: %s)",
                cam_id,
                window_len,
                verdict.get("n_tubes"),
            )

    @staticmethod
    def _parse_tube(tube: Dict[str, Any]) -> Tuple[Tuple[float, ...], float]:
        """(xyxy box, probability) of a verdict tube; ValueError when it is not 4 finite coordinates."""
        box = tuple(float(v) for v in tube["box"])
        probability = float(tube["probability"])
        if len(box) != 4 or not all(math.isfinite(v) for v in (*box, probability)):
            raise ValueError(f"invalid tube {tube!r}")
        return box, probability

    def _submit_window(self, cam_id: str, event: Dict[str, Any]) -> None:
        window = event["window"]
        if event["job"] is not None or self.temporal is None or len(window) < self.temporal_min_frames:
            return
        if event["bypass"] and event["ended"]:
            return  # its frames already went out unscored
        if not event["bypass"] and len(window) <= event["submitted"]:
            return  # nothing new to score (failing open, an ongoing event retries every round)
        try:
            job_id = self.temporal.submit(cam_id, window)
        except (RequestException, KeyError, TypeError, ValueError) as e:
            self._fail_open(cam_id, event, f"service unavailable or malformed reply ({e!r})")
            return
        event["job"] = (job_id, time.monotonic(), len(window), event["base"] + len(event["frames"]))
        event["submitted"] = len(window)
        logger.debug("[%s] Temporal scoring submitted (%d frames)", cam_id, len(window))

    @staticmethod
    def _fail_open(cam_id: str, event: Dict[str, Any], reason: str) -> None:
        # One error line when it starts, not one per round while the service is down.
        (logger.debug if event["bypass"] else logger.error)("[%s] Temporal %s, alert sent unscored", cam_id, reason)
        event["job"] = None  # a lost job must not keep the event alive forever
        event["bypass"] = True

    def _stage_event_frames(
        self,
        cam_key: str,
        cam_id: str,
        event: Dict[str, Any],
        stop: int,
        tubes: Optional[list],
        drop: bool = False,
    ) -> None:
        """`_stage_frames` on the event's frames, with its own crop boxes (an ended event can be
        staged while the next one is ongoing)."""
        state = self._states[cam_key]
        ongoing_boxes = state["event_crop_boxes"]
        state["event_crop_boxes"] = event["crop_boxes"]
        try:
            self._stage_frames(cam_key, cam_id, event["frames"], stop, tubes, drop)
        finally:
            state["event_crop_boxes"] = ongoing_boxes

    @staticmethod
    def _temporal_scores(bboxes: list, tubes: Optional[list]) -> Tuple[list, Optional[List[float]]]:
        """Keep the boxes covered by a scored tube and return them with one probability each.

        Without temporal scoring (disabled or failed open) every box is kept and no score is sent:
        the API scores a sequence it never got a device score for, and keeps the last device
        verdict of one it did.
        """
        if tubes is None:
            return bboxes, None
        kept, scores = [], []
        for box in bboxes:
            probs = [p for tube, p in tubes if Engine._coverage(box, tube) >= 0.5]
            if probs:
                kept.append(box)
                scores.append(round(max(probs), 3))
        return kept, scores

    def _end_event(self, cam_key: str) -> None:
        """Reset per-event staging state when an alert ends (without temporal scoring: events carry
        their own state otherwise).

        Drops the frozen crop boxes so the next event re-centers, and clears the bboxes of
        already-staged frames still lingering in the window so a previous event's fire location
        cannot seed the next event's carry-forward / tracked set. Unstaged frames (the lead-up to
        the next event) keep their bboxes.
        """
        state = self._states[cam_key]
        state["event_crop_boxes"] = []
        state["masked"] = None
        window = state["last_predictions"]
        for i, entry in enumerate(window):
            if entry[4]:  # is_staged: belongs to the event that just ended
                window[i] = (entry[0], entry[1], [], entry[3], True, entry[5])

    @staticmethod
    def _coverage(box: Sequence[float], tube: Sequence[float]) -> float:
        """Fraction of `box` inside `tube` (the union box of a tube over its frames).

        Not IoU: a small legitimate box inside a long tube has a tiny IoU but is fully covered,
        while a false positive merely touching the tube is barely covered.
        """
        w = min(box[2], tube[2]) - max(box[0], tube[0])
        h = min(box[3], tube[3]) - max(box[1], tube[1])
        area = (box[2] - box[0]) * (box[3] - box[1])
        return max(w, 0.0) * max(h, 0.0) / area if area > 0 else 0.0

    def heartbeat(self, cam_id: str, timeout: Optional[float] = None) -> Response:
        """Updates last ping of device"""
        ip = cam_id.split("_")[0]
        return self.api_client[ip].heartbeat(timeout=timeout)

    def maybe_heartbeat(self, cam_id: str) -> None:
        """Send a heartbeat for the camera of cam_id unless one was sent less than heartbeat_period ago.

        One heartbeat per camera, not per pose: liveness only needs minute-level resolution and
        heartbeats were 89% of the API traffic.
        """
        ip = cam_id.split("_")[0]
        if (
            ip not in self.api_client
            or time.monotonic() - self._last_heartbeat.get(ip, float("-inf")) < self.heartbeat_period
        ):
            return
        # Short per-request timeout so a slow API never holds the frame loop
        try:
            response = self.heartbeat(cam_id, timeout=1)
        except RequestException as e:
            logger.warning("[%s] Heartbeat failed: %s", cam_id, e)
        else:
            if self.camera_shift and response.status_code == 200:
                try:
                    camera = response.json()
                    self.cam_coords[ip] = (float(camera["lat"]), float(camera["lon"]))
                except (ValueError, KeyError, TypeError):
                    logger.warning("[%s] No camera location in the heartbeat response", cam_id)
        self._last_heartbeat[ip] = time.monotonic()

    def predict(
        self,
        frame: Image.Image,
        cam_id: Optional[str] = None,
        occlusion_bboxes: Optional[Dict[Any, Any]] = None,  # ruff: ignore[unused-method-argument]
        fake_pred: Optional[np.ndarray] = None,
        frame_id: Optional[str] = None,
    ) -> float:
        """Computes the confidence that the image contains wildfire cues

        Args:
            frame: a PIL image
            cam_id: the name of the camera that sent this image
            occlusion_bboxes: ignored — Engine fetches the occlusion points of each pose from the API
            frame_id: id of this capture for `native_crop_reader`, to send native crops with its alerts
            fake_pred: replace model prediction by another one for evaluation purposes, need to be given in onnx format:
                fake_pred = [[x1, x2]
                            [y1, y2]
                            [w1, w2]
                            [h1, h2]
                            [conf1, conf2]]
        Returns:
            the predicted confidence
        """
        cam_key = cam_id or "-1"
        if cam_key not in self._states:
            self._states[cam_key] = self._new_state()

        # Keep the pre-resize frame so detection crops can be taken at original resolution.
        original_frame = frame

        # Reduce image size to save bandwidth
        if isinstance(self.frame_size, tuple):
            target = (self.frame_size[1], self.frame_size[0])  # PIL expects (W, H)
            if frame.size != target:
                frame = frame.resize(target, Image.Resampling.BILINEAR)

        # Encode once for API uploads and on-disk backup; feed the uncompressed frame to the model.
        buf = io.BytesIO()
        frame.save(buf, format="JPEG", quality=self.jpeg_quality)
        encoded_bytes = buf.getvalue()

        if len(self.api_client) > 0 and isinstance(cam_id, str):
            self.maybe_heartbeat(cam_id)
            if (
                self._states[cam_key]["last_image_sent"] is None
                or time.time() - self._states[cam_key]["last_image_sent"] > self.send_last_image_period
            ):
                # send image periodically
                logger.info("[%s] Uploading periodical image", cam_id)
                self._states[cam_key]["last_image_sent"] = time.time()
                ip = cam_id.split("_")[0]
                if ip in self.api_client:
                    response = self.api_client[ip].update_last_image(encoded_bytes)
                    logger.debug("[%s] Periodical image response: %s", cam_id, response.text)

            # Send one pose image per day at 12:00
            if isinstance(self.cam_creds, dict) and cam_id in self.cam_creds:
                now = datetime.now()
                today_noon = now.replace(hour=12, minute=0, second=0, microsecond=0)
                last_pose_sent = self._states[cam_key]["last_pose_image_sent"]
                if now >= today_noon and last_pose_sent < today_noon:
                    _, pose_id = self.cam_creds[cam_id]
                    ip = cam_id.split("_")[0]
                    if ip in self.api_client:
                        logger.info("[%s] Uploading daily pose image (pose %s)", cam_id, pose_id)
                        self._states[cam_key]["last_pose_image_sent"] = now
                        response = self.api_client[ip].update_pose_image(pose_id, encoded_bytes)
                        logger.debug("[%s] Daily pose image response: %s", cam_id, response.text)

        # Update occlusion masks from API
        if (
            self._states[cam_key]["last_bbox_mask_fetch"] is None
            or time.time() - self._states[cam_key]["last_bbox_mask_fetch"] > self.last_bbox_mask_fetch_period
        ):
            logger.debug("[%s] Updating occlusion masks", cam_key)
            self._states[cam_key]["last_bbox_mask_fetch"] = time.time()
            if isinstance(cam_id, str) and isinstance(self.cam_creds, dict) and cam_id in self.cam_creds:
                _, pose_id = self.cam_creds[cam_id]
                ip = cam_id.split("_")[0]
                if ip in self.api_client:
                    try:
                        response = self.api_client[ip].list_pose_masks(pose_id)
                        response.raise_for_status()
                        points = {
                            str(p["id"]): (float(p["x"]), float(p["y"]), str(p["reference_image"]))
                            for p in response.json()
                        }
                        self.occlusion_points[cam_key] = points
                        logger.info("[%s] Downloaded %d occlusion points", cam_key, len(points))
                        logger.debug("[%s] Occlusion points: %s", cam_key, points)
                    except (RequestException, ValueError, KeyError, TypeError) as e:  # an API still on box masks
                        logger.warning("[%s] Failed to fetch occlusion points (pose %s): %s", cam_key, pose_id, e)
                    if self.camera_shift:
                        try:
                            response = self.api_client[ip].get_current_poses()
                            response.raise_for_status()
                            pose = next((p for p in response.json() if p["id"] == pose_id), None)
                            self._update_shift_bank(cam_key, pose)
                        except RequestException as e:
                            logger.warning(
                                "[%s] Failed to fetch the reference image (pose %s): %s", cam_key, pose_id, e
                            )
                        except Exception:  # the measure is optional: it must never stop detection
                            logger.exception("[%s] Camera shift: could not update the reference", cam_key)

        bank = self.shift_banks.get(cam_key)
        coords = self.cam_coords.get(cam_key.split("_")[0])
        if bank is not None and coords is not None:
            try:
                bank.refresh(frame, datetime.now(timezone.utc), *coords)
            except Exception:  # the measure is optional: it must never stop detection
                logger.exception("[%s] Camera shift: could not refresh the references", cam_key)

        # Inference with ONNX
        if fake_pred is None:
            rgb_frame = frame if frame.mode == "RGB" else frame.convert("RGB")
            preds = self.model(rgb_frame)
            if self.crop_refine and original_frame.width > frame.width:
                preds = self._refine_on_crops(original_frame, preds)
        else:
            if fake_pred.size == 0:
                preds = np.empty((0, 5))
            else:
                # Apply classifier post_process method for confidence filter and nms
                preds = self.model.post_process(fake_pred, pad=(0, 0))
                preds = np.reshape(preds, (-1, 5))

        logger.debug("[%s] Raw predictions: %s", cam_key, preds)
        # Store only a compact JPEG region around the detections so _process_alerts can crop at
        # full resolution without keeping the whole original frame in RAM. During an ongoing alert,
        # also cover the frozen fire locations so carried-forward / backfilled crops are cut from the
        # right place even when this frame's preds are elsewhere or absent.
        state = self._states[cam_key]
        extra_boxes = state["event_crop_boxes"] if state["ongoing"] else None
        context_crop = self._build_context_crop(original_frame, preds, extra_boxes)
        conf = self._update_states(context_crop, preds, cam_key, encoded_bytes=encoded_bytes)
        self._keep_native_jpeg(state, original_frame, frame)

        # A frame the upload already shows at its native size has nothing more to send
        if frame_id is not None and self.native_crop_reader is not None and original_frame.width > frame.width:
            self._frame_refs[cam_key, state["last_predictions"][-1][3]] = (frame_id, *original_frame.size)
            while len(self._frame_refs) > MAX_FRAME_REFS:
                del self._frame_refs[next(iter(self._frame_refs))]

        if self.save_captured_frames:
            self._local_backup(frame, cam_id, is_alert=False, encoded_bytes=encoded_bytes)

        # Log analysis result: a detection is always worth an INFO line, a quiet frame is not.
        if conf > self.conf_thresh:
            logger.info(
                "[%s] Wildfire detected (confidence: %.2f%%) bbox: %s", cam_key, conf * 100, np.round(preds, 3).tolist()
            )
        else:
            logger.debug("[%s] No wildfire (confidence: %.2f%%)", cam_key, conf * 100)

        # Alert (use ongoing so hysteresis-relaxed threshold keeps staging frames during a dip).
        if len(self.api_client) > 0 and isinstance(cam_id, str):
            if self.temporal is None:
                if state["ongoing"]:
                    self._stage_event(cam_key, cam_id)
            else:
                self._track_event(cam_key)
                self._advance_events(cam_key, cam_id)
        if self.temporal is None and not state["ongoing"]:
            self._end_event(cam_key)

        return float(conf)

    def _stage_event(self, cam_key: str, cam_id: str) -> None:
        """Stage every not-yet-staged frame of the window as an alert, cropped at the event's fire locations, or
        drop them when the event starts at an occlusion point (decided once, when the event starts)."""
        state = self._states[cam_key]
        if state["masked"] is None:
            state["masked"] = self._masked(cam_key, [e for e in state["last_predictions"] if not e[4]]) or False
        elif state["masked"] and not self._keeps_mask(cam_key, state["masked"]):
            state["masked"] = False
        self._stage_frames(cam_key, cam_id, state["last_predictions"], drop=bool(state["masked"]))

    def _keeps_mask(self, cam_key: str, track: list) -> bool:
        """Whether the last frame of a masked event shows only its smoke, which then follows these boxes."""
        boxes = [b[:4].tolist() for b in self._states[cam_key]["last_predictions"][-1][1]]
        if strays(boxes, track):
            logger.info("[%s] Occlusion: another smoke, the event is no longer masked", cam_key)
            return False
        track[:] = (track + boxes)[-TRACK:]
        return True

    def _masked(self, cam_key: str, frames: list) -> Optional[list]:
        """The boxes of the event whose first frames these are when it starts at an occlusion point of the pose.

        Its start is read on the raw boxes of its first frames with one, which must all show a single smoke, one
        box per frame: an event with two may hold a fire next to the known smoke. Points are moved by the shift of
        these frames from the reference image they were placed on. Without a trusted shift, nothing is masked.
        """
        bank = self.shift_banks.get(cam_key)
        if bank is None:
            return None
        points = {k: (x, y) for k, (x, y, ref) in self.occlusion_points.get(cam_key, {}).items() if ref == bank.key}
        seen = [e for e in frames if len(e[1])]
        first = seen[:FIRST]
        if not points or len(first) < MIN_FRAMES:
            return None
        boxes = [b[:4].tolist() for e in first for b in e[1]]
        track = boxes
        for e in seen[FIRST:]:  # a longer lead-up: its later frames must follow the same smoke
            later = [b[:4].tolist() for b in e[1]]
            track = None if track is None or strays(later, track[-TRACK:]) else track + later
        if len(boxes) > len(first) or len(groups(boxes)) > 1 or track is None:
            logger.info("[%s] Occlusion: several smokes, the event is not masked", cam_key)
            return None
        shifts = []
        try:
            for e in first:
                shift = bank.measure(Image.open(io.BytesIO(e[5]))) if e[5] is not None else None
                if shift is not None:
                    shifts.append(shift[:2])
        except Exception:  # masking is optional: it must never stop the alerts
            logger.exception("[%s] Occlusion: shift measure failed", cam_key)
            return None
        shift = agreed_shift(shifts, len(first))
        if shift is None:
            logger.info("[%s] Occlusion: no trusted shift, the event is not masked", cam_key)
            return None
        start = origin(boxes)
        point = matching_point(start, points, shift, self.occlusion_tol)
        if point is not None:
            logger.info(
                "[%s] Event masked by occlusion point %s: starts at (%.3f, %.3f), shift (%.4f, %.4f)",
                cam_key,
                point,
                *start,
                *shift,
            )
        return track[-TRACK:] if point is not None else None

    def _stage_frames(
        self,
        cam_key: str,
        cam_id: str,
        frames: Any,  # ruff: ignore[any-type]
        stop: Optional[int] = None,
        tubes: Optional[list] = None,
        drop: bool = False,
    ) -> None:
        """Stage the not-yet-staged frames of `frames[:stop]` as alerts.

        `frames` is the detection window, or with temporal scoring the frames of one event. `tubes`
        (a temporal verdict) keeps the boxes a tube covers, with its probability; without, every box
        goes out unscored. `drop` marks the frames staged without uploading them. With temporal
        scoring a staged frame keeps only its boxes (for the carry-forward and tracked locations):
        its JPEG and context crop are released.
        """
        stop = len(frames) if stop is None else stop
        temporal = self.temporal is not None
        if drop:
            for idx in range(stop):
                if not frames[idx][4]:
                    frames[idx] = (None, frames[idx][1], [], frames[idx][3], True, None)
            return
        # Collect every bbox the predictor emitted across the window (with temporal scoring, the
        # last temporal_window + 1 frames up to `stop`: a later capture must not change what goes out
        # under an earlier verdict); treat these as tracked locations and backfill missing per-frame
        # bboxes from raw preds with conf=0.
        lookback = [frames[i] for i in range(max(0, stop - self.temporal_window - 1), stop)] if temporal else frames
        tracked = [b[:4] for _, _, bbs, _, _, _ in lookback for b in bbs]
        tracked_arr = np.array(tracked, dtype=np.float64) if tracked else np.empty((0, 4))

        # Freeze one square crop box per cluster of tracked bboxes so every frame of the
        # event is cropped at the same location, even when individual bboxes move.
        full_size = next(((cc.full_w, cc.full_h) for cc, *_ in frames if cc is not None), None)
        if tracked and full_size is not None:
            self._update_event_crop_boxes(cam_key, tracked, *full_size)

        # Carry the last seen bbox forward onto frames with no detection so the alert keeps a
        # crop at the same location instead of a blank/placeholder frame (conf 0 flags the carry).
        last_seen: list = []
        for idx in range(stop):
            crop_, preds_, bboxes, ts, is_staged, jpeg_bytes = frames[idx]
            if is_staged:
                if bboxes:
                    last_seen = bboxes
                continue
            bboxes = self._backfill_bboxes(bboxes, preds_, tracked_arr)
            if not bboxes and last_seen:
                bboxes = [[b[0], b[1], b[2], b[3], 0.0] for b in last_seen]
            if bboxes:
                last_seen = bboxes
            sent_bboxes, scores = self._temporal_scores(bboxes, tubes)
            if len(sent_bboxes) > MAX_UPLOAD_BBOXES:
                # Backfill over the widened window can add boxes: keep the most confident ones,
                # in their original order so scores and crops stay aligned.
                order = sorted(range(len(sent_bboxes)), key=lambda i: sent_bboxes[i][4], reverse=True)
                keep = sorted(order[:MAX_UPLOAD_BBOXES])
                sent_bboxes = [sent_bboxes[i] for i in keep]
                scores = [scores[i] for i in keep] if scores is not None else None
            crop_boxes = (
                self._assign_crop_boxes(sent_bboxes, cam_key, *full_size)
                if sent_bboxes and full_size is not None
                else None
            )
            native = self._read_native_crops(cam_key, cam_id, ts, sent_bboxes)
            self._stage_alert(crop_, cam_id, ts, sent_bboxes, jpeg_bytes, crop_boxes, scores, native)
            frames[idx] = (
                (None, preds_, bboxes, ts, True, None) if temporal else (crop_, preds_, bboxes, ts, True, jpeg_bytes)
            )

    @staticmethod
    def _fit_box(
        box: Tuple[float, float, float, float], img_w: float, img_h: float
    ) -> Tuple[float, float, float, float]:
        """Shift a box back inside the image to preserve its size; clip only if larger than the image."""
        left, top, right, bottom = box
        if left < 0:
            right -= left
            left = 0
        if top < 0:
            bottom -= top
            top = 0
        if right > img_w:
            left -= right - img_w
            right = img_w
        if bottom > img_h:
            top -= bottom - img_h
            bottom = img_h
        return max(left, 0.0), max(top, 0.0), right, bottom

    @staticmethod
    def _compute_crop_box(
        bboxes: list,
        img_w: int,
        img_h: int,
        padding: float = CROP_PADDING,
    ) -> Tuple[int, int, int, int]:
        """Square crop covering all bboxes (normalized coords) with `padding` on the largest dim."""
        arr = np.asarray(bboxes, dtype=float)
        x1 = float(arr[:, 0].min()) * img_w
        y1 = float(arr[:, 1].min()) * img_h
        x2 = float(arr[:, 2].max()) * img_w
        y2 = float(arr[:, 3].max()) * img_h

        side = max(x2 - x1, y2 - y1) * (1.0 + padding)
        side = min(side, float(min(img_w, img_h)))

        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        half = side / 2.0
        left, top, right, bottom = Engine._fit_box((cx - half, cy - half, cx + half, cy + half), img_w, img_h)
        return round(left), round(top), round(right), round(bottom)

    def _keep_native_jpeg(self, state: Dict[str, Any], original_frame: Image.Image, frame: Image.Image) -> None:
        """Keep the native-size JPEG of the frame just added to the detection window, for temporal scoring.

        Only a frame the scoring window can take (one with tracked boxes, as in `_track_event`) on a camera
        whose frame is larger than the resized one. Entries leave with their frame; an event window keeps its own bytes.
        """
        if self.temporal is None or not self.temporal_native_frames:
            return
        window = state["last_predictions"]
        native = {e[3]: state["native_jpegs"][e[3]] for e in window if e[3] in state["native_jpegs"]}
        state["native_jpegs"] = native
        if original_frame.width <= frame.width or not window[-1][2]:
            return
        # ponytail: re-encodes the frame; pass the camera's own JPEG through from the camera API to avoid it
        buf = io.BytesIO()
        original_frame.convert("RGB").save(buf, format="JPEG", quality=self.jpeg_quality)
        if buf.tell() <= TEMPORAL_MAX_FRAME_BYTES:
            native[window[-1][3]] = buf.getvalue()

    @staticmethod
    def _native_window(bbox: list, img_w: int, img_h: int) -> Tuple[int, int, int, int]:
        """Region of the frame (pixels) sent as the native crop of `bbox` (normalized coords).

        NATIVE_CROP_SIZE centered on the box and shifted back inside the frame near an edge. It grows,
        keeping its shape, until the box fits, and is clipped to the frame (so a frame of another
        shape than 16:9 gives another shape for its largest boxes).
        """
        crop_w, crop_h = NATIVE_CROP_SIZE
        x1, y1, x2, y2 = bbox[0] * img_w, bbox[1] * img_h, bbox[2] * img_w, bbox[3] * img_h
        scale = max(1.0, (x2 - x1) / crop_w, (y2 - y1) / crop_h)
        w, h = min(round(crop_w * scale), img_w), min(round(crop_h * scale), img_h)
        left = max(0, min(round((x1 + x2 - w) / 2), img_w - w))
        top = max(0, min(round((y1 + y2 - h) / 2), img_h - h))
        return left, top, left + w, top + h

    def _read_native_crops(
        self, cam_key: str, cam_id: str, ts: str, bboxes: list
    ) -> Optional[Tuple[List[bytes], List[Tuple[float, float, float, float]]]]:
        """Native crop of each box of a frame with its position in the frame, read from the stored capture.

        None when one of them cannot be read (the capture left the camera API buffer, a frame staged
        long after its capture) or is too large: the API takes one per box or none.
        """
        ref = self._frame_refs.get((cam_key, ts))
        if self.native_crop_reader is None or ref is None or not bboxes:
            return None
        frame_id, img_w, img_h = ref
        read: Dict[Tuple[int, int, int, int], Optional[bytes]] = {}  # boxes close to each other share a region
        crops, windows = [], []
        for bbox in bboxes:
            box = self._native_window(bbox, img_w, img_h)
            if box not in read:
                read[box] = self.native_crop_reader(cam_id, frame_id, box, NATIVE_CROP_SIZE[0])
            crop = read[box]
            if crop is None or len(crop) > MAX_NATIVE_CROP_BYTES:
                logger.debug("[%s] No native crop for the frame from %s", cam_id, ts)
                return None
            crops.append(crop)
            windows.append((box[0] / img_w, box[1] / img_h, box[2] / img_w, box[3] / img_h))
        return crops, windows

    def _refine_on_crops(self, frame: Image.Image, preds: np.ndarray) -> np.ndarray:
        """Re-detect the top small boxes on a native REFINE_CROP crop of `frame`.

        Each refined box is replaced by the crop detection with the best IoU against it (position and score),
        or dropped when none overlaps it. Large boxes and boxes beyond REFINE_MAX_BOXES are kept unchanged. The
        result keeps the classifier's guarantees: no overlapping boxes, most confident first.
        """
        w, h = frame.size
        out = []
        for i, box in enumerate(np.reshape(preds, (-1, 5))):
            x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
            if i >= REFINE_MAX_BOXES or max(x2 - x1, y2 - y1) > REFINE_MAX_BOX:
                out.append(box)
                continue
            # Window centred on the box, shifted inside the frame
            left = max(0, min(round((x1 + x2 - REFINE_CROP) / 2), w - REFINE_CROP))
            top = max(0, min(round((y1 + y2 - REFINE_CROP) / 2), h - REFINE_CROP))
            right, bottom = min(w, left + REFINE_CROP), min(h, top + REFINE_CROP)
            crop = frame.crop((left, top, right, bottom))
            crop_preds = np.reshape(self.model(crop if crop.mode == "RGB" else crop.convert("RGB")), (-1, 5))
            # Back to normalized full-frame coordinates
            mapped = crop_preds.copy()
            mapped[:, [0, 2]] = (left + crop_preds[:, [0, 2]] * (right - left)) / w
            mapped[:, [1, 3]] = (top + crop_preds[:, [1, 3]] * (bottom - top)) / h
            # Closest crop detection, not the most confident: a neighbour that only touches the box must not win
            ious = np.reshape(box_iou(mapped[:, :4], box[None, :4]), -1)
            best = mapped[np.argmax(ious)] if ious.size and np.max(ious) > 0 else None
            logger.debug("Crop refine: %s -> %s", np.round(box, 3), None if best is None else np.round(best, 3))
            if best is not None:
                out.append(best)
        refined = np.reshape(np.array(out, dtype=np.float32), (-1, 5))
        if not len(refined):
            return refined
        # Two nearby boxes can resolve to the same crop detection
        return np.reshape(nms(refined), (-1, 5))[::-1]

    def _build_context_crop(
        self, frame: Image.Image, preds: np.ndarray, extra_boxes: Optional[list] = None
    ) -> Optional[ContextCrop]:
        """Encode a region around the predictions (and any extra px boxes) instead of the full frame.

        The field of view is wide (3x the largest covered side, floor CONTEXT_MIN_SIDE) so the frozen
        crop box stays inside it even when smoke drifts with the wind. RAM is bounded by downscaling
        the pixels above CONTEXT_MAX_SIDE, not by narrowing the view: small regions keep full
        resolution, large ones are downscaled (harmless since the final crop is 224x224).

        `extra_boxes` (full-frame px) are folded into the covered region so that, during an ongoing
        alert, the frozen fire locations are always inside the stored crop even when this frame's
        preds are elsewhere or absent.
        """
        img_w, img_h = frame.size
        regions: list = []
        if preds.shape[0]:
            arr = np.asarray(preds, dtype=float)
            regions.append((
                float(arr[:, 0].min()) * img_w,
                float(arr[:, 1].min()) * img_h,
                float(arr[:, 2].max()) * img_w,
                float(arr[:, 3].max()) * img_h,
            ))
        regions.extend((float(box[0]), float(box[1]), float(box[2]), float(box[3])) for box in extra_boxes or [])
        if not regions:
            return None
        union = (
            min(r[0] for r in regions),
            min(r[1] for r in regions),
            max(r[2] for r in regions),
            max(r[3] for r in regions),
        )
        return self._encode_context_region(frame, union)

    def _encode_context_region(self, frame: Image.Image, union_px: Tuple[float, float, float, float]) -> ContextCrop:
        img_w, img_h = frame.size
        x1, y1, x2, y2 = union_px
        side = max(x2 - x1, y2 - y1) * (1.0 + CONTEXT_PADDING)
        target_w = min(max(side, CONTEXT_MIN_SIDE), img_w)
        target_h = min(max(side, CONTEXT_MIN_SIDE), img_h)
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        box = self._fit_box(
            (cx - target_w / 2.0, cy - target_h / 2.0, cx + target_w / 2.0, cy + target_h / 2.0), img_w, img_h
        )
        left, top, right, bottom = (round(v) for v in box)
        region = frame.crop((left, top, right, bottom))
        longest = max(region.size)
        if longest > CONTEXT_MAX_SIDE:
            scale = CONTEXT_MAX_SIDE / longest
            region = region.resize(
                (max(1, round(region.size[0] * scale)), max(1, round(region.size[1] * scale))),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        region.save(buf, format="JPEG", quality=CONTEXT_JPEG_QUALITY)
        return ContextCrop(
            jpeg=buf.getvalue(), left=left, top=top, right=right, bottom=bottom, full_w=img_w, full_h=img_h
        )

    @staticmethod
    def _cluster_bboxes(bboxes: list) -> List[list]:
        """Group bboxes (normalized coords) into clusters of transitively overlapping boxes."""
        clusters = [[list(b[:4]), [b]] for b in bboxes]
        merged = True
        while merged:
            merged = False
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    a, b = clusters[i][0], clusters[j][0]
                    if a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]:
                        clusters[i][0] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                        clusters[i][1].extend(clusters[j][1])
                        del clusters[j]
                        merged = True
                        break
                if merged:
                    break
        return [members for _, members in clusters]

    def _update_event_crop_boxes(self, cam_key: str, tracked_bboxes: list, full_w: int, full_h: int) -> None:
        """Add a frozen square crop box for any cluster of tracked bboxes not yet covered.

        Existing boxes are never moved or resized, so all crops of one event stay centered on the
        same spot regardless of bbox jitter. A bbox that grew mostly outside its box (coverage below
        MIN_BBOX_COVERAGE) gets a new frozen box, so the crop re-anchors once instead of drifting.
        """
        frozen = self._states[cam_key]["event_crop_boxes"]
        uncovered = [
            bbox
            for bbox in tracked_bboxes
            if not any(self._bbox_coverage(bbox, box, full_w, full_h) >= MIN_BBOX_COVERAGE for box in frozen)
        ]
        for cluster in self._cluster_bboxes(uncovered):
            self._add_crop_box(frozen, self._compute_crop_box(cluster, full_w, full_h))

    @staticmethod
    def _add_crop_box(frozen: list, box: Tuple[int, int, int, int]) -> None:
        """Append a frozen box unless a near-identical one already exists.

        A cluster too large to be covered by a square crop stays uncovered every frame and would
        otherwise re-append the same capped box forever; the IoU guard bounds the box count.
        """
        if not any(Engine._box_iou(box, existing) > 0.9 for existing in frozen):
            frozen.append(box)

    @staticmethod
    def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
        inter_w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        inter_h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = inter_w * inter_h
        if inter <= 0:
            return 0.0
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _bbox_coverage(bbox: list, box: Tuple[int, int, int, int], img_w: int, img_h: int) -> float:
        """Fraction of the bbox area (normalized coords) covered by the pixel box."""
        bx1, by1 = bbox[0] * img_w, bbox[1] * img_h
        bx2, by2 = bbox[2] * img_w, bbox[3] * img_h
        inter_w = max(0.0, min(bx2, box[2]) - max(bx1, box[0]))
        inter_h = max(0.0, min(by2, box[3]) - max(by1, box[1]))
        area = (bx2 - bx1) * (by2 - by1)
        if area <= 0:
            # Degenerate bbox: covered if its center falls inside the box
            cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
            return 1.0 if box[0] <= cx <= box[2] and box[1] <= cy <= box[3] else 0.0
        return inter_w * inter_h / area

    def _assign_crop_boxes(self, bboxes: list, cam_key: str, full_w: int, full_h: int) -> list:
        """Pick, for each bbox, the frozen box covering it best; add a fresh one if none covers it enough.

        Gating on coverage (not raw overlap) keeps a drifted bbox from being cropped on an old box it
        only grazes: when the best frozen box covers less than MIN_BBOX_COVERAGE, the bbox is given a
        box centered on it — unless it is too large for any square crop to cover better.
        """
        frozen = self._states[cam_key]["event_crop_boxes"]
        assigned = []
        for bbox in bboxes:
            best, best_cov = None, -1.0
            for box in frozen:
                cov = self._bbox_coverage(bbox, box, full_w, full_h)
                if cov > best_cov:
                    best, best_cov = box, cov
            if best is None or best_cov < MIN_BBOX_COVERAGE:
                fresh = self._compute_crop_box([bbox], full_w, full_h)
                if best is None or self._bbox_coverage(bbox, fresh, full_w, full_h) > best_cov:
                    self._add_crop_box(frozen, fresh)
                    best = fresh
            assigned.append(best)
        return assigned

    def _encode_detection_crops(
        self,
        context_crop: Optional[ContextCrop],
        bboxes: list,
        crop_boxes: Optional[list],
    ) -> Optional[list[bytes]]:
        """Cut one 224x224 JPEG per bbox out of the context crop, using the frozen event crop boxes."""
        if context_crop is None or not bboxes or not crop_boxes or len(crop_boxes) != len(bboxes):
            return None
        region = Image.open(io.BytesIO(context_crop.jpeg))
        region_w, region_h = region.size
        # The stored region may be downscaled, so map full-frame crop boxes through the actual
        # JPEG-to-region scale rather than assuming 1:1 with the full-frame box.
        scale_x = region_w / max(context_crop.right - context_crop.left, 1)
        scale_y = region_h / max(context_crop.bottom - context_crop.top, 1)
        crops: list[bytes] = []
        for box in crop_boxes:
            local = self._fit_box(
                (
                    (box[0] - context_crop.left) * scale_x,
                    (box[1] - context_crop.top) * scale_y,
                    (box[2] - context_crop.left) * scale_x,
                    (box[3] - context_crop.top) * scale_y,
                ),
                region_w,
                region_h,
            )
            lx1, ly1, lx2, ly2 = (round(v) for v in local)
            # A frozen box larger than the stored region gets clipped above; re-square the
            # crop on its center so the 224x224 resize never distorts the aspect ratio.
            w, h = lx2 - lx1, ly2 - ly1
            if w != h:
                side = min(w, h)
                lx1 += (w - side) // 2
                ly1 += (h - side) // 2
                lx2, ly2 = lx1 + side, ly1 + side
            crop = region.crop((lx1, ly1, lx2, ly2))
            crop_w, crop_h = crop.size
            downscaling = crop_w > 224 or crop_h > 224
            if (crop_w, crop_h) != (224, 224):
                crop = crop.resize((224, 224), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            if downscaling:
                crop.save(buf, format="JPEG", quality=CROP_JPEG_QUALITY_LARGE)
            else:
                # Crop was at or below 224 — keep more detail with no chroma subsampling.
                crop.save(buf, format="JPEG", quality=CROP_JPEG_QUALITY_SMALL, subsampling=0, optimize=True)
            crops.append(buf.getvalue())
        return crops

    @staticmethod
    def _backfill_bboxes(bboxes: list, preds: np.ndarray, tracked: np.ndarray) -> list:
        """For each raw pred overlapping a tracked location but not yet in bboxes, append it with conf=0."""
        if tracked.shape[0] == 0 or preds.shape[0] == 0:
            return list(bboxes)
        existing = np.array([b[:4] for b in bboxes], dtype=np.float64) if bboxes else np.empty((0, 4))
        ious_tracked = box_iou(preds[:, :4], tracked)  # shape (n_tracked, n_preds)
        hits_tracked = (ious_tracked > 0).any(axis=0)  # per pred
        out = list(bboxes)
        for p_idx in np.where(hits_tracked)[0]:
            box = preds[p_idx, :4]
            if existing.shape[0] and (box_iou(box[None, :], existing) > 0).any():
                continue
            out.append([float(box[0]), float(box[1]), float(box[2]), float(box[3]), 0.0])
            existing = np.vstack([existing, box[None, :]])
        return out

    def _update_shift_bank(self, cam_key: str, pose: Optional[Dict[str, Any]]) -> None:
        """Start a reference bank from the reference image of the pose, or a new one when it changed.

        The API sets it from the first daily pose image it receives: none before that.
        """
        key = pose.get("reference_image") if pose else None
        url = pose.get("reference_image_url") if pose else None
        if not key or not url:
            self.shift_banks.pop(cam_key, None)
            return
        if cam_key in self.shift_banks and self.shift_banks[cam_key].key == key:
            return
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            anchor = Image.open(io.BytesIO(response.content))
            anchor.load()
            bank = ReferenceBank(key, anchor)
        except (RequestException, OSError) as e:
            # The reference changed: the old bank would measure the shift from the wrong image
            self.shift_banks.pop(cam_key, None)
            logger.warning("[%s] Could not download the reference image: %s", cam_key, e)
            return
        except Exception:  # the measure is optional: it must never stop detection
            self.shift_banks.pop(cam_key, None)
            logger.exception("[%s] Camera shift: could not use the reference image", cam_key)
            return
        self.shift_banks[cam_key] = bank
        logger.info(
            "[%s] Camera shift measured from the reference image %s, rows below %.2f of the height",
            cam_key,
            key,
            self.shift_banks[cam_key].top,
        )

    def _measure_shift(self, cam_id: str, jpeg_bytes: bytes) -> Optional[Tuple[float, float, float, str]]:
        """Shift of an alert frame from the reference image of its pose, with the key of that image, None when
        unknown"""
        bank = self.shift_banks.get(cam_id)
        if bank is None:
            return None
        try:
            shift = bank.measure(Image.open(io.BytesIO(jpeg_bytes)))
        except Exception:  # the measure is optional: it must never block the alerts
            logger.exception("[%s] Camera shift: measure failed", cam_id)
            return None
        if shift is None or max(abs(shift[0]), abs(shift[1])) > 1:  # the API takes values in [-1, 1]
            logger.info("[%s] Camera shift: no reliable registration", cam_id)
            return None
        # A correlation, can exceed 1 by rounding on an identical frame
        logger.info("[%s] Camera shift: dx %.4f dy %.4f (score %.2f)", cam_id, *shift)
        return shift[0], shift[1], min(shift[2], 1.0), bank.key

    def _stage_alert(
        self,
        context_crop: Optional[ContextCrop],
        cam_id: str,
        ts: str,
        bboxes: list,
        jpeg_bytes: Optional[bytes] = None,
        crop_boxes: Optional[list] = None,
        temporal_scores: Optional[List[float]] = None,
        native: Optional[Tuple[List[bytes], List[Tuple[float, float, float, float]]]] = None,
    ) -> None:
        # Store information in the queue
        self._alerts.append({
            "context_crop": context_crop,
            "cam_id": cam_id,
            "ts": ts,
            "media_id": None,
            "alert_id": None,
            "bboxes": bboxes,
            "jpeg_bytes": jpeg_bytes,
            "crop_boxes": crop_boxes,
            "temporal_scores": temporal_scores,  # one per bbox, None when no device score is sent
            "native": native,  # native crops and their windows, one per bbox, None when not sent
        })

    @staticmethod
    def _is_api_404(response: Response) -> bool:
        """Whether the API wrote this 404, as opposed to the proxy in front of it.

        The API explains its errors in a JSON `detail`. While its container is stopped or starting, the proxy
        has no route to it and answers a plain text 404.
        """
        try:
            body = response.json()
        except ValueError:
            return False
        return isinstance(body, dict) and "detail" in body

    def _process_alerts(self) -> None:
        if self.cam_creds is not None:
            for _ in range(len(self._alerts)):
                # try to upload the oldest element
                frame_info = self._alerts[0]
                cam_id = frame_info["cam_id"]
                logger.info("[%s] Sending alert from %s", cam_id, frame_info["ts"])

                # Save alert on device
                if self.save_detections_frames:
                    self._local_backup(
                        None,
                        cam_id,
                        encoded_bytes=frame_info.get("jpeg_bytes"),
                    )

                try:
                    # Detection creation. An empty bbox list is a frame with no detection: the
                    # API attaches it to the ongoing sequences of the pose, or answers 204.
                    bboxes = self._alerts[0]["bboxes"]
                    jpeg_bytes = frame_info.get("jpeg_bytes")
                    if jpeg_bytes is None:
                        # The full frame is no longer kept in RAM, so there is nothing to re-encode.
                        logger.warning("[%s] Skipping alert without encoded frame", cam_id)
                        self._alerts.popleft()
                        continue
                    bboxes = [tuple(bboxe) for bboxe in bboxes]
                    crops = self._encode_detection_crops(
                        frame_info.get("context_crop"), bboxes, frame_info.get("crop_boxes")
                    )
                    _, pose_id = self.cam_creds[cam_id]
                    ip = cam_id.split("_")[0]
                    native = frame_info.get("native")
                    if "shift" not in frame_info:  # measured once, the upload may be retried
                        frame_info["shift"] = self._measure_shift(cam_id, jpeg_bytes)
                    response = self.api_client[ip].create_detection(
                        jpeg_bytes,
                        bboxes,
                        pose_id,
                        crops=crops,
                        recorded_at=frame_info["ts"],
                        temporal_model_scores=frame_info.get("temporal_scores"),
                        native_crops=native[0] if native else None,
                        native_crop_windows=native[1] if native else None,
                        shift=frame_info["shift"],
                    )

                    if (
                        response.status_code >= 500
                        or response.status_code in RETRYABLE_STATUS
                        or (response.status_code == 404 and not self._is_api_404(response))
                    ):
                        raise RequestException(f"API error {response.status_code}: {response.text}")

                    if 200 <= response.status_code < 300:
                        # A 204 answers a frame with no detection that extended no sequence:
                        # nothing was stored, so there is no detection id to look for.
                        if response.status_code != 204:
                            try:
                                response.json()["id"]
                            except (ValueError, KeyError, TypeError):
                                raise RequestException(
                                    f"success {response.status_code} without a detection id: {response.text}"
                                ) from None
                        logger.info("[%s] Alert sent, %d remaining in cache", cam_id, len(self._alerts) - 1)
                    else:
                        # Rejected for good: keeping the alert would only replay the same failure
                        # and block the whole queue behind it.
                        logger.error("[%s] Alert rejected (%s): %s", cam_id, response.status_code, response.text)
                    self._alerts.popleft()

                except ValueError as e:
                    # The client refused to serialize the payload, so a retry cannot help either.
                    logger.error("[%s] Invalid alert payload, dropping it: %s", cam_id, e)
                    self._alerts.popleft()

                except (KeyError, RequestException) as e:
                    logger.error("[%s] Unable to upload cache: %s", cam_id, e)
                    break

    def _local_backup(
        self,
        img: Optional[Image.Image],
        cam_id: Optional[str],
        is_alert: bool = True,
        encoded_bytes: Optional[bytes] = None,
    ) -> None:
        """Save image on device

        Args:
            img: Image to save; may be None when `encoded_bytes` is provided
            cam_id (str): camera id (ip address)
            is_alert (bool): is the frame an alert ?
            encoded_bytes: pre-encoded JPEG bytes — written verbatim when provided so the
                on-disk file is byte-identical to what was scored / uploaded.
        """
        if img is None and encoded_bytes is None:
            return
        if time.monotonic() < self._backup_retry_at:
            return
        folder = "alerts" if is_alert else "save"
        try:
            # The root is never created here, so an unmounted USB key does not fill the SD card
            if not self._backup_folder.is_dir():
                raise FileNotFoundError(f"backup folder {self._backup_folder} is missing")
            backup_cache = self._backup_folder / folder
            backup_cache.mkdir(exist_ok=True)
            # Cleanup runs once per hour; the timestamp is set after it succeeds, so a failure
            # (key unplugged) is retried with the next saved frame.
            now = time.monotonic()
            if now - self._last_backup_clean >= 3600:
                self._clean_local_backup()
                self._last_backup_clean = now
            day_cache = backup_cache / time.strftime("%Y%m%d")
            day_cache.mkdir(exist_ok=True)
            cam_cache = day_cache / str(cam_id)
            cam_cache.mkdir(exist_ok=True)
            file = cam_cache / f"{time.strftime('%Y%m%d-%H%M%S')}.jpg"
            # Write next to the target then rename, so a key unplugged mid-write never leaves a truncated jpg
            tmp = file.with_suffix(".jpg.tmp")
            if encoded_bytes is not None:
                tmp.write_bytes(encoded_bytes)
            elif img is not None:
                img.save(tmp, format="JPEG")
            tmp.replace(file)
            self._backup_unavailable = False
        except OSError as e:
            if not self._backup_unavailable:
                logger.warning("Frames are not saved, retrying every %d s: %s", BACKUP_RETRY_PERIOD, e)
            self._backup_unavailable = True
            self._backup_retry_at = time.monotonic() + BACKUP_RETRY_PERIOD

    def _clean_local_backup(self) -> None:
        """Delete the oldest days of the backup, save/ first then alerts/, while the filesystem holding
        it is over _backup_size MB used or under 10% free.

        shutil.disk_usage is one statvfs call, so this never walks the key. Cleanup runs hourly, so the
        10% free margin is the headroom for one hour of frames (a few hundred MB).
        """

        def over() -> bool:
            usage = shutil.disk_usage(self._backup_folder)
            return usage.free < usage.total // 10 or (usage.total - usage.free) // 1024**2 > self._backup_size

        for folder in ("save", "alerts"):
            for day in sorted((self._backup_folder / folder).glob("*")):
                if not over():
                    return
                shutil.rmtree(day)
