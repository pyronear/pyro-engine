# Copyright (C) 2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Camera shift: offset of a pose's frames from its reference image (the first image the API received for it).

A PTZ camera does not come back exactly to its preset, and drifts over time. Frames are registered
(translation only) on the terrain and the skyline, the sky above being left out since clouds move. The
skyline is found once per pose, on the anchor, and the same rows are used for every frame of the pose. The
reference image (the anchor) does not match every frame: night, low sun and seasons change the
scene. A bank keeps, in RAM, one recent patrol frame per slot of the day (1 h after sunrise, solar noon, 1 h before
sunset), each registered directly on the anchor, and a frame is measured on the reference it matches best.
"""

import functools
import logging
import math
from datetime import date, datetime, timedelta, timezone
from typing import Dict, NamedTuple, Optional, Tuple

import cv2
import httpx
import ncnn
import numpy as np
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from PIL import Image

__all__ = ["ReferenceBank", "prepare", "register", "skyline_top"]

logger = logging.getLogger(__name__)

WIDTH = 640  # registration width: 480-640 px keep the error under 1 px at full resolution
CROP_TOP = 0.45  # rows above are mostly sky: the cut when the skyline is not found
SKY_MARGIN = 0.05  # kept above the skyline, more than the camera moves
MAX_TOP = 0.6  # a skyline lower than this is a sky model error (night, fog): the fixed cut is used
# Text burnt into the image (name, date) does not move with the camera, and registration would lock onto it:
# some cameras write it in a band along the top or the bottom edge, so these bands are never used
OVERLAY_TOP = 0.1
OVERLAY_BOTTOM = 0.88
# Sky segmentation model of smoke-localization, downloaded once
SKY_REPO_ID = "pyronear/skyseg"
SKY_REVISION = "v1.0.0"
SKY_MODEL = "skysegsmall_sim-opt-fp16"
SKY_INPUT = 384
VALID = 0.5  # lowest score of a registration that is trusted
SLOT_WINDOW = timedelta(minutes=30)  # a slot's reference is retaken once a day, this close to the slot's time


class Prepared(NamedTuple):
    grad: np.ndarray  # normalized gradient magnitude of the terrain crop
    height: int  # height of the resized frame, before the crop


@functools.cache
def _sky_net() -> ncnn.Net:
    files = {ext: hf_hub_download(SKY_REPO_ID, f"{SKY_MODEL}.{ext}", revision=SKY_REVISION) for ext in ("param", "bin")}
    net = ncnn.Net()
    net.load_param(files["param"])
    net.load_model(files["bin"])
    return net


def skyline_top(img: Image.Image) -> float:
    """Top of the rows to register on, as a fraction of the height: just above the skyline.

    CROP_TOP when the model cannot be downloaded, or finds too little sky or a skyline too low.
    """
    try:
        net = _sky_net()
    except (OSError, EntryNotFoundError, httpx.HTTPError) as e:  # offline, missing repo or file
        logger.warning("Sky model unavailable, fixed registration crop used: %s", e)
        return CROP_TOP
    rgb = np.ascontiguousarray(np.asarray(img.convert("RGB")))
    h, w = rgb.shape[:2]
    mat = ncnn.Mat.from_pixels_resize(rgb, ncnn.Mat.PixelType.PIXEL_RGB, w, h, SKY_INPUT, SKY_INPUT)
    mat.substract_mean_normalize([0.0, 0.0, 0.0], [1 / 255.0] * 3)
    ex = net.create_extractor()
    ex.input("input.1", mat)
    _, out = ex.extract("1959")
    sky = np.array(out).squeeze() > 0.5
    columns = sky.any(axis=0)
    if columns.mean() < 0.1:
        return CROP_TOP
    lowest_sky = sky.shape[0] - 1 - np.argmax(sky[::-1], axis=0)
    top = max(0.0, float(np.percentile(lowest_sky[columns], 10)) / sky.shape[0] - SKY_MARGIN)
    return top if top <= MAX_TOP else CROP_TOP


def prepare(img: Image.Image, top: float = CROP_TOP) -> Prepared:
    gray = np.asarray(img.convert("L"))
    height = round(WIDTH * gray.shape[0] / gray.shape[1])
    gray = cv2.resize(gray, (WIDTH, height), interpolation=cv2.INTER_AREA)
    g = gray[int(height * max(top, OVERLAY_TOP)) : int(height * OVERLAY_BOTTOM)].astype(np.float32) / 255.0
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return Prepared(mag / max(float(mag.max()), 1e-6), height)


def register(ref: Prepared, img: Prepared) -> Optional[Tuple[float, float, float]]:
    """Translation of `img` from `ref`, relative to the frame width and height, and the correlation score.

    A point at x in `ref` is at x + dx in `img`. None when the images differ in shape or ECC fails.
    """
    if ref.grad.shape != img.grad.shape:
        return None
    window = cv2.createHanningWindow(ref.grad.shape[::-1], cv2.CV_32F)
    # Copies: with a window, phaseCorrelate can write into its inputs (sizes it needs no padding for)
    (sx, sy), _ = cv2.phaseCorrelate(ref.grad.copy(), img.grad.copy(), window)
    warp = np.array([[1, 0, sx], [0, 1, sy]], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6)
    try:
        mask = np.ones(ref.grad.shape, dtype=np.uint8)  # whole crop: same as no mask
        score, warp = cv2.findTransformECC(ref.grad, img.grad, warp, cv2.MOTION_TRANSLATION, criteria, mask, 5)
    except cv2.error:  # no convergence, e.g. a frame without texture (fog, night)
        return None
    return float(warp[0, 2]) / WIDTH, float(warp[1, 2]) / ref.height, float(score)


def sun_times(day: date, lat: float, lon: float) -> Tuple[datetime, datetime, datetime]:
    """UTC sunrise, solar noon and sunset (sunrise equation, a few minutes accurate)"""
    j = (day - date(2000, 1, 1)).days - lon / 360  # mean solar time, in days since J2000
    m = math.radians((357.5291 + 0.98560028 * j) % 360)  # mean anomaly
    c = 1.9148 * math.sin(m) + 0.02 * math.sin(2 * m) + 0.0003 * math.sin(3 * m)
    ecl = math.radians((math.degrees(m) + c + 282.9372) % 360)  # ecliptic longitude
    transit = j + 0.0053 * math.sin(m) - 0.0069 * math.sin(2 * ecl)
    dec = math.asin(math.sin(ecl) * math.sin(math.radians(23.4397)))
    phi = math.radians(lat)
    cos_w = (math.sin(math.radians(-0.833)) - math.sin(phi) * math.sin(dec)) / (math.cos(phi) * math.cos(dec))
    w = math.degrees(math.acos(min(max(cos_w, -1.0), 1.0))) / 360
    j2000 = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)
    return j2000 + timedelta(days=transit - w), j2000 + timedelta(days=transit), j2000 + timedelta(days=transit + w)


def slot_times(day: date, lat: float, lon: float) -> Dict[str, datetime]:
    """UTC time of each slot of the day. Fixed hours would not do: a 16:00 frame is midday light in June
    and dusk in December. Night frames never get here: the engine skips them."""
    sunrise, noon, sunset = sun_times(day, lat, lon)
    return {"morning": sunrise + timedelta(hours=1), "midday": noon, "evening": sunset - timedelta(hours=1)}


class Reference(NamedTuple):
    img: Prepared
    offset: Tuple[float, float]  # from the anchor, relative
    day: Optional[date]  # day it was taken, None for the anchor


class ReferenceBank:
    """The anchor and one recent patrol frame per slot of the day of one pose, kept in RAM.

    Args:
        key: bucket key of the anchor, to tell when the reference image of the pose changed
        anchor: the reference image of the pose
    """

    def __init__(self, key: str, anchor: Image.Image) -> None:
        self.key = key
        self.top = skyline_top(anchor)
        self.refs: Dict[str, Reference] = {"anchor": Reference(prepare(anchor, self.top), (0.0, 0.0), None)}

    def refresh(self, frame: Image.Image, now: datetime, lat: float, lon: float) -> None:
        """Take a patrol frame as the reference of the closest slot: when the slot has none, or once a day close
        to the slot's time.

        A frame joins only if it registers directly on the anchor. References are never chained through one
        another, so a wrong registration cannot be passed on to the next ones.

        Args:
            frame: patrol frame of the pose
            now: current time, timezone aware
            lat: latitude of the camera
            lon: longitude of the camera
        """
        # Slots of the day before and after too: the local evening can fall after midnight UTC
        day, slot, time = min(
            (
                (d, s, t)
                for d in (now.date() + timedelta(days=k) for k in (-1, 0, 1))
                for s, t in slot_times(d, lat, lon).items()
            ),
            key=lambda c: abs(c[2] - now),
        )
        current = self.refs.get(slot)
        if current is not None and (current.day == day or abs(time - now) > SLOT_WINDOW):
            return
        img = prepare(frame, self.top)
        r = register(self.refs["anchor"].img, img)
        if r is not None and r[2] >= VALID:
            self.refs[slot] = Reference(img, (r[0], r[1]), day)

    def measure(self, frame: Image.Image) -> Optional[Tuple[float, float, float]]:
        """Shift of a frame from the anchor (relative dx, dy) and the score of the reference it matched best"""
        img = prepare(frame, self.top)
        best: Optional[Tuple[float, float, float]] = None
        for ref in self.refs.values():
            r = register(ref.img, img)
            if r is not None and r[2] >= VALID and (best is None or r[2] > best[2]):
                best = (ref.offset[0] + r[0], ref.offset[1] + r[1], r[2])
        return best
