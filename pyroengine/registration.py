# Copyright (C) 2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Camera shift: offset of a pose's frames from the image its occlusion masks were drawn on.

A PTZ camera does not come back exactly to its preset, and drifts over time. Frames are registered
(translation only) on the terrain and the skyline, the sky above being left out since clouds move. The
skyline is found once per pose, on the anchor, and the same rows are used for every frame of the pose. The image
the masks were drawn on (the anchor) does not match every frame: night, low sun and seasons change the
scene. A bank keeps, in RAM, one recent patrol frame per 6 h slot of the day, each linked back to the
anchor, and a frame is measured on the reference it matches best.
"""

import functools
import logging
from datetime import date, datetime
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
# Sky segmentation model of smoke-localization, downloaded once
SKY_REPO_ID = "pyronear/skyseg"
SKY_REVISION = "v1.0.0"
SKY_MODEL = "skysegsmall_sim-opt-fp16"
SKY_INPUT = 384
VALID = 0.5  # lowest score of a registration that is trusted
DIRECT = 0.7  # score from which a new reference is linked straight to the anchor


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
    g = gray[int(height * top) :].astype(np.float32) / 255.0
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


def slot_of(t: datetime) -> int:
    """6 h slot of the day: 0 night (21-03), 1 morning (03-09), 2 midday (09-15), 3 evening (15-21)"""
    return (t.hour + 3) // 6 % 4


class Reference(NamedTuple):
    img: Prepared
    offset: Tuple[float, float]  # from the anchor, relative
    hops: int  # registrations between this reference and the anchor
    day: Optional[date]  # day it was taken, None for the anchor


class ReferenceBank:
    """The anchor and one recent patrol frame per 6 h slot of one pose, kept in RAM.

    Args:
        key: bucket key of the anchor, to tell when the masks were redrawn on another image
        anchor: the image the occlusion masks were drawn on
    """

    def __init__(self, key: str, anchor: Image.Image) -> None:
        self.key = key
        self.top = skyline_top(anchor)
        self.refs: Dict[str, Reference] = {"anchor": Reference(prepare(anchor, self.top), (0.0, 0.0), 0, None)}

    def refresh(self, frame: Image.Image, now: datetime) -> None:
        """Take a patrol frame as the reference of its slot: when the slot has none, or once a day at mid-slot.

        A new reference is linked to the anchor when it matches it well, else to the reference it matches
        with the fewest registrations to the anchor, so that chains stay short instead of growing every day.
        """
        slot = slot_of(now)
        current = self.refs.get(str(slot))
        # mid-slot hours are 0, 6, 12 and 18
        if current is not None and (current.day == now.date() or now.hour % 6 != 0):
            return
        img = prepare(frame, self.top)
        links = {name: register(ref.img, img) for name, ref in self.refs.items() if name != str(slot)}
        valid = {name: r for name, r in links.items() if r is not None and r[2] >= VALID}
        if not valid:
            return
        anchor = valid.get("anchor")
        if anchor is not None and anchor[2] >= DIRECT:
            name = "anchor"
        else:
            name = min(valid, key=lambda n: (self.refs[n].hops, -valid[n][2]))
        dx, dy, _ = valid[name]
        base = self.refs[name]
        self.refs[str(slot)] = Reference(img, (base.offset[0] + dx, base.offset[1] + dy), base.hops + 1, now.date())

    def measure(self, frame: Image.Image) -> Optional[Tuple[float, float, float]]:
        """Shift of a frame from the anchor (relative dx, dy) and the score of the reference it matched best"""
        img = prepare(frame, self.top)
        best: Optional[Tuple[float, float, float]] = None
        for ref in self.refs.values():
            r = register(ref.img, img)
            if r is not None and r[2] >= VALID and (best is None or r[2] > best[2]):
                best = (ref.offset[0] + r[0], ref.offset[1] + r[1], r[2])
        return best
