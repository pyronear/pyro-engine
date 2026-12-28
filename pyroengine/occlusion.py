# Copyright (C) 2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Occlusion points: where a known smoke (chimney, factory) starts, placed by hand on the reference image of a pose.

An event is masked when its smoke starts at a point, once the camera shift since the reference image is added. A
plume drifts along the horizon, so its boxes often frame its continuation and not its start: the start is read on
the first frames of the event, from the box edge that stays put.
"""

from statistics import median, pstdev
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["FIRST", "MIN_FRAMES", "TRACK", "agreed_shift", "groups", "matching_point", "origin", "strays"]

FIRST = 4  # frames of an event that locate where its smoke starts: the plume drifts afterwards
MIN_FRAMES = 3  # fewer boxes show no steady edge
FIXED = 0.004  # side edges that move less than this belong to a box that stays put (5 px at 1280)
AGREE = 0.002  # the shifts of most frames of an event lie this close to their median
TRACK = 8  # recent boxes of a masked smoke that a box of the next frame must touch

Box = Sequence[float]  # x1, y1, x2, y2, relative to the frame


def _overlap(a: Box, b: Box) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def groups(boxes: Sequence[Box]) -> List[List[Box]]:
    """The boxes split into groups linked by overlap: one group per smoke."""
    found: List[List[Box]] = []
    for box in boxes:
        linked = [g for g in found if any(_overlap(box, other) for other in g)]
        found = [g for g in found if all(g is not other for other in linked)]
        found.append([b for g in linked for b in g] + [box])
    return found


def strays(boxes: Sequence[Box], track: Sequence[Box]) -> bool:
    """Whether a box overlaps none of the track: another smoke than the one followed."""
    return any(not any(_overlap(box, other) for other in track) for box in boxes)


def origin(boxes: Sequence[Box]) -> Tuple[float, float]:
    """Where the smoke of these boxes starts: the side edge that moves half as much as the other (a plume is
    anchored at its source), else the bottom-centre, at the height of the base of the boxes."""
    left, right = pstdev(b[0] for b in boxes), pstdev(b[2] for b in boxes)
    y = median(b[3] for b in boxes)
    if max(left, right) >= FIXED:
        if left < 0.5 * right:
            return median(b[0] for b in boxes), y
        if right < 0.5 * left:
            return median(b[2] for b in boxes), y
    return median((b[0] + b[2]) / 2 for b in boxes), y


def agreed_shift(shifts: Sequence[Tuple[float, float]], frames: int) -> Optional[Tuple[float, float]]:
    """Median shift of an event, None unless more than half of its `frames` registered within AGREE of it: frames
    of one event look alike, a few outliers are a failed registration."""
    if not shifts:
        return None
    dx, dy = median(s[0] for s in shifts), median(s[1] for s in shifts)
    close = sum(abs(s[0] - dx) <= AGREE and abs(s[1] - dy) <= AGREE for s in shifts)
    return (dx, dy) if 2 * close > frames else None


def matching_point(
    start: Tuple[float, float],
    points: Dict[str, Tuple[float, float]],
    shift: Tuple[float, float],
    tol: Tuple[float, float],
) -> Optional[str]:
    """Id of the first point that `start` lies within `tol` of, once the point is moved by `shift`. Boxes come
    rounded to three decimals, so a start right on the limit is common: it counts as in."""
    for point_id, (x, y) in points.items():
        if abs(start[0] - x - shift[0]) <= tol[0] + 1e-9 and abs(start[1] - y - shift[1]) <= tol[1] + 1e-9:
            return point_id
    return None
