# Copyright (C) 2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from pyroengine.engine import Engine
from pyroengine.occlusion import agreed_shift, groups, matching_point, origin

CAM = "192.168.1.10_1"
# fake_pred (cx, cy, w, h, conf) in model pixels: normalized xyxy [0.4, 0.4, 0.5, 0.5, 0.6]
PRED = np.array([[460.8, 460.8, 102.4, 102.4, 0.6]])
TWO = np.array([[460.8, 460.8, 102.4, 102.4, 0.6], [870.4, 870.4, 102.4, 102.4, 0.6]])  # + [0.8, 0.8, 0.9, 0.9]
START = (0.45, 0.5)  # bottom-centre of the PRED box


def test_origin_is_the_steady_edge_else_the_bottom_centre():
    still = [[0.4, 0.4, 0.5, 0.5]] * 3
    assert origin(still) == pytest.approx(START)
    drifting_right = [[0.4, 0.4, 0.5, 0.5], [0.4, 0.4, 0.55, 0.5], [0.401, 0.4, 0.6, 0.51]]
    assert origin(drifting_right) == pytest.approx((0.4, 0.5))
    drifting_left = [[0.4, 0.4, 0.5, 0.5], [0.35, 0.4, 0.5, 0.5], [0.3, 0.4, 0.5, 0.5]]
    assert origin(drifting_left) == pytest.approx((0.5, 0.5))
    growing = [[0.4, 0.4, 0.5, 0.5], [0.35, 0.4, 0.55, 0.5], [0.3, 0.4, 0.6, 0.5]]
    assert origin(growing) == pytest.approx(START)


def test_groups_link_boxes_by_overlap():
    a, b, c = [0.1, 0.1, 0.2, 0.2], [0.15, 0.15, 0.25, 0.25], [0.5, 0.5, 0.6, 0.6]
    assert sorted(len(g) for g in groups([a, c, b])) == [1, 2]
    assert len(groups([a, c, [0.18, 0.18, 0.55, 0.55]])) == 1  # one box joins two groups


def test_shift_is_trusted_when_most_frames_agree():
    assert agreed_shift([(0.01, 0.0), (0.011, 0.0), (0.2, 0.0)], 4) is None  # 2 of 4 agree
    assert agreed_shift([(0.01, 0.0), (0.011, 0.0), (0.0105, 0.001), (0.2, 0.0)], 4) == pytest.approx((0.01075, 0.0))
    assert agreed_shift([], 3) is None


def test_point_is_moved_by_the_shift():
    points = {"1": (0.43, 0.49)}
    assert matching_point(START, points, (0.0, 0.0), (0.02, 0.005)) is None  # 0.01 too low
    assert matching_point(START, points, (0.0, 0.01), (0.02, 0.005)) == "1"
    assert matching_point(START, points, (0.0, 0.01), (0.01, 0.005)) is None


def _engine(tmp_path, points, key="ref.jpg", shift=(0.0, 0.0, 0.9), **kwargs):
    """A pose with these occlusion points (as the API lists them) and a reference bank measuring `shift`."""
    kwargs.setdefault("nb_consecutive_frames", 6)  # as in production
    engine = Engine(cache_folder=str(tmp_path), conf_thresh=0.1, cam_creds={CAM: ("token", 7)}, **kwargs)
    api = MagicMock()
    api.list_pose_masks.return_value = MagicMock(json=MagicMock(return_value=points))
    engine.api_client = {"192.168.1.10": api}
    engine.shift_banks[CAM] = MagicMock(key=key, measure=MagicMock(return_value=shift))
    return engine


def _fire(engine, n, pred=PRED):
    rng = np.random.default_rng(0)
    for _ in range(n):
        noise = rng.integers(0, 256, (72, 128, 3), dtype=np.uint8)
        engine.predict(Image.fromarray(noise), CAM, fake_pred=pred.T.copy())


POINT = [{"id": 3, "x": 0.45, "y": 0.49, "reference_image": "ref.jpg"}]


@pytest.mark.parametrize(
    ("points", "key", "pred", "shift", "sent"),
    [
        (POINT, "ref.jpg", PRED, (0.0, 0.01, 0.9), False),  # the point moved by the shift: masked
        (POINT, "ref.jpg", PRED, (0.0, 0.0, 0.9), True),  # not moved: 0.01 too high
        (POINT, "new.jpg", PRED, (0.0, 0.01, 0.9), True),  # placed on an older reference
        (POINT, "ref.jpg", TWO, (0.0, 0.01, 0.9), True),  # a second smoke may be a fire
        (POINT, "ref.jpg", PRED, None, True),  # no registration
        ([], "ref.jpg", PRED, (0.0, 0.01, 0.9), True),
    ],
)
def test_event_starting_at_a_point_is_not_sent(tmp_path, points, key, pred, shift, sent):
    engine = _engine(tmp_path, points, key, shift)
    _fire(engine, 4, pred)
    assert engine._states[CAM]["ongoing"]
    assert bool(engine._alerts) is sent
    assert all(e[4] for e in engine._states[CAM]["last_predictions"] if len(e[1]))  # sent or dropped


def test_the_decision_is_taken_once_per_event(tmp_path):
    engine = _engine(tmp_path, POINT, shift=(0.0, 0.01, 0.9))
    _fire(engine, 3)
    assert engine._states[CAM]["masked"]  # the boxes of the masked smoke
    engine.shift_banks[CAM].measure.return_value = (0.0, 0.0, 0.9)  # would no longer match
    _fire(engine, 2)
    assert not engine._alerts
    engine._end_event(CAM)
    assert engine._states[CAM]["masked"] is None


def test_masked_event_is_never_scored(tmp_path):
    engine = _engine(tmp_path, POINT, shift=(0.0, 0.01, 0.9), temporal_api_url="http://localhost:8082")
    engine.temporal = MagicMock()
    _fire(engine, 5)
    engine.temporal.submit.assert_not_called()
    assert not engine._alerts
    assert engine._states[CAM]["temporal_events"][-1]["masked"]


def test_box_masks_of_an_older_api_are_ignored(tmp_path):
    engine = _engine(tmp_path, [{"id": 1, "mask": "(0.1,0.1,0.2,0.2)"}])
    _fire(engine, 1)
    assert CAM not in engine.occlusion_points


FAR = np.array([[870.4, 870.4, 102.4, 102.4, 0.6]])  # [0.8, 0.8, 0.9, 0.9]


@pytest.mark.parametrize("later", [TWO, FAR])
def test_another_smoke_lifts_the_mask(tmp_path, later):
    engine = _engine(tmp_path, POINT, shift=(0.0, 0.01, 0.9))
    _fire(engine, 4)
    assert not engine._alerts
    _fire(engine, 1, later)
    assert engine._states[CAM]["masked"] is False
    assert len(engine._alerts) == 1  # the frames dropped before are not sent


def test_another_smoke_starts_a_scored_event(tmp_path):
    engine = _engine(tmp_path, POINT, shift=(0.0, 0.01, 0.9), temporal_api_url="http://localhost:8082")
    engine.temporal = MagicMock()
    _fire(engine, 4)
    _fire(engine, 1, FAR)
    new = engine._states[CAM]["temporal_events"][-1]  # the masked one ended and was dropped
    assert not new["masked"]
    assert len(new["frames"]) == 1


def test_two_smokes_in_one_frame_are_not_masked_even_when_joined_later(tmp_path):
    wide = np.array([[665.6, 665.6, 512.0, 512.0, 0.6]])  # [0.4, 0.4, 0.9, 0.9] covers both boxes of TWO
    engine = _engine(tmp_path, POINT, shift=(0.0, 0.01, 0.9))
    _fire(engine, 1, TWO)
    _fire(engine, 1, wide)
    _fire(engine, 2)
    assert engine._alerts


def test_a_second_smoke_later_in_a_long_lead_up_is_not_masked(tmp_path):
    engine = _engine(tmp_path, POINT, shift=(0.0, 0.01, 0.9), nb_consecutive_frames=10)
    _fire(engine, 4)  # 4 of 10: not yet an event
    assert not engine._states[CAM]["ongoing"]
    _fire(engine, 1, TWO)
    assert engine._states[CAM]["ongoing"]
    assert engine._alerts
