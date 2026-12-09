import logging
from collections import deque

import numpy as np
from pyro_predictor import Classifier, Predictor
from pyro_predictor.utils import nms


def test_predictor_direct_import():
    """Predictor and Classifier are importable directly from pyro_predictor."""
    assert Predictor is not None
    assert Classifier is not None


def test_predictor_offline(mock_wildfire_image, mock_forest_image):
    predictor = Predictor(nb_consecutive_frames=4, verbose=False)

    out = predictor.predict(mock_forest_image)
    assert isinstance(out, float)
    assert 0 <= out <= 1
    assert len(predictor._states["-1"]["last_predictions"]) == 1
    assert predictor._states["-1"]["ongoing"] is False

    out = predictor.predict(mock_wildfire_image)
    assert isinstance(out, float)
    assert 0 <= out <= 1
    assert len(predictor._states["-1"]["last_predictions"]) == 2

    out = predictor.predict(mock_wildfire_image)
    assert isinstance(out, float)
    assert 0 <= out <= 1
    assert predictor._states["-1"]["ongoing"]


def test_predictor_per_camera_state(mock_wildfire_image, mock_forest_image):
    """Each cam_id maintains independent state."""
    predictor = Predictor(nb_consecutive_frames=4, verbose=False)

    predictor.predict(mock_wildfire_image, cam_id="cam_a")
    predictor.predict(mock_forest_image, cam_id="cam_b")

    assert len(predictor._states["cam_a"]["last_predictions"]) == 1
    assert len(predictor._states["cam_b"]["last_predictions"]) == 1
    # cam_a saw wildfire, cam_b saw forest — states are independent
    assert predictor._states["cam_a"]["last_predictions"][0][1].shape[0] > 0
    assert predictor._states["cam_b"]["last_predictions"][0][1].shape[0] == 0


def test_predictor_fake_pred(mock_wildfire_image):
    """fake_pred bypasses model and goes through state update."""
    predictor = Predictor(nb_consecutive_frames=4, verbose=False)

    fake = np.empty((0,))
    out = predictor.predict(mock_wildfire_image, fake_pred=fake)
    assert isinstance(out, float)

    fake = np.array([[0.1, 0.1, 0.2, 0.2, 0.9], [0.3, 0.3, 0.4, 0.4, 0.8]]).T
    out = predictor.predict(mock_wildfire_image, fake_pred=fake)
    assert isinstance(out, float)


def test_predictor_quiet_frame_no_info_logs(mock_wildfire_image, caplog):
    """A frame with no detection stays out of INFO, so a quiet round is silent."""
    predictor = Predictor(nb_consecutive_frames=2)
    with caplog.at_level(logging.INFO, logger="pyro_predictor"):
        predictor.predict(mock_wildfire_image, fake_pred=np.empty((0,)))
    assert caplog.records == []


def test_predictor_detection_emits_info_log(mock_wildfire_image, caplog):
    """A detection is always reported at INFO."""
    predictor = Predictor(nb_consecutive_frames=2)
    fake = np.array([[0.1, 0.1, 0.2, 0.2, 0.9], [0.3, 0.3, 0.4, 0.4, 0.8]]).T
    with caplog.at_level(logging.INFO, logger="pyro_predictor"):
        predictor.predict(mock_wildfire_image, cam_id="cam_a", fake_pred=fake)
    assert any(r.levelno == logging.INFO and "cam_a" in r.getMessage() for r in caplog.records)


def test_predictor_verbose_false_emits_no_info(mock_wildfire_image, caplog):
    """verbose=False keeps the caller's INFO stream clean, even on a detection."""
    predictor = Predictor(nb_consecutive_frames=2, verbose=False)
    fake = np.array([[0.1, 0.1, 0.2, 0.2, 0.9], [0.3, 0.3, 0.4, 0.4, 0.8]]).T
    with caplog.at_level(logging.INFO, logger="pyro_predictor"):
        predictor.predict(mock_wildfire_image, cam_id="cam_a", fake_pred=fake)
    assert caplog.records == []


def test_verbose_false_does_not_mutate_logger_levels():
    """verbose=False must stay local to the instance, never touch a shared logger level."""
    before = logging.getLogger("pyro_predictor.vision").level
    Predictor(nb_consecutive_frames=2, verbose=False)
    assert logging.getLogger("pyro_predictor.vision").level == before


def test_predictor_frame_details_at_debug(mock_wildfire_image, caplog):
    """Per-frame details remain available when DEBUG is enabled."""
    predictor = Predictor(nb_consecutive_frames=2)
    with caplog.at_level(logging.DEBUG, logger="pyro_predictor"):
        predictor.predict(mock_wildfire_image, fake_pred=np.empty((0,)))
    assert any(r.levelno == logging.DEBUG for r in caplog.records)


def test_classifier_does_not_configure_root_logger(tmpdir_factory):
    """Importing/constructing the library must not install root handlers."""
    folder = str(tmpdir_factory.mktemp("cls_cache"))
    root_handlers = list(logging.root.handlers)
    Classifier(model_folder=folder, format="onnx", verbose=False)
    assert logging.root.handlers == root_handlers


def _scores(frames, nb=5, thresh=0.25):
    """Run _update_states on one list of (x1, y1, x2, y2, conf) boxes per frame, without a model."""
    predictor = Predictor.__new__(Predictor)
    predictor.nb_consecutive_frames, predictor.conf_thresh = nb, thresh
    predictor._states = {"c": {"ongoing": False, "last_predictions": deque(maxlen=30)}}
    return [predictor._update_states(None, np.array(f, dtype=float).reshape(-1, 5), "c") for f in frames]


SMALL = [[x, 0.4, x + 0.05, 0.45, 0.2] for x in (0.05, 0.3, 0.55, 0.8)]


def test_wide_box_does_not_group_unrelated_small_boxes():
    """A wide box touching small boxes seen at different places does not add them up into an alert."""
    assert _scores([[b] for b in SMALL] + [[]])[-1] == 0
    assert _scores([[b] for b in SMALL] + [[[0.0, 0.3, 0.95, 0.6, 0.5]]])[-1] == 0


def test_growing_plume_still_groups():
    """A plume whose box grows over the window is still one candidate."""
    frames = [[[0.5, 0.5 - h, 0.5 + h, 0.5, 0.4]] for h in (0.02, 0.025, 0.03, 0.04, 0.05)]
    assert _scores(frames)[-1] > 0.25


def test_nms_keeps_small_box_inside_wide_one():
    """A new small fire next to a large, more confident detection is not suppressed."""
    boxes = np.array([[0.4, 0.4, 0.45, 0.45, 0.3], [0.0, 0.3, 0.95, 0.6, 0.6]])
    assert len(nms(boxes)) == 2
