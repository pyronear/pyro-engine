import io
import os
import shutil
import tempfile
import time
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import onnx
import pytest
from dotenv import load_dotenv
from PIL import Image
from pyroclient.exceptions import HTTPRequestError
from requests.exceptions import ChunkedEncodingError, InvalidHeader, MissingSchema, ReadTimeout, RequestException
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.models import Response

from pyroengine.engine import CONTEXT_MAX_SIDE, ContextCrop, Engine


def test_engine_offline(tmpdir_factory, mock_wildfire_image, mock_forest_image):
    # Cache
    folder = str(tmpdir_factory.mktemp("engine_cache"))

    engine = Engine(cache_folder=folder)

    # Cache saving
    ts = datetime.now().isoformat()
    engine._stage_alert(mock_wildfire_image, 0, datetime.now().isoformat(), bboxes="dummy")
    assert len(engine._alerts) == 1
    assert engine._alerts[0]["ts"] < datetime.now().isoformat()
    assert ts < engine._alerts[0]["ts"]
    assert engine._alerts[0]["media_id"] is None
    assert engine._alerts[0]["alert_id"] is None

    # inference, with the production threshold (src/run.py --thresh) so the test does not
    # depend on the exact score of the current model weights
    engine = Engine(nb_consecutive_frames=4, conf_thresh=0.25, cache_folder=folder, save_captured_frames=True)
    out = engine.predict(mock_forest_image)
    assert isinstance(out, float)
    assert 0 <= out <= 1
    assert len(engine._states["-1"]["last_predictions"]) == 1
    assert engine._states["-1"]["ongoing"] is False
    # No raw preds on the forest image: nothing is kept in RAM for that frame
    assert engine._states["-1"]["last_predictions"][0][0] is None
    assert engine._states["-1"]["last_predictions"][0][1].shape[0] == 0
    assert engine._states["-1"]["last_predictions"][0][1].shape[1] == 5
    assert engine._states["-1"]["last_predictions"][0][3] < datetime.now().isoformat()
    assert engine._states["-1"]["last_predictions"][0][4] is False

    out = engine.predict(mock_wildfire_image)
    assert isinstance(out, float)
    assert 0 <= out <= 1
    assert len(engine._states["-1"]["last_predictions"]) == 2
    assert engine._states["-1"]["ongoing"] is False
    assert engine._states["-1"]["last_predictions"][0][0] is None
    # Wildfire frame has raw preds: a compact context crop is kept instead of the full frame
    assert isinstance(engine._states["-1"]["last_predictions"][1][0], ContextCrop)
    assert engine._states["-1"]["last_predictions"][1][1].shape[0] > 0
    assert engine._states["-1"]["last_predictions"][1][1].shape[1] == 5
    assert engine._states["-1"]["last_predictions"][1][3] < datetime.now().isoformat()
    assert engine._states["-1"]["last_predictions"][1][4] is False

    out = engine.predict(mock_wildfire_image)
    assert isinstance(out, float)
    assert 0 <= out <= 1
    assert len(engine._states["-1"]["last_predictions"]) == 3
    assert engine._states["-1"]["ongoing"]
    assert engine._states["-1"]["last_predictions"][0][0] is None
    assert isinstance(engine._states["-1"]["last_predictions"][2][0], ContextCrop)
    assert engine._states["-1"]["last_predictions"][2][1].shape[0] > 0
    assert engine._states["-1"]["last_predictions"][2][1].shape[1] == 5
    assert engine._states["-1"]["last_predictions"][2][3] < datetime.now().isoformat()
    assert engine._states["-1"]["last_predictions"][2][4] is False

    out = engine.predict(mock_wildfire_image)
    assert isinstance(out, float)
    assert 0 <= out <= 1
    assert len(engine._states["-1"]["last_predictions"]) == 4
    assert engine._states["-1"]["ongoing"]
    assert engine._states["-1"]["last_predictions"][0][0] is None
    assert isinstance(engine._states["-1"]["last_predictions"][-1][0], ContextCrop)
    assert engine._states["-1"]["last_predictions"][-1][1].shape[0] > 0
    assert engine._states["-1"]["last_predictions"][-1][1].shape[1] == 5
    assert len(engine._states["-1"]["last_predictions"][-1][2][0]) == 5
    assert engine._states["-1"]["last_predictions"][-1][3] < datetime.now().isoformat()
    assert engine._states["-1"]["last_predictions"][-1][4] is False


def create_dummy_onnx_model(model_path):
    """Creates a small dummy ONNX model."""
    x = onnx.helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 2])
    y = onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 2])

    node = onnx.helper.make_node("Identity", inputs=["input"], outputs=["output"])
    graph = onnx.helper.make_graph([node], "dummy_model", [x], [y])

    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 10)])
    model.ir_version = 10

    onnx.save(model, model_path)


@pytest.fixture
def dummy_onnx_file():
    """Fixture to create a temporary ONNX file."""
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmpfile:
        create_dummy_onnx_model(tmpfile.name)
        yield tmpfile.name  # returns file path


def test_valid_model_path(dummy_onnx_file):
    """Tests Engine instanciation with a valid input model_path"""
    instance = Engine(model_path=dummy_onnx_file)
    assert instance.model.format == "onnx"


@pytest.fixture
def invalid_onnx_file():
    """Fixture to create a temporary invalid ONNX file."""
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmpfile:
        Path(tmpfile.name).write_bytes(b"Invalid content")
        yield tmpfile.name  # returns file path


def test_invalid_model_content(invalid_onnx_file):
    """Tests Engine instantiation with an invalid ONNX model content."""
    with pytest.raises(RuntimeError, match="Failed to load the ONNX model"):
        # Engine instantiation with an invalid model : Classifier instnaciation should raise an error
        Engine(model_path=invalid_onnx_file)


# mock_isfile is a mock of the os.path.isfile() function which allows to simulate file existence
@patch("os.path.isfile")
def test_nonexistent_model(mock_isfile):
    """Tests Engine instanciation with a non-existent input model_path"""
    mock_isfile.return_value = False  # Simulates file non-existence
    with pytest.raises(ValueError, match=r"Model file not found: .*"):
        Engine(model_path="nonexistent.onnx")


@patch("os.path.isfile", return_value=True)
@patch("pathlib.Path.is_file", return_value=True)
def test_invalid_extension(mock_path_is_file, mock_os_isfile):
    """Tests Engine instanciation with a file format different than .onnx"""
    with pytest.raises(
        ValueError,
        match=r"Input model_path should point to an ONNX export but currently is",
    ):
        Engine(model_path="model.ncnn")


def test_engine_online(tmpdir_factory, mock_wildfire_stream, mock_wildfire_image):
    # Cache
    folder = str(tmpdir_factory.mktemp("engine_cache"))
    # With API
    load_dotenv(Path(__file__).parent.parent.joinpath(".env").absolute())
    api_url = os.environ.get("API_URL")
    cam_creds = {"dummy_cam": (os.environ.get("API_TOKEN"), 66)}
    # Skip the API-related tests if the URL is not specified

    if api_url:
        engine = Engine(
            api_url=api_url,
            conf_thresh=0.01,
            cam_creds=cam_creds,
            nb_consecutive_frames=4,
            frame_saving_period=3,
            cache_folder=folder,
        )
        # Heartbeat
        start_ts = datetime.now(timezone.utc).isoformat()
        response = engine.heartbeat("dummy_cam")
        assert response.status_code // 100 == 2
        json_respone = response.json()
        time.sleep(0.1)
        ts = datetime.now(timezone.utc).isoformat()

        assert start_ts < json_respone["last_active_at"] < ts
        # Send an alert
        engine.predict(mock_wildfire_image, "dummy_cam")
        assert len(engine._states["dummy_cam"]["last_predictions"]) == 1
        assert len(engine._alerts) == 0
        assert engine._states["dummy_cam"]["ongoing"] is False

        engine.predict(mock_wildfire_image, "dummy_cam")
        assert len(engine._states["dummy_cam"]["last_predictions"]) == 2

        engine.predict(mock_wildfire_image, "dummy_cam")
        assert len(engine._states["dummy_cam"]["last_predictions"]) == 3

        assert engine._states["dummy_cam"]["ongoing"]
        # Check that a media and an alert have been registered
        engine._process_alerts()
        assert len(engine._alerts) == 0


@pytest.mark.parametrize(("save_detections_frames", "expected_backup_calls"), [(True, 1), (False, 0)])
def test_process_alerts_respects_save_detections_flag(tmp_path, save_detections_frames, expected_backup_calls):
    api_url = os.environ.get("API_URL")
    api_token = os.environ.get("API_TOKEN")

    if not api_url or not api_token:
        pytest.skip("API_URL and API_TOKEN must be set to run this test against the real API")

    cam_creds = {"dummy_cam": (api_token, 0)}
    engine = Engine(
        api_url=api_url,
        cache_folder=str(tmp_path),
        cam_creds=cam_creds,
        save_detections_frames=save_detections_frames,
    )

    # Provide a non-empty bbox list so the API accepts the payload
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="JPEG")
    engine._stage_alert(
        None,
        "dummy_cam",
        int(time.time()),
        bboxes=[(0.1, 0.1, 0.2, 0.2, 0.9)],
        jpeg_bytes=buf.getvalue(),
    )

    with patch.object(engine, "_local_backup") as mock_backup:
        engine._process_alerts()

    assert mock_backup.call_count == expected_backup_calls
    if len(engine._alerts) > 0:
        pytest.skip("Detection upload failed, alert left in cache")
    assert len(engine._alerts) == 0


def test_local_backup_folder(tmp_path):
    """Frames go to the backup folder, never recreate it when missing, and write errors do not raise."""
    backup = tmp_path / "usb" / "frames"
    engine = Engine(cache_folder=str(tmp_path), backup_folder=str(backup))

    # Missing root (unmounted key): nothing saved, nothing created
    engine._local_backup(None, "cam", is_alert=False, encoded_bytes=b"jpg")
    assert not backup.exists()

    # Then the folder is not probed again until the retry period ends (an automount probe can block 10 s)
    with patch.object(Path, "is_dir") as mock_is_dir:
        engine._local_backup(None, "cam", is_alert=False, encoded_bytes=b"jpg")
        assert mock_is_dir.call_count == 0

    # Root present after the retry period: frame saved under save/<day>/<cam_id>/
    backup.mkdir(parents=True)
    engine._backup_retry_at = 0.0
    engine._local_backup(None, "cam", is_alert=False, encoded_bytes=b"jpg")
    saved = list(backup.glob("save/*/cam/*.jpg"))
    assert len(saved) == 1
    assert saved[0].read_bytes() == b"jpg"

    # Cleanup runs at most once per hour, whatever the folder
    with patch.object(engine, "_clean_local_backup") as mock_clean:
        engine._local_backup(None, "cam", is_alert=False, encoded_bytes=b"jpg")
        engine._local_backup(None, "cam", is_alert=True, encoded_bytes=b"jpg")
        assert mock_clean.call_count == 0

    # PIL image without encoded bytes is saved as JPEG (other cam id: same-second names would collide)
    engine._local_backup(Image.new("RGB", (8, 8)), "cam2", is_alert=False)
    (pil_saved,) = backup.glob("save/*/cam2/*.jpg")
    assert Image.open(pil_saved).format == "JPEG"

    # Dying key: write error is logged, not raised, and no truncated jpg is left behind
    with patch.object(Path, "replace", side_effect=OSError("I/O error")):
        engine._local_backup(None, "cam3", is_alert=False, encoded_bytes=b"jpg")
    assert not list(backup.glob("save/*/cam3/*.jpg"))
    engine._backup_retry_at = 0.0
    with patch.object(Path, "is_dir", side_effect=OSError("I/O error")):
        engine._local_backup(None, "cam", is_alert=False, encoded_bytes=b"jpg")
    engine._backup_retry_at = 0.0

    # A failed cleanup is retried after the retry period instead of being throttled for an hour
    engine._last_backup_clean = -3600.0
    with patch.object(engine, "_clean_local_backup", side_effect=[OSError("I/O error"), None]) as mock_clean:
        engine._local_backup(None, "cam", is_alert=False, encoded_bytes=b"jpg")
        engine._backup_retry_at = 0.0
        engine._local_backup(None, "cam", is_alert=False, encoded_bytes=b"jpg")
        assert mock_clean.call_count == 2


def test_clean_local_backup_total_cap(tmp_path):
    """Oldest save/ days go first, then alerts/, until the disk is under the cap and 10% free."""
    backup = tmp_path / "frames"
    engine = Engine(cache_folder=str(tmp_path), backup_folder=str(backup), backup_size=3)
    for folder, day in (("save", "20240101"), ("save", "20240102"), ("alerts", "20240101")):
        f = backup / folder / day / "cam" / "a.jpg"
        f.parent.mkdir(parents=True)
        f.write_bytes(b"\0" * 2 * 1024**2)

    def fake_usage(path, total=100 * 1024**2):
        used = sum(f.stat().st_size for f in backup.rglob("*") if f.is_file())
        return shutil._ntuple_diskusage(total, used, total - used)

    # 6 MB used > 3 MB cap: both save days dropped, 2 MB left; alerts untouched
    with patch("pyroengine.engine.shutil.disk_usage", fake_usage):
        engine._clean_local_backup()
    assert list((backup / "save").iterdir()) == []
    assert (backup / "alerts" / "20240101" / "cam" / "a.jpg").exists()

    # Under the cap but under 10% free (2 MB used on a 2.2 MB disk): alerts go too
    with patch("pyroengine.engine.shutil.disk_usage", partial(fake_usage, total=int(2.2 * 1024**2))):
        engine._clean_local_backup()
    assert list((backup / "alerts").iterdir()) == []


def test_build_context_crop(tmp_path):
    """_build_context_crop keeps a compact JPEG region covering all raw preds, or None without preds."""
    engine = Engine(cache_folder=str(tmp_path))
    frame = Image.new("RGB", (2560, 1440))

    assert engine._build_context_crop(frame, np.empty((0, 5))) is None

    preds = np.array([[0.4, 0.4, 0.45, 0.45, 0.8]])
    context = engine._build_context_crop(frame, preds)
    assert isinstance(context, ContextCrop)
    assert (context.full_w, context.full_h) == (2560, 1440)
    region = Image.open(io.BytesIO(context.jpeg))
    # Small region kept at full resolution (no downscale): box size equals JPEG pixel size
    assert region.size == (context.right - context.left, context.bottom - context.top)
    # Field of view respects the 1024px floor and contains the pred area
    assert context.right - context.left >= 1024
    assert context.left <= 0.4 * 2560
    assert context.right >= 0.45 * 2560
    assert context.top <= 0.4 * 1440
    assert context.bottom >= 0.45 * 1440
    # The point of the change: the stored payload is much smaller than the decoded frame
    assert len(context.jpeg) < 2560 * 1440 * 3 / 10

    # Wide field of view: 3x the largest preds-union side, so the frozen crop box stays
    # inside it even when the bbox drifts. The detection crop box fits in full-frame coords.
    frame = Image.new("RGB", (3840, 2160))
    preds = np.array([[0.10, 0.45, 0.49, 0.50, 0.8]])  # ~1500x108 px
    context = engine._build_context_crop(frame, preds)
    crop_box = engine._compute_crop_box(preds.tolist(), 3840, 2160)
    assert context.right - context.left >= crop_box[2] - crop_box[0]
    assert context.bottom - context.top >= crop_box[3] - crop_box[1]

    # A large region is bounded by downscaling the pixels, not by narrowing the view:
    # the JPEG side is capped while the full-frame box stays wide.
    preds = np.array([[0.30, 0.30, 0.69, 0.69, 0.8]])  # ~1500x842 px square-ish, large
    context = engine._build_context_crop(frame, preds)
    region = Image.open(io.BytesIO(context.jpeg))
    assert max(region.size) <= CONTEXT_MAX_SIDE  # pixels capped
    assert region.size != (context.right - context.left, context.bottom - context.top)  # downscaled
    crop_box = engine._compute_crop_box(preds.tolist(), 3840, 2160)
    assert context.right - context.left >= crop_box[2] - crop_box[0]
    assert context.bottom - context.top >= crop_box[3] - crop_box[1]


def test_cluster_bboxes():
    """Overlapping bboxes merge (transitively); distant ones stay separate."""
    a = (0.10, 0.10, 0.20, 0.20, 0.9)
    b = (0.15, 0.15, 0.25, 0.25, 0.8)  # overlaps a
    c = (0.24, 0.24, 0.30, 0.30, 0.7)  # overlaps b only -> same cluster via transitivity
    d = (0.80, 0.80, 0.90, 0.90, 0.6)  # far away

    clusters = Engine._cluster_bboxes([a, d, b, c])

    assert len(clusters) == 2
    sizes = sorted(len(members) for members in clusters)
    assert sizes == [1, 3]


def test_event_crop_boxes_frozen(tmp_path):
    """The crop box assigned to a jittering bbox stays identical across frames of one event."""
    engine = Engine(cache_folder=str(tmp_path))
    cam_key = "dummy_cam"
    engine._states[cam_key] = engine._new_state()
    full_w, full_h = 3840, 2160

    bbox_t0 = [0.40, 0.40, 0.45, 0.45, 0.8]
    engine._update_event_crop_boxes(cam_key, [bbox_t0], full_w, full_h)
    assert len(engine._states[cam_key]["event_crop_boxes"]) == 1
    box_t0 = engine._assign_crop_boxes([bbox_t0], cam_key, full_w, full_h)[0]

    # Slightly moved bbox on the next frame: same frozen box, no new one
    bbox_t1 = [0.41, 0.39, 0.46, 0.44, 0.7]
    engine._update_event_crop_boxes(cam_key, [bbox_t0, bbox_t1], full_w, full_h)
    box_t1 = engine._assign_crop_boxes([bbox_t1], cam_key, full_w, full_h)[0]
    assert box_t1 == box_t0
    assert len(engine._states[cam_key]["event_crop_boxes"]) == 1

    # A second detection far away gets its own frozen box, the first one is untouched
    bbox_far = [0.80, 0.80, 0.85, 0.85, 0.6]
    engine._update_event_crop_boxes(cam_key, [bbox_t1, bbox_far], full_w, full_h)
    assert len(engine._states[cam_key]["event_crop_boxes"]) == 2
    boxes = engine._assign_crop_boxes([bbox_t1, bbox_far], cam_key, full_w, full_h)
    assert boxes[0] == box_t0
    assert boxes[1] != box_t0

    # A plume that outgrew its frozen box re-anchors on a new, larger box
    bbox_grown = [0.35, 0.35, 0.50, 0.50, 0.9]
    engine._update_event_crop_boxes(cam_key, [bbox_grown, bbox_far], full_w, full_h)
    assert len(engine._states[cam_key]["event_crop_boxes"]) == 3
    box_grown = engine._assign_crop_boxes([bbox_grown], cam_key, full_w, full_h)[0]
    assert box_grown != box_t0
    assert box_grown[2] - box_grown[0] > box_t0[2] - box_t0[0]


def test_assign_crop_boxes_rejects_grazing_box(tmp_path):
    """A bbox that only grazes an existing frozen box is given a fresh box, not cropped on the old one."""
    engine = Engine(cache_folder=str(tmp_path))
    cam_key = "dummy_cam"
    engine._states[cam_key] = engine._new_state()
    full_w, full_h = 3840, 2160

    bbox = [0.40, 0.40, 0.45, 0.45, 0.8]
    engine._update_event_crop_boxes(cam_key, [bbox], full_w, full_h)
    box = engine._states[cam_key]["event_crop_boxes"][0]

    # A drifted bbox whose corner just touches `box`: < MIN_BBOX_COVERAGE, so it must not reuse it
    drifted = [0.452, 0.452, 0.502, 0.502, 0.5]
    assigned = engine._assign_crop_boxes([drifted], cam_key, full_w, full_h)[0]
    assert assigned != box
    assert engine._bbox_coverage(drifted, assigned, full_w, full_h) >= 0.8


def test_event_crop_boxes_bounded_for_oversized_cluster(tmp_path):
    """An oversized cluster (uncoverable by a square crop) does not grow event_crop_boxes forever."""
    engine = Engine(cache_folder=str(tmp_path))
    cam_key = "dummy_cam"
    engine._states[cam_key] = engine._new_state()
    full_w, full_h = 3840, 2160

    # Very wide bbox: the square crop is capped to img height, so it cannot cover 80% of the width.
    wide = [0.05, 0.48, 0.95, 0.52, 0.8]
    for _ in range(10):
        engine._update_event_crop_boxes(cam_key, [wide], full_w, full_h)
        engine._assign_crop_boxes([wide], cam_key, full_w, full_h)
    assert len(engine._states[cam_key]["event_crop_boxes"]) <= 2


def test_no_detection_frame_keeps_crop_via_frozen_box(tmp_path):
    """A frame with no detection during an alert still yields a crop at the known fire location."""
    engine = Engine(cache_folder=str(tmp_path))
    cam_key = "169.254.7.3_3"
    engine._states[cam_key] = engine._new_state()
    full_w, full_h = 1280, 720

    # An earlier frame detected a fire and froze a crop box there.
    bbox = [0.45, 0.45, 0.55, 0.55, 0.8]
    engine._update_event_crop_boxes(cam_key, [bbox], full_w, full_h)
    boxes = engine._states[cam_key]["event_crop_boxes"]
    assert boxes

    # Current frame has no detection: a context crop is still built around the frozen box,
    # and the carried-forward bbox (conf 0) yields a real 224 crop, not a placeholder.
    frame = Image.new("RGB", (full_w, full_h))
    context = engine._build_context_crop(frame, np.empty((0, 5)), boxes)
    assert isinstance(context, ContextCrop)

    carried = [[bbox[0], bbox[1], bbox[2], bbox[3], 0.0]]
    crop_boxes = engine._assign_crop_boxes(carried, cam_key, full_w, full_h)
    crops = engine._encode_detection_crops(context, carried, crop_boxes)
    assert crops is not None
    assert len(crops) == 1
    assert Image.open(io.BytesIO(crops[0])).size == (224, 224)


def test_context_crop_covers_frozen_box_when_pred_elsewhere(tmp_path):
    """During an alert, a pred far from the fire still yields a context crop covering the frozen box."""
    engine = Engine(cache_folder=str(tmp_path))
    cam_key = "169.254.7.3_3"
    engine._states[cam_key] = engine._new_state()
    full_w, full_h = 1280, 720

    fire = [0.80, 0.80, 0.88, 0.88, 0.8]
    engine._update_event_crop_boxes(cam_key, [fire], full_w, full_h)
    frozen = engine._states[cam_key]["event_crop_boxes"]
    fire_box = frozen[0]

    # This frame's only raw prediction is in the opposite corner, away from the fire.
    far_pred = np.array([[0.05, 0.05, 0.10, 0.10, 0.6]])
    frame = Image.new("RGB", (full_w, full_h))
    context = engine._build_context_crop(frame, far_pred, frozen)

    # The stored region must still fully contain the frozen fire box, so a carried-forward crop
    # there is cut from the right place instead of being clipped to the far prediction.
    assert context.left <= fire_box[0]
    assert context.top <= fire_box[1]
    assert context.right >= fire_box[2]
    assert context.bottom >= fire_box[3]


def test_end_event_clears_staged_bboxes_only(tmp_path):
    """Ending an event drops frozen boxes and staged bboxes, but keeps unstaged lead-up frames."""
    engine = Engine(cache_folder=str(tmp_path))
    cam_key = "169.254.7.3_3"
    engine._states[cam_key] = engine._new_state()
    state = engine._states[cam_key]
    state["event_crop_boxes"] = [(10, 10, 50, 50)]

    staged = (None, np.empty((0, 5)), [[0.8, 0.8, 0.9, 0.9, 0.7]], "t1", True, b"x")
    lead_up = (None, np.empty((0, 5)), [[0.1, 0.1, 0.2, 0.2, 0.6]], "t2", False, b"y")
    state["last_predictions"].append(staged)
    state["last_predictions"].append(lead_up)

    engine._end_event(cam_key)

    assert state["event_crop_boxes"] == []
    # Staged frame from the ended event: bbox cleared so it cannot seed the next event's carry-forward
    assert state["last_predictions"][0][2] == []
    # Unstaged lead-up frame: untouched
    assert state["last_predictions"][1][2] == [[0.1, 0.1, 0.2, 0.2, 0.6]]


def test_encode_detection_crops_one_per_bbox(tmp_path):
    """_encode_detection_crops returns one 224x224 JPEG per bbox, aligned by index."""
    engine = Engine(cache_folder=str(tmp_path))

    frame = Image.new("RGB", (1280, 720))
    # Paint the first bbox region red so the two crops have distinct content
    frame.paste((255, 0, 0), (0, 0, 250, 250))
    bboxes = [
        (0.05, 0.05, 0.15, 0.15, 0.9),
        (0.8, 0.7, 0.95, 0.9, 0.5),
    ]
    context = engine._build_context_crop(frame, np.array([list(b) for b in bboxes]))
    crop_boxes = [engine._compute_crop_box([b], 1280, 720) for b in bboxes]

    crops = engine._encode_detection_crops(context, bboxes, crop_boxes)

    assert crops is not None
    assert len(crops) == len(bboxes)
    for crop_bytes in crops:
        crop = Image.open(io.BytesIO(crop_bytes))
        assert crop.format == "JPEG"
        assert crop.size == (224, 224)
    # Distant bboxes must yield different crops, not one shared global crop
    assert crops[0] != crops[1]

    # First crop covers the red-painted region
    first = Image.open(io.BytesIO(crops[0])).convert("RGB")
    r, g, b = first.getpixel((112, 112))
    assert r > 150
    assert g < 100
    assert b < 100

    assert engine._encode_detection_crops(context, [], None) is None
    assert engine._encode_detection_crops(None, bboxes, crop_boxes) is None


def _build_engine_with_fake_client(tmp_path):
    cam_id = "169.254.7.3_3"
    engine = Engine(cache_folder=str(tmp_path))
    engine.cam_creds = {cam_id: ("dummy_token", 3)}
    fake_client = MagicMock()
    fake_client.create_detection.return_value = MagicMock(status_code=201)
    engine.api_client = {"169.254.7.3": fake_client}
    return engine, fake_client, cam_id


def test_process_alerts_sends_one_crop_per_bbox(tmp_path):
    engine, fake_client, cam_id = _build_engine_with_fake_client(tmp_path)
    frame = Image.new("RGB", (640, 480))
    bboxes = [(0.1, 0.1, 0.2, 0.2, 0.9), (0.5, 0.5, 0.7, 0.7, 0.6)]
    context = engine._build_context_crop(frame, np.array([list(b) for b in bboxes]))
    crop_boxes = [engine._compute_crop_box([b], 640, 480) for b in bboxes]
    buf = io.BytesIO()
    frame.save(buf, format="JPEG")
    ts = "2026-07-21T12:00:00.000000+00:00"
    engine._stage_alert(context, cam_id, ts, bboxes, jpeg_bytes=buf.getvalue(), crop_boxes=crop_boxes)

    engine._process_alerts()

    assert fake_client.create_detection.call_count == 1
    crops = fake_client.create_detection.call_args.kwargs["crops"]
    assert len(crops) == 2
    assert all(isinstance(c, bytes) for c in crops)
    assert fake_client.create_detection.call_args.kwargs["recorded_at"] == ts
    assert len(engine._alerts) == 0


def test_process_alerts_empty_bboxes_uploaded_as_is(tmp_path):
    """A frame with no detection is uploaded with an empty bbox list and no crop."""
    engine, fake_client, cam_id = _build_engine_with_fake_client(tmp_path)
    buf = io.BytesIO()
    Image.new("RGB", (640, 480)).save(buf, format="JPEG")
    engine._stage_alert(None, cam_id, "2026-07-21T12:00:00.000000+00:00", bboxes=[], jpeg_bytes=buf.getvalue())

    engine._process_alerts()

    assert fake_client.create_detection.call_count == 1
    assert fake_client.create_detection.call_args.args[1] == []
    assert fake_client.create_detection.call_args.kwargs["crops"] is None
    assert len(engine._alerts) == 0


def _stage_dummy_alert(engine, cam_id, ts="2026-07-21T12:00:00.000000+00:00"):
    buf = io.BytesIO()
    Image.new("RGB", (640, 480)).save(buf, format="JPEG")
    engine._stage_alert(None, cam_id, ts, bboxes=[], jpeg_bytes=buf.getvalue())


def test_process_alerts_no_content_response_clears_alert(tmp_path):
    """204 (frame with no detection extending no sequence) has no body and must not block."""
    engine, fake_client, cam_id = _build_engine_with_fake_client(tmp_path)
    fake_client.create_detection.return_value = MagicMock(status_code=204)
    _stage_dummy_alert(engine, cam_id)

    engine._process_alerts()

    assert len(engine._alerts) == 0


def test_process_alerts_drops_alert_on_rejection(tmp_path):
    """A rejected alert is dropped so the alerts queued behind it still get uploaded."""
    engine, fake_client, cam_id = _build_engine_with_fake_client(tmp_path)
    fake_client.create_detection.return_value = MagicMock(status_code=422, text="invalid bbox")
    _stage_dummy_alert(engine, cam_id)
    _stage_dummy_alert(engine, cam_id, "2026-07-21T12:00:01.000000+00:00")

    engine._process_alerts()

    assert fake_client.create_detection.call_count == 2
    assert len(engine._alerts) == 0


def test_process_alerts_drops_alert_on_client_side_value_error(tmp_path):
    """A payload the client refuses to serialize can never be uploaded, so it is dropped."""
    engine, fake_client, cam_id = _build_engine_with_fake_client(tmp_path)
    fake_client.create_detection.side_effect = ValueError("coordinates are expected to be relative")
    _stage_dummy_alert(engine, cam_id)

    engine._process_alerts()

    assert len(engine._alerts) == 0


def test_process_alerts_keeps_alert_on_success_without_detection_id(tmp_path):
    """A 2xx whose body carries no detection id means nothing was stored: keep the alert."""
    engine, fake_client, cam_id = _build_engine_with_fake_client(tmp_path)
    fake_client.create_detection.return_value = MagicMock(
        status_code=200, text="<html>proxy</html>", json=MagicMock(side_effect=ValueError)
    )
    _stage_dummy_alert(engine, cam_id)

    engine._process_alerts()

    assert len(engine._alerts) == 1


@pytest.mark.parametrize("status_code", [503, 429])
def test_process_alerts_keeps_alert_on_retryable_error(tmp_path, status_code):
    """Retryable statuses keep the alert cached and stop the loop until the next pass."""
    engine, fake_client, cam_id = _build_engine_with_fake_client(tmp_path)
    fake_client.create_detection.return_value = MagicMock(status_code=status_code, text="try later")
    _stage_dummy_alert(engine, cam_id)

    engine._process_alerts()

    assert len(engine._alerts) == 1


def _http_response(status_code, body):
    """A real response: a MagicMock would not fail to decode a body that is not JSON."""
    response = Response()
    response.status_code = status_code
    response._content = body
    return response


@pytest.mark.parametrize("body", [b"404 page not found\n", b"", b"null", b"{}"])
def test_process_alerts_keeps_alerts_when_the_proxy_answers_404(tmp_path, body):
    """While the API container restarts, the proxy in front of it answers 404 itself: the alerts must wait."""
    engine, fake_client, cam_id = _build_engine_with_fake_client(tmp_path)
    _stage_dummy_alert(engine, cam_id)
    _stage_dummy_alert(engine, cam_id, "2026-07-21T12:00:01.000000+00:00")

    fake_client.create_detection.return_value = _http_response(404, body)
    engine._process_alerts()
    assert fake_client.create_detection.call_count == 1
    assert len(engine._alerts) == 2

    fake_client.create_detection.return_value = _http_response(201, b'{"id": 1}')
    engine._process_alerts()
    assert fake_client.create_detection.call_count == 3
    assert len(engine._alerts) == 0


def test_process_alerts_drops_alert_when_the_api_answers_404(tmp_path):
    """A 404 written by the API (deleted pose) is final and must not block the alerts behind it."""
    engine, fake_client, cam_id = _build_engine_with_fake_client(tmp_path)
    fake_client.create_detection.side_effect = [
        _http_response(404, b'{"detail": "Table Pose has no corresponding entry."}'),
        _http_response(201, b'{"id": 1}'),
    ]
    _stage_dummy_alert(engine, cam_id)
    _stage_dummy_alert(engine, cam_id, "2026-07-21T12:00:01.000000+00:00")

    engine._process_alerts()

    assert fake_client.create_detection.call_count == 2
    assert len(engine._alerts) == 0


def test_heartbeat_once_per_camera_per_period(tmp_path, mock_forest_image):
    """Poses of one camera share a heartbeat; cameras are throttled independently."""
    cam_creds = {"10.0.0.1_0": ("tok", 0), "10.0.0.1_1": ("tok", 1), "10.0.0.2_0": ("tok", 0)}
    fake_client = MagicMock()
    fake_client.update_last_image.return_value = MagicMock(text="ok")
    fake_client.list_pose_masks.return_value = MagicMock(raise_for_status=MagicMock(), json=MagicMock(return_value=[]))
    clock = [1000.0]

    with (
        patch("pyroengine.engine.client.Client", return_value=fake_client),
        patch("time.monotonic", side_effect=lambda: clock[0]),
    ):
        engine = Engine(api_url="http://stub", cache_folder=str(tmp_path), cam_creds=cam_creds, heartbeat_period=60)

        for cam_id in cam_creds:
            engine.predict(mock_forest_image, cam_id)
        assert fake_client.heartbeat.call_count == 2  # one per camera ip

        clock[0] += 30
        engine.predict(mock_forest_image, "10.0.0.1_0")
        assert fake_client.heartbeat.call_count == 2  # still within the period

        clock[0] += 31
        engine.predict(mock_forest_image, "10.0.0.1_1")
        assert fake_client.heartbeat.call_count == 3  # period elapsed for 10.0.0.1 only
        fake_client.heartbeat.assert_called_with(timeout=1)

        # A timed-out heartbeat is logged, never raised into the frame loop, and still throttled
        fake_client.heartbeat.side_effect = ReadTimeout("slow api")
        clock[0] += 61
        engine.predict(mock_forest_image, "10.0.0.2_0")
        assert fake_client.heartbeat.call_count == 4
        engine.predict(mock_forest_image, "10.0.0.2_0")
        assert fake_client.heartbeat.call_count == 4

        # A camera without an API client is skipped instead of raising KeyError
        clock[0] += 61
        engine.predict(mock_forest_image, "10.0.0.9_0")
        assert fake_client.heartbeat.call_count == 4


def _build_engine_with_pose_stub(tmp_path, init_clock):
    """Build an Engine with the api_client stubbed and datetime.now() pinned to init_clock."""
    cam_id = "169.254.7.3_3"
    cam_creds = {cam_id: ("dummy_token", 7)}

    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None) -> datetime:
            return init_clock if tz is None else init_clock.replace(tzinfo=tz)

    fake_client = MagicMock()
    fake_client.update_pose_image.return_value = MagicMock(text="ok")
    fake_client.update_last_image.return_value = MagicMock(text="ok")
    fake_client.list_pose_masks.return_value = MagicMock(
        raise_for_status=MagicMock(),
        json=MagicMock(return_value=[]),
    )
    fake_client.heartbeat.return_value = MagicMock()

    with (
        patch("pyroengine.engine.datetime", _FrozenDateTime),
        patch("pyroengine.engine.client.Client", return_value=fake_client),
    ):
        engine = Engine(api_url="http://stub", cache_folder=str(tmp_path), cam_creds=cam_creds)

    return engine, fake_client, cam_id


def _run_predict_at(engine, cam_id, image, run_clock):
    class _RunDateTime(datetime):
        @classmethod
        def now(cls, tz=None) -> datetime:
            return run_clock if tz is None else run_clock.replace(tzinfo=tz)

    with patch("pyroengine.engine.datetime", _RunDateTime):
        engine.predict(image, cam_id)


def test_pose_image_skipped_when_engine_starts_after_noon(tmp_path, mock_forest_image):
    init_clock = datetime(2026, 5, 1, 14, 0, 0)
    engine, fake_client, cam_id = _build_engine_with_pose_stub(tmp_path, init_clock)

    _run_predict_at(engine, cam_id, mock_forest_image, init_clock + timedelta(seconds=1))

    fake_client.update_pose_image.assert_not_called()


def test_pose_image_sent_at_noon_crossing(tmp_path, mock_forest_image):
    init_clock = datetime(2026, 5, 1, 11, 30, 0)
    engine, fake_client, cam_id = _build_engine_with_pose_stub(tmp_path, init_clock)

    # Before noon: no send.
    _run_predict_at(engine, cam_id, mock_forest_image, datetime(2026, 5, 1, 11, 59, 0))
    fake_client.update_pose_image.assert_not_called()

    # After noon: one send.
    _run_predict_at(engine, cam_id, mock_forest_image, datetime(2026, 5, 1, 12, 0, 5))
    assert fake_client.update_pose_image.call_count == 1

    # Same day, no resend.
    _run_predict_at(engine, cam_id, mock_forest_image, datetime(2026, 5, 1, 13, 0, 0))
    assert fake_client.update_pose_image.call_count == 1


def test_pose_image_sent_again_next_day(tmp_path, mock_forest_image):
    init_clock = datetime(2026, 5, 1, 9, 0, 0)
    engine, fake_client, cam_id = _build_engine_with_pose_stub(tmp_path, init_clock)

    _run_predict_at(engine, cam_id, mock_forest_image, datetime(2026, 5, 1, 12, 0, 5))
    assert fake_client.update_pose_image.call_count == 1

    # Next day at noon: another send.
    _run_predict_at(engine, cam_id, mock_forest_image, datetime(2026, 5, 2, 12, 0, 5))
    assert fake_client.update_pose_image.call_count == 2


def test_engine_occlusion(tmpdir_factory, mock_wildfire_stream, mock_wildfire_image):
    # Cache
    folder = str(tmpdir_factory.mktemp("engine_cache"))
    # With API
    load_dotenv(Path(__file__).parent.parent.joinpath(".env").absolute())
    api_url = os.environ.get("API_URL")
    # Use pose 356 which has an occlusion mask "(0.0,0.5,0.05,0.65)" covering the model's prediction area
    cam_creds = {"dummy_cam": (os.environ.get("API_TOKEN"), 356)}
    # Skip the API-related tests if the URL is not specified

    if api_url:
        engine = Engine(
            api_url=api_url,
            conf_thresh=0.01,
            cam_creds=cam_creds,
            nb_consecutive_frames=4,
            frame_saving_period=3,
            cache_folder=folder,
        )
        # Heartbeat
        start_ts = datetime.now(timezone.utc).isoformat()
        response = engine.heartbeat("dummy_cam")
        assert response.status_code // 100 == 2
        json_respone = response.json()
        time.sleep(0.1)
        ts = datetime.now(timezone.utc).isoformat()

        assert start_ts < json_respone["last_active_at"] < ts

        # First predict triggers the occlusion mask fetch from the API
        engine.predict(mock_wildfire_image, "dummy_cam")
        # Verify masks were fetched and parsed correctly
        assert "dummy_cam" in engine.occlusion_masks
        assert len(engine.occlusion_masks["dummy_cam"]) > 0

        assert len(engine._states["dummy_cam"]["last_predictions"]) == 1
        assert len(engine._alerts) == 0
        assert engine._states["dummy_cam"]["ongoing"] is False

        engine.predict(mock_wildfire_image, "dummy_cam")
        assert len(engine._states["dummy_cam"]["last_predictions"]) == 2

        engine.predict(mock_wildfire_image, "dummy_cam")
        assert len(engine._states["dummy_cam"]["last_predictions"]) == 3

        # Predictions are filtered by the occlusion mask, so no wildfire is detected
        assert engine._states["dummy_cam"]["ongoing"] is False


def test_process_alerts_sends_camera_shift(tmp_path):
    """The shift is measured once per alert frame and sent with it; None without a reference bank."""
    engine, fake_client, cam_id = _build_engine_with_fake_client(tmp_path)
    _stage_dummy_alert(engine, cam_id)
    engine._process_alerts()
    assert fake_client.create_detection.call_args.kwargs["shift"] is None

    bank = MagicMock(key="1-ref.jpg")
    bank.measure.return_value = (0.01, -0.002, 0.8)
    engine.shift_banks[cam_id] = bank
    _stage_dummy_alert(engine, cam_id)
    engine._process_alerts()
    assert fake_client.create_detection.call_args.kwargs["shift"] == (0.01, -0.002, 0.8, "1-ref.jpg")
    assert bank.measure.call_count == 1


def test_update_shift_bank_follows_the_reference_image(tmp_path, monkeypatch):
    monkeypatch.setattr("pyroengine.registration.skyline_top", lambda _img: 0.45)
    engine = Engine(cache_folder=str(tmp_path))
    buf = io.BytesIO()
    Image.new("RGB", (640, 360)).save(buf, format="JPEG")
    fetched = []

    def fake_get(url, timeout=None):
        fetched.append(url)
        return MagicMock(content=buf.getvalue())

    monkeypatch.setattr("pyroengine.engine.requests.get", fake_get)
    pose = {"id": 1, "reference_image": "a", "reference_image_url": "url-a"}
    engine._update_shift_bank("cam", pose)
    assert engine.shift_banks["cam"].key == "a"
    engine._update_shift_bank("cam", pose)
    assert fetched == ["url-a"]  # same image: the bank and its references are kept

    engine._update_shift_bank("cam", {"id": 1, "reference_image": "b", "reference_image_url": "url-b"})
    assert engine.shift_banks["cam"].key == "b"

    for no_reference in (None, {"id": 1, "reference_image": None, "reference_image_url": None}):
        engine._update_shift_bank("cam", no_reference)
        assert "cam" not in engine.shift_banks


def test_update_shift_bank_drops_the_old_bank_when_the_new_image_is_unavailable(tmp_path, monkeypatch):
    engine = Engine(cache_folder=str(tmp_path))
    engine.shift_banks["cam"] = MagicMock(key="a")

    def failing_get(url, timeout=None):
        raise RequestException("unreachable")

    monkeypatch.setattr("pyroengine.engine.requests.get", failing_get)
    engine._update_shift_bank("cam", {"id": 1, "reference_image": "b", "reference_image_url": "url-b"})
    assert "cam" not in engine.shift_banks


def test_predict_fetches_the_reference_image_only_with_camera_shift(tmp_path, mock_forest_image, monkeypatch):
    engine, fake_client, cam_id = _build_engine_with_pose_stub(tmp_path, datetime(2026, 5, 1, 9, 0, 0))
    fake_client.get_current_poses.return_value = MagicMock(
        raise_for_status=MagicMock(),
        json=MagicMock(return_value=[{"id": 7, "reference_image": "ref", "reference_image_url": "url-ref"}]),
    )
    updates = []
    monkeypatch.setattr(engine, "_update_shift_bank", lambda key, pose: updates.append((key, pose)))
    _run_predict_at(engine, cam_id, mock_forest_image, datetime(2026, 5, 1, 9, 0, 0))
    fake_client.get_current_poses.assert_not_called()

    engine.camera_shift = True
    engine._states[cam_id]["last_bbox_mask_fetch"] = None
    _run_predict_at(engine, cam_id, mock_forest_image, datetime(2026, 5, 1, 9, 0, 0))
    assert updates == [(cam_id, {"id": 7, "reference_image": "ref", "reference_image_url": "url-ref"})]


def test_measure_shift_clamps_a_rounded_score(tmp_path):
    engine = Engine(cache_folder=str(tmp_path))
    buf = io.BytesIO()
    Image.new("RGB", (64, 36)).save(buf, format="JPEG")
    engine.shift_banks["cam"] = MagicMock(
        key="1-ref.jpg", measure=MagicMock(return_value=(0.0, 0.0, 1.000000027762005))
    )
    assert engine._measure_shift("cam", buf.getvalue()) == (0.0, 0.0, 1.0, "1-ref.jpg")
    engine.shift_banks["cam"].measure.return_value = (1.5, 0.0, 0.9)
    assert engine._measure_shift("cam", buf.getvalue()) is None


def test_camera_shift_errors_never_stop_detection(tmp_path, mock_forest_image, monkeypatch):
    engine, _, cam_id = _build_engine_with_pose_stub(tmp_path, datetime(2026, 5, 1, 9, 0, 0))
    broken = MagicMock(
        refresh=MagicMock(side_effect=RuntimeError("bug")), measure=MagicMock(side_effect=RuntimeError("bug"))
    )
    engine.shift_banks[cam_id] = broken
    engine.cam_coords[cam_id.split("_")[0]] = (48.9, 2.4)
    _run_predict_at(engine, cam_id, mock_forest_image, datetime(2026, 5, 1, 9, 0, 0))
    broken.refresh.assert_called_once()
    buf = io.BytesIO()
    Image.new("RGB", (64, 36)).save(buf, format="JPEG")
    assert engine._measure_shift(cam_id, buf.getvalue()) is None

    def broken_bank(key, anchor):
        raise RuntimeError("bug")

    monkeypatch.setattr("pyroengine.engine.ReferenceBank", broken_bank)
    monkeypatch.setattr("pyroengine.engine.requests.get", lambda *_, **__: MagicMock(content=buf.getvalue()))
    engine._update_shift_bank(cam_id, {"id": 1, "reference_image": "b", "reference_image_url": "url-b"})
    assert cam_id not in engine.shift_banks


def test_heartbeat_keeps_the_camera_location_for_the_shift(tmp_path):
    engine = Engine(cache_folder=str(tmp_path), camera_shift=True)
    client_mock = MagicMock()
    client_mock.heartbeat.return_value = MagicMock(
        status_code=200, json=MagicMock(return_value={"lat": 48.9, "lon": 2.4})
    )
    engine.api_client["1.2.3.4"] = client_mock
    engine.maybe_heartbeat("1.2.3.4_0")
    assert engine.cam_coords["1.2.3.4"] == (48.9, 2.4)


@pytest.fixture
def api():
    """The alert API seen by the engine: `Client` is the class it instantiates, `clock[0]` its monotonic time."""
    api_client = MagicMock()
    api_client.list_pose_masks.return_value = MagicMock(json=MagicMock(return_value=[]))
    api_client.create_detection.return_value = MagicMock(status_code=201)
    clock = [1000.0]
    with (
        patch("pyroengine.engine.client.Client", return_value=api_client) as client_class,
        patch("pyroengine.engine.time", MagicMock(wraps=time, monotonic=lambda: clock[0])),
    ):
        yield MagicMock(Client=client_class, client=api_client, clock=clock)


def _build_two_camera_engine(tmp_path):
    cam_creds = {"10.0.0.1_0": ("tok1", 3), "10.0.0.2": ("tok2", 4)}
    engine = Engine(api_url="http://stub", cache_folder=str(tmp_path), cam_creds=cam_creds, nb_consecutive_frames=2)
    engine.model = MagicMock(return_value=np.array([[0.4, 0.4, 0.6, 0.6, 0.9]]))
    return engine


@pytest.mark.parametrize(
    "failure",
    [
        RequestsConnectionError("Failed to resolve 'api'"),
        ReadTimeout("slow api"),
        ChunkedEncodingError("answer cut short"),
        ValueError("unable to reach host http://stub"),
        HTTPRequestError(503, "starting"),
        HTTPRequestError(429, "too many logins"),
    ],
)
def test_engine_starts_without_api_and_sends_alerts_once_reached(tmp_path, mock_forest_image, api, failure):
    api.Client.side_effect = failure
    engine = _build_two_camera_engine(tmp_path)
    engine.save_detections_frames = True
    engine._local_backup = MagicMock()

    # Without the API, frames are analysed and the alerts wait in the cache
    for _ in range(3):
        engine.predict(mock_forest_image, "10.0.0.1_0")
    staged = len(engine._alerts)
    assert staged > 0
    engine._process_alerts()
    assert len(engine._alerts) == staged
    engine._local_backup.assert_not_called()  # saved once, when they are sent

    # The API is back, but it is only tried again after the delay
    api.Client.side_effect = None
    engine.connect_api()
    assert engine.api_client == {}
    api.clock[0] += 10
    engine.connect_api()
    assert set(engine.api_client) == {"10.0.0.1", "10.0.0.2"}
    engine._process_alerts()
    assert api.client.create_detection.call_count == engine._local_backup.call_count == staged
    assert len(engine._alerts) == 0

    # The events seen without the masks are over, and the next frame asks for the masks and sends the periodical image
    assert len(engine._states["10.0.0.1_0"]["last_predictions"]) == 0
    engine.predict(mock_forest_image, "10.0.0.1_0")
    api.client.update_last_image.assert_called_once()
    api.client.list_pose_masks.assert_called_once_with(3)

    # Every camera has its client: nothing left to try
    calls = api.Client.call_count
    api.clock[0] += 3600
    engine.connect_api()
    assert api.Client.call_count == calls


def test_api_retry_delay_doubles_up_to_one_minute(tmp_path, api):
    api.Client.side_effect = ReadTimeout("slow api")
    engine = _build_two_camera_engine(tmp_path)

    tries = []
    for second in range(1, 260):
        api.clock[0] = 1000.0 + second
        calls = api.Client.call_count
        engine.connect_api()
        if api.Client.call_count > calls:
            assert api.Client.call_count == calls + 1  # one camera is enough to know the API does not answer
            tries.append(second)
    assert tries == [10, 30, 70, 130, 190, 250]


def test_api_lost_between_two_cameras(tmp_path, api):
    api.Client.side_effect = [api.client, ReadTimeout("slow api")]
    engine = _build_two_camera_engine(tmp_path)
    assert set(engine.api_client) == {"10.0.0.1"}

    api.Client.reset_mock(side_effect=True)
    api.clock[0] += 10
    engine.connect_api()
    api.Client.assert_called_once_with("tok2", "http://stub")
    assert set(engine.api_client) == {"10.0.0.1", "10.0.0.2"}


@pytest.mark.parametrize(
    "error",
    [
        HTTPRequestError(401, "Invalid token"),
        HTTPRequestError(404, "No such camera"),
        MissingSchema("Invalid URL ''"),
        InvalidHeader("Invalid token"),
    ],
)
def test_wrong_credentials_stop_the_engine(tmp_path, api, error):
    api.Client.side_effect = error
    with pytest.raises(type(error)):
        _build_two_camera_engine(tmp_path)

    api.Client.side_effect = ReadTimeout("slow api")
    engine = _build_two_camera_engine(tmp_path)
    api.Client.side_effect = error
    api.clock[0] += 10
    with pytest.raises(type(error)):
        engine.connect_api()
