import io
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import requests
from PIL import Image
from pyro_camera_api_client.client import PyroCameraAPIClient

from pyroengine.core import SystemController
from pyroengine.engine import MAX_NATIVE_CROP_BYTES, Engine

CAM_ID = "169.254.7.3_3"
TS = "2026-07-21T12:00:00.000000+00:00"


@pytest.mark.parametrize(
    ("bbox", "window"),
    [
        ([0.5, 0.5, 0.51, 0.51], (1299, 731, 2579, 1451)),  # small box: 1280x720 centered on it
        ([0.0, 0.0, 0.01, 0.01], (0, 0, 1280, 720)),  # shifted back inside the frame
        ([0.99, 0.99, 1.0, 1.0], (2560, 1440, 3840, 2160)),
        ([0.25, 0.4, 0.75, 0.6], (960, 540, 2880, 1620)),  # 1920 px wide: grows to 1920x1080, still 16:9
        ([0.0, 0.0, 1.0, 1.0], (0, 0, 3840, 2160)),  # no larger than the frame
    ],
)
def test_native_window(bbox, window):
    assert Engine._native_window(bbox, 3840, 2160) == window


def make_engine(tmp_path, reader):
    engine = Engine(cache_folder=str(tmp_path), frame_size=(720, 1280))
    engine.native_crop_reader = reader
    engine._frame_refs[CAM_ID, TS] = ("frame-1", 3840, 2160)
    return engine


def test_one_native_crop_per_box_with_its_window(tmp_path):
    reader = MagicMock(side_effect=lambda _cam, _frame, box, _width: f"{box}".encode())
    engine = make_engine(tmp_path, reader)
    near = [0.5, 0.5, 0.51, 0.51, 0.9]
    far = [0.1, 0.1, 0.12, 0.12, 0.8]

    crops, windows = engine._read_native_crops(CAM_ID, CAM_ID, TS, [near, far, near])

    assert crops == [b"(1299, 731, 2579, 1451)", b"(0, 0, 1280, 720)", b"(1299, 731, 2579, 1451)"]
    np.testing.assert_allclose(windows[0], (1299 / 3840, 731 / 2160, 2579 / 3840, 1451 / 2160))
    assert windows[1] == (0, 0, 1280 / 3840, 720 / 2160)
    # Boxes sharing a region read it once
    assert reader.call_count == 2
    reader.assert_any_call(CAM_ID, "frame-1", (0, 0, 1280, 720), 1280)


@pytest.mark.parametrize("crop", [None, b"x" * (MAX_NATIVE_CROP_BYTES + 1)])
def test_no_native_crop_when_one_is_missing_or_too_large(tmp_path, crop):
    answers = iter([b"ok", crop])
    engine = make_engine(tmp_path, lambda *_args: next(answers))
    boxes = [[0.5, 0.5, 0.51, 0.51, 0.9], [0.1, 0.1, 0.12, 0.12, 0.8]]
    assert engine._read_native_crops(CAM_ID, CAM_ID, TS, boxes) is None


def test_no_native_crop_without_reader_frame_ref_or_box(tmp_path):
    engine = make_engine(tmp_path, MagicMock(return_value=b"ok"))
    assert engine._read_native_crops(CAM_ID, CAM_ID, "another capture", [[0.5, 0.5, 0.51, 0.51, 0.9]]) is None
    assert engine._read_native_crops(CAM_ID, CAM_ID, TS, []) is None
    engine.native_crop_reader = None
    assert engine._read_native_crops(CAM_ID, CAM_ID, TS, [[0.5, 0.5, 0.51, 0.51, 0.9]]) is None


def test_predict_remembers_the_frame_only_when_it_is_larger_than_the_upload(tmp_path):
    engine = Engine(cache_folder=str(tmp_path), frame_size=(720, 1280))
    engine.predict(Image.new("RGB", (3840, 2160)), CAM_ID, frame_id="off")  # no reader: nothing kept
    engine.native_crop_reader = MagicMock()
    engine.predict(Image.new("RGB", (3840, 2160)), CAM_ID, frame_id="4k")
    engine.predict(Image.new("RGB", (1280, 720)), CAM_ID, frame_id="hd")
    engine.predict(Image.new("RGB", (3840, 2160)), CAM_ID)
    assert list(engine._frame_refs.values()) == [("4k", 3840, 2160)]
    ((cam_key, ts),) = engine._frame_refs
    assert cam_key == CAM_ID
    assert ts in [entry[3] for entry in engine._states[CAM_ID]["last_predictions"]]


def test_alert_is_sent_with_its_native_crops(tmp_path):
    engine = make_engine(tmp_path, MagicMock(return_value=b"native"))
    engine.cam_creds = {CAM_ID: ("dummy_token", 3)}
    api_client = MagicMock()
    api_client.create_detection.return_value = MagicMock(status_code=201)
    engine.api_client = {"169.254.7.3": api_client}
    buf = io.BytesIO()
    Image.new("RGB", (1280, 720)).save(buf, format="JPEG")
    box = [0.5, 0.5, 0.51, 0.51, 0.9]
    # One frame with a box, one staged after its capture left the frame store
    frames = [(None, np.array([box]), [box], ts, False, buf.getvalue()) for ts in (TS, "expired")]

    engine._stage_frames(CAM_ID, CAM_ID, frames)
    engine._process_alerts()

    sent, expired = (call.kwargs for call in api_client.create_detection.call_args_list)
    assert sent["native_crops"] == [b"native"]
    assert sent["native_crop_windows"] == [(1299 / 3840, 731 / 2160, 2579 / 3840, 1451 / 2160)]
    assert expired["native_crops"] is None
    assert expired["native_crop_windows"] is None


@patch("pyroengine.core.PyroCameraAPIClient")
def test_controller_reads_native_crops_from_the_camera_api(client_class, monkeypatch):
    monkeypatch.setattr("pyroengine.core.time.sleep", lambda *_args, **_kwargs: None)
    camera_api = client_class.return_value
    engine = MagicMock()
    engine.native_crop_reader = None

    SystemController(engine, {}, "http://fake.url")
    assert engine.native_crop_reader is None

    SystemController(engine, {}, "http://fake.url", native_crops=True)
    camera_api.get_frame_crop.return_value = b"jpeg"
    assert engine.native_crop_reader("192.168.1.1_2", "f1", (0, 0, 1280, 720), 1280) == b"jpeg"
    camera_api.get_frame_crop.assert_called_with("192.168.1.1", 2, "f1", (0, 0, 1280, 720), width=1280)
    engine.native_crop_reader("192.168.1.1", "f1", (0, 0, 1280, 720), 1280)  # static camera
    camera_api.get_frame_crop.assert_called_with("192.168.1.1", -1, "f1", (0, 0, 1280, 720), width=1280)
    camera_api.get_frame_crop.side_effect = requests.HTTPError("404")
    assert engine.native_crop_reader("192.168.1.1_2", "gone", (0, 0, 1280, 720), 1280) is None


def test_client_exposes_the_frame_id_and_reads_a_crop():
    buf = io.BytesIO()
    Image.new("RGB", (64, 36)).save(buf, format="JPEG")
    response = MagicMock(status_code=200, content=buf.getvalue(), headers={"X-Frame-Id": "f1"})
    client = PyroCameraAPIClient("http://fake.url")
    with patch("pyro_camera_api_client.client.requests.request", return_value=response) as request:
        assert client.get_latest_image("192.168.1.1", 2).info["frame_id"] == "f1"
        assert client.get_frame_crop("192.168.1.1", 2, "f1", (0, 0, 1280, 720), width=1280) == buf.getvalue()
    assert request.call_args.kwargs["url"] == "http://fake.url/cameras/frame"
    assert request.call_args.kwargs["params"] == {
        "camera_ip": "192.168.1.1",
        "pose": 2,
        "frame_id": "f1",
        "crop": "0,0,1280,720",
        "width": 1280,
    }
