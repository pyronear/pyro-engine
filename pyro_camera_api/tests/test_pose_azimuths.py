# Copyright (C) 2022-2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.


import logging
from unittest.mock import MagicMock, patch

import pytest

from pyro_camera_api.camera.adapters.mock import MockCamera
from pyro_camera_api.camera.pose_azimuths import (
    MAX_INCOMPLETE_BACKOFF_S,
    RETRY_INTERVAL_S,
    azimuth_sync_loop,
    fetch_pose_azimuths,
    resolve_camera_azimuths,
)


def _response(json_body, status=200):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = json_body
    if status >= 400:
        resp.raise_for_status.side_effect = Exception(f"HTTP {status}")
    else:
        resp.raise_for_status.return_value = None
    return resp


API_POSES = [
    {"id": 277, "camera_id": 11, "azimuth": 10.0, "patrol_id": 0, "active": True},
    {"id": 156, "camera_id": 11, "azimuth": 75.5, "patrol_id": 1, "active": True},
    {"id": 281, "camera_id": 11, "azimuth": 140.0, "patrol_id": 2, "active": True},
    {"id": 999, "camera_id": 11, "azimuth": 200.0, "patrol_id": None, "active": True},
]


def test_fetch_pose_azimuths_maps_patrol_id():
    with patch("pyro_camera_api.camera.pose_azimuths.requests.get", return_value=_response(API_POSES)) as get:
        mapping = fetch_pose_azimuths("https://api.example.org", "tok")
    assert mapping == {0: 10.0, 1: 75.5, 2: 140.0}  # pose without patrol_id is skipped
    url = get.call_args[0][0]
    assert url == "https://api.example.org/api/v1/poses/"
    assert get.call_args.kwargs["headers"] == {"Authorization": "Bearer tok"}


def test_fetch_pose_azimuths_wraps_azimuth():
    poses = [{"id": 1, "azimuth": 360.0, "patrol_id": 0}]
    with patch("pyro_camera_api.camera.pose_azimuths.requests.get", return_value=_response(poses)):
        assert fetch_pose_azimuths("https://api.example.org", "tok") == {0: 0.0}


def test_fetch_pose_azimuths_raises_on_http_error():
    with (
        patch("pyro_camera_api.camera.pose_azimuths.requests.get", return_value=_response([], status=401)),
        pytest.raises(Exception, match="HTTP 401"),
    ):
        fetch_pose_azimuths("https://api.example.org", "bad-token")


def test_resolve_camera_azimuths_aligns_with_poses():
    cam = MockCamera(camera_id="mock", cam_type="ptz", cam_poses=[0, 2, 1])
    assert resolve_camera_azimuths(cam, {0: 10.0, 1: 75.5, 2: 140.0})
    assert cam.cam_azimuths == [10.0, 140.0, 75.5]
    # The pose sync now produces a value
    cam.move_camera("ToPos", idx=2)
    assert cam.get_azimuth() == 140.0


def test_resolve_camera_azimuths_rejects_partial_mapping():
    cam = MockCamera(camera_id="mock", cam_type="ptz", cam_poses=[0, 1, 5])
    assert not resolve_camera_azimuths(cam, {0: 10.0, 1: 75.5})
    assert cam.cam_azimuths == []


class _FakeClockStopFlag:
    def __init__(self, max_waits: int = 10) -> None:
        self.now = 0.0
        self.waits: list[float] = []
        self._max_waits = max_waits
        self._stopped = False

    def monotonic(self) -> float:
        return self.now

    def is_set(self) -> bool:
        return self._stopped

    def wait(self, timeout: float) -> bool:
        self.waits.append(timeout)
        self.now += timeout
        if len(self.waits) >= self._max_waits:
            self._stopped = True
        return self._stopped


def test_sync_loop_logs_identical_incomplete_warnings_once(caplog):
    cam = MockCamera(camera_id="cam-a", cam_type="ptz", cam_poses=[0, 1])
    stop = _FakeClockStopFlag(max_waits=3)
    incomplete = [
        {"id": 10, "azimuth": 15.0, "patrol_id": 0},
        {"id": 99, "azimuth": 200.0, "patrol_id": None},
    ]

    with (
        patch.dict("os.environ", {"API_URL": "https://api.example.org"}),
        patch("pyro_camera_api.camera.pose_azimuths.CAMERA_REGISTRY", {"cam-a": cam}),
        patch("pyro_camera_api.camera.pose_azimuths.RAW_CONFIG", {"cam-a": {"token": "tok-a"}}),
        patch("pyro_camera_api.camera.pose_azimuths.time.monotonic", side_effect=stop.monotonic),
        patch(
            "pyro_camera_api.camera.pose_azimuths.requests.get",
            side_effect=lambda *_, **__: _response(incomplete),
        ) as get,
        caplog.at_level(logging.WARNING, logger="pyro_camera_api.camera.pose_azimuths"),
    ):
        azimuth_sync_loop(stop)

    assert get.call_count == 3
    skipped_warnings = [r.getMessage() for r in caplog.records if "no patrol_id" in r.getMessage()]
    missing_warnings = [r.getMessage() for r in caplog.records if "no azimuth" in r.getMessage()]
    assert skipped_warnings == ["[cam-a] Pose 99 has no patrol_id, skipping"]
    assert missing_warnings == ["[cam-a] Poses [1] have no azimuth in the platform API (mapping: {0: 15.0})"]


def test_sync_loop_logs_again_when_missing_sets_change(caplog):
    cam = MockCamera(camera_id="cam-a", cam_type="ptz", cam_poses=[0, 1, 2])
    stop = _FakeClockStopFlag(max_waits=4)
    responses = [
        _response([
            {"id": 10, "azimuth": 15.0, "patrol_id": 0},
            {"id": 99, "azimuth": 200.0, "patrol_id": None},
        ]),
        _response([
            {"id": 10, "azimuth": 15.0, "patrol_id": 0},
            {"id": 99, "azimuth": 200.0, "patrol_id": None},
        ]),
        _response([
            {"id": 10, "azimuth": 15.0, "patrol_id": 0},
            {"id": 11, "azimuth": 90.0, "patrol_id": 1},
            {"id": 100, "azimuth": 210.0, "patrol_id": None},
        ]),
        _response([
            {"id": 10, "azimuth": 15.0, "patrol_id": 0},
            {"id": 11, "azimuth": 90.0, "patrol_id": 1},
            {"id": 100, "azimuth": 210.0, "patrol_id": None},
        ]),
    ]

    with (
        patch.dict("os.environ", {"API_URL": "https://api.example.org"}),
        patch("pyro_camera_api.camera.pose_azimuths.CAMERA_REGISTRY", {"cam-a": cam}),
        patch("pyro_camera_api.camera.pose_azimuths.RAW_CONFIG", {"cam-a": {"token": "tok-a"}}),
        patch("pyro_camera_api.camera.pose_azimuths.time.monotonic", side_effect=stop.monotonic),
        patch("pyro_camera_api.camera.pose_azimuths.requests.get", side_effect=responses),
        caplog.at_level(logging.WARNING, logger="pyro_camera_api.camera.pose_azimuths"),
    ):
        azimuth_sync_loop(stop)

    skipped_warnings = [r.getMessage() for r in caplog.records if "no patrol_id" in r.getMessage()]
    missing_warnings = [r.getMessage() for r in caplog.records if "no azimuth" in r.getMessage()]
    assert skipped_warnings == [
        "[cam-a] Pose 99 has no patrol_id, skipping",
        "[cam-a] Pose 100 has no patrol_id, skipping",
    ]
    assert missing_warnings == [
        "[cam-a] Poses [1, 2] have no azimuth in the platform API (mapping: {0: 15.0})",
        "[cam-a] Poses [2] have no azimuth in the platform API (mapping: {0: 15.0, 1: 90.0})",
    ]


def test_sync_loop_backs_off_on_incomplete_data_with_cap():
    cam = MockCamera(camera_id="cam-a", cam_type="ptz", cam_poses=[0, 1])
    stop = _FakeClockStopFlag(max_waits=9)
    incomplete = [{"id": 10, "azimuth": 15.0, "patrol_id": 0}]

    with (
        patch.dict("os.environ", {"API_URL": "https://api.example.org"}),
        patch("pyro_camera_api.camera.pose_azimuths.CAMERA_REGISTRY", {"cam-a": cam}),
        patch("pyro_camera_api.camera.pose_azimuths.RAW_CONFIG", {"cam-a": {"token": "tok-a"}}),
        patch("pyro_camera_api.camera.pose_azimuths.time.monotonic", side_effect=stop.monotonic),
        patch(
            "pyro_camera_api.camera.pose_azimuths.requests.get",
            side_effect=lambda *_, **__: _response(incomplete),
        ),
    ):
        azimuth_sync_loop(stop)

    expected = [
        RETRY_INTERVAL_S,
        RETRY_INTERVAL_S * 2,
        RETRY_INTERVAL_S * 4,
        RETRY_INTERVAL_S * 8,
        RETRY_INTERVAL_S * 16,
        RETRY_INTERVAL_S * 32,
        MAX_INCOMPLETE_BACKOFF_S,
        MAX_INCOMPLETE_BACKOFF_S,
        MAX_INCOMPLETE_BACKOFF_S,
    ]
    assert stop.waits == expected


def test_sync_loop_keeps_fixed_retry_interval_on_network_errors():
    cam = MockCamera(camera_id="cam-a", cam_type="ptz", cam_poses=[0, 1])
    stop = _FakeClockStopFlag(max_waits=4)

    with (
        patch.dict("os.environ", {"API_URL": "https://api.example.org"}),
        patch("pyro_camera_api.camera.pose_azimuths.CAMERA_REGISTRY", {"cam-a": cam}),
        patch("pyro_camera_api.camera.pose_azimuths.RAW_CONFIG", {"cam-a": {"token": "tok-a"}}),
        patch("pyro_camera_api.camera.pose_azimuths.time.monotonic", side_effect=stop.monotonic),
        patch("pyro_camera_api.camera.pose_azimuths.requests.get", side_effect=ConnectionError("down")),
    ):
        azimuth_sync_loop(stop)

    assert stop.waits == [RETRY_INTERVAL_S] * 4


def test_sync_loop_multi_camera_respects_per_camera_backoff():
    cam_a = MockCamera(camera_id="cam-a", cam_type="ptz", cam_poses=[0, 1])
    cam_b = MockCamera(camera_id="cam-b", cam_type="ptz", cam_poses=[0, 1])
    stop = _FakeClockStopFlag(max_waits=3)
    calls: list[tuple[float, str]] = []

    def fake_get(url, headers, timeout):  # ruff: ignore[unused-function-parameter]
        token = headers["Authorization"].removeprefix("Bearer ")
        calls.append((stop.now, token))
        if token == "tok-a":
            return _response([{"id": 10, "azimuth": 15.0, "patrol_id": 0}])
        raise ConnectionError("cam-b offline")

    with (
        patch.dict("os.environ", {"API_URL": "https://api.example.org"}),
        patch("pyro_camera_api.camera.pose_azimuths.CAMERA_REGISTRY", {"cam-a": cam_a, "cam-b": cam_b}),
        patch(
            "pyro_camera_api.camera.pose_azimuths.RAW_CONFIG",
            {"cam-a": {"token": "tok-a"}, "cam-b": {"token": "tok-b"}},
        ),
        patch("pyro_camera_api.camera.pose_azimuths.time.monotonic", side_effect=stop.monotonic),
        patch("pyro_camera_api.camera.pose_azimuths.requests.get", side_effect=fake_get),
    ):
        azimuth_sync_loop(stop)

    assert stop.waits == [60.0, 60.0, 60.0]
    # t=0: both polled (A->next 60, B->next 60)
    # t=60: both polled (A->next 180, B->next 120)
    # t=120: only B polled (A is still waiting until t=180)
    assert calls == [
        (0.0, "tok-a"),
        (0.0, "tok-b"),
        (60.0, "tok-a"),
        (60.0, "tok-b"),
        (120.0, "tok-b"),
    ]


def test_sync_loop_exits_without_waiting_once_resolved(caplog):
    cam = MockCamera(camera_id="cam-a", cam_type="ptz", cam_poses=[0, 1])
    stop = _FakeClockStopFlag(max_waits=5)
    responses = [
        _response([{"id": 10, "azimuth": 15.0, "patrol_id": 0}]),
        _response([
            {"id": 10, "azimuth": 15.0, "patrol_id": 0},
            {"id": 11, "azimuth": 90.0, "patrol_id": 1},
        ]),
    ]

    with (
        patch.dict("os.environ", {"API_URL": "https://api.example.org"}),
        patch("pyro_camera_api.camera.pose_azimuths.CAMERA_REGISTRY", {"cam-a": cam}),
        patch("pyro_camera_api.camera.pose_azimuths.RAW_CONFIG", {"cam-a": {"token": "tok-a"}}),
        patch("pyro_camera_api.camera.pose_azimuths.time.monotonic", side_effect=stop.monotonic),
        patch("pyro_camera_api.camera.pose_azimuths.requests.get", side_effect=responses),
        caplog.at_level(logging.INFO, logger="pyro_camera_api.camera.pose_azimuths"),
    ):
        azimuth_sync_loop(stop)

    assert cam.cam_azimuths == [15.0, 90.0]
    assert stop.waits == [RETRY_INTERVAL_S]
    assert any("Azimuth sync complete" in r.getMessage() for r in caplog.records)
