# Copyright (C) 2022-2026, Pyronear.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.


from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from pyro_camera_api.api import routes_patrol
from pyro_camera_api.camera.adapters.mock import MockCamera
from pyro_camera_api.camera.registry import CAMERA_REGISTRY, PATROL_FLAGS, PATROL_THREADS
from pyro_camera_api.main import app

REQUEST = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))


@pytest.fixture
def static_cam(monkeypatch):
    """A static camera whose patrol thread just waits for its stop flag."""
    cam_id = "maintenance-cam"
    CAMERA_REGISTRY[cam_id] = MockCamera(camera_id=cam_id, cam_type="static")
    monkeypatch.setattr(routes_patrol, "static_loop", lambda _ip, stop: stop.wait())
    yield cam_id
    routes_patrol.stop_maintenance()
    if cam_id in PATROL_FLAGS:
        routes_patrol.stop_patrol(cam_id)
    CAMERA_REGISTRY.pop(cam_id, None)
    PATROL_FLAGS.pop(cam_id, None)
    PATROL_THREADS.pop(cam_id, None)


def test_maintenance_stops_patrols_and_blocks_restarts(static_cam):
    assert routes_patrol.start_patrol(static_cam, REQUEST)["status"] == "started"

    resp = routes_patrol.start_maintenance(minutes=30)
    assert resp["active"] is True
    assert 29 * 60 < resp["remaining_s"] <= 30 * 60
    assert resp["patrols"] == {static_cam: "stopped"}
    assert not PATROL_THREADS[static_cam].is_alive()

    with pytest.raises(HTTPException) as exc:
        routes_patrol.start_patrol(static_cam, REQUEST)
    assert exc.value.status_code == 409
    assert routes_patrol.maintenance_status()["active"] is True

    routes_patrol.stop_maintenance()
    assert routes_patrol.maintenance_status() == {"active": False, "remaining_s": 0}
    assert routes_patrol.start_patrol(static_cam, REQUEST)["status"] == "started"


def test_maintenance_expires(static_cam, monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(routes_patrol.time, "monotonic", lambda: clock["now"])
    routes_patrol.start_maintenance(minutes=1)

    clock["now"] += 59
    assert routes_patrol.maintenance_status()["active"] is True
    clock["now"] += 1
    assert routes_patrol.maintenance_status()["active"] is False
    assert routes_patrol.start_patrol(static_cam, REQUEST)["status"] == "started"


def test_maintenance_duration_is_bounded():
    # Lifespan stays off, so no camera or background worker starts
    client = TestClient(app)
    try:
        assert client.post("/patrol/maintenance", params={"minutes": 0}).status_code == 422
        assert client.post("/patrol/maintenance", params={"minutes": 24 * 60 + 1}).status_code == 422
        assert client.get("/patrol/maintenance").json() == {"active": False, "remaining_s": 0}
    finally:
        client.close()
