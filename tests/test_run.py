import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pyroclient.exceptions import HTTPRequestError
from requests.exceptions import ReadTimeout
from requests.models import Response

SPEC = importlib.util.spec_from_file_location("run", Path(__file__).parent.parent / "src" / "run.py")
run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run)


@pytest.fixture
def start(tmp_path, monkeypatch):
    """Run the entrypoint for two cameras, and return the mocked controller. `clients` are the answers of the API."""
    creds = tmp_path / "credentials.json"
    cameras = {
        f"url_camera_{n}": {"token": f"tok{n}", "type": "static", "name": "cam", "pose_ids": [n]} for n in (1, 2)
    }
    creds.write_text(json.dumps(cameras))
    for name in ("API_URL", "CAM_USER", "CAM_PWD"):
        monkeypatch.setenv(name, "http://stub")

    def _start(*clients):
        with (
            patch.object(run, "Engine"),
            patch.object(run, "SystemController") as controller,
            patch.object(run, "setup_logging"),
            patch.object(run, "load_dotenv"),
            patch("pyroengine.engine.client.Client", side_effect=clients),
        ):
            run.main(MagicMock(creds=str(creds), heartbeat_file=None))
        return controller.return_value

    return _start


def _knows(pose_id, status=200):
    response = Response()
    response.status_code = status
    response._content = json.dumps([{"id": pose_id}]).encode()
    return MagicMock(get_current_poses=MagicMock(return_value=response))


@pytest.mark.parametrize(
    "clients",
    [
        [_knows(1), _knows(2)],
        [ReadTimeout("slow api")],  # not asked again for the second camera
        [_knows(1), HTTPRequestError(503, "starting")],
        [_knows(1, status=503), _knows(2)],
    ],
)
def test_starts_with_or_without_the_api(start, clients):
    start(*clients).main_loop.assert_called_once()


def test_wrong_credentials_stop_at_startup(start):
    with pytest.raises(SystemExit):
        start(_knows(1), _knows(1))
    with pytest.raises(SystemExit):
        start(_knows(1, status=503), _knows(1))  # the second camera is still checked
    with pytest.raises(HTTPRequestError):
        start(HTTPRequestError(401, "Invalid token"))
