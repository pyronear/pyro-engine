from datetime import datetime

import cv2
import numpy as np
import pytest
from PIL import Image

from pyroengine import registration
from pyroengine.registration import CROP_TOP, ReferenceBank, prepare, register, skyline_top, slot_of

W, H = 1280, 720


@pytest.fixture
def fixed_cut(monkeypatch):
    """Banks without the sky model: no download"""
    monkeypatch.setattr(registration, "skyline_top", lambda _img: CROP_TOP)


def _scene(seed: int = 0) -> np.ndarray:
    """Textured terrain: smoothed noise and a few hard edges"""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.uniform(0, 255, (H, W)).astype(np.float32), (0, 0), 3)
    for _ in range(40):
        x, y = rng.integers(0, W), rng.integers(H // 2, H)
        cv2.rectangle(img, (int(x), int(y)), (int(x) + 60, int(y) + 25), float(rng.uniform(0, 255)), -1)
    return img


def _shifted(img: np.ndarray, dx: float, dy: float) -> Image.Image:
    warp = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    out = cv2.warpAffine(img, warp, (W, H), borderMode=cv2.BORDER_REFLECT)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def test_register_recovers_a_translation():
    scene = _scene()
    r = register(prepare(_shifted(scene, 0, 0)), prepare(_shifted(scene, 12, -5)))
    assert r is not None
    dx, dy, score = r
    assert dx * W == pytest.approx(12, abs=0.5)
    assert dy * H == pytest.approx(-5, abs=0.5)
    assert score > 0.9


def test_register_rejects_frames_of_another_shape():
    scene = _scene()
    small = _shifted(scene, 0, 0).resize((W // 2, H // 2 + 40))
    assert register(prepare(_shifted(scene, 0, 0)), prepare(small)) is None


def test_slot_of_follows_the_sun_in_utc():
    assert [slot_of(datetime(2026, 6, 21, h)) for h in (4, 9, 10, 13, 14, 20)] == [
        "morning",
        "morning",
        "midday",
        "midday",
        "evening",
        "evening",
    ]


def test_bank_links_slot_references_to_the_anchor(fixed_cut):
    scene = _scene()
    bank = ReferenceBank("key", _shifted(scene, 0, 0))
    # A midday frame of a camera that moved by 8 px becomes the midday reference, registered on the anchor
    bank.refresh(_shifted(scene, 8, 0), datetime(2026, 12, 15, 12, 30))
    assert bank.refs["midday"].offset[0] * W == pytest.approx(8, abs=0.5)
    # The slot is not refreshed again the same day
    bank.refresh(_shifted(scene, 20, 0), datetime(2026, 12, 15, 12, 45))
    assert bank.refs["midday"].offset[0] * W == pytest.approx(8, abs=0.5)
    # Outside its refresh hour, a slot that has a reference keeps it
    bank.refresh(_shifted(scene, 20, 0), datetime(2026, 12, 16, 13, 0))
    assert bank.refs["midday"].day == datetime(2026, 12, 15).date()

    shift = bank.measure(_shifted(scene, 10, 3))
    assert shift is not None
    assert shift[0] * W == pytest.approx(10, abs=0.5)
    assert shift[1] * H == pytest.approx(3, abs=0.5)


def test_bank_ignores_frames_that_match_nothing(fixed_cut):
    bank = ReferenceBank("key", _shifted(_scene(0), 0, 0))
    other = _shifted(_scene(1), 0, 0)
    bank.refresh(other, datetime(2026, 12, 15, 12, 0))
    assert set(bank.refs) == {"anchor"}
    assert bank.measure(other) is None


def test_register_leaves_cached_references_unchanged():
    """A crop OpenCV needs no padding for (640x240) must not be modified by registration"""
    frame = Image.fromarray(np.clip(_scene(), 0, 255).astype(np.uint8)).resize((1280, 872))
    ref, img = prepare(frame), prepare(frame)
    assert ref.grad.shape == (240, 640)
    before = ref.grad.copy()
    scores = [register(ref, img)[2] for _ in range(20)]
    assert np.array_equal(ref.grad, before)
    assert min(scores) > 0.99


def test_skyline_top_falls_back_to_the_fixed_cut_without_the_model(monkeypatch):
    def unavailable(*_args, **_kwargs):
        raise OSError("offline")

    registration._sky_net.cache_clear()
    monkeypatch.setattr(registration, "hf_hub_download", unavailable)
    assert skyline_top(Image.new("RGB", (W, H))) == CROP_TOP
    registration._sky_net.cache_clear()


def test_skyline_top_cuts_above_the_skyline(mock_wildfire_image):
    try:
        registration._sky_net()
    except (OSError, registration.EntryNotFoundError, registration.httpx.HTTPError) as e:
        pytest.skip(f"sky model not available: {e}")
    top = skyline_top(mock_wildfire_image)
    assert 0 <= top <= registration.MAX_TOP
