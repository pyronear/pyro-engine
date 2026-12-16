from datetime import date, datetime, timedelta, timezone

import cv2
import numpy as np
import pytest
from PIL import Image

from pyroengine import registration
from pyroengine.registration import CROP_TOP, ReferenceBank, prepare, register, skyline_top, slot_times, sun_times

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


PARIS = (48.857, 2.352)


@pytest.mark.parametrize(
    ("day", "sunrise", "sunset"),
    [(date(2026, 12, 21), "07:42", "15:56"), (date(2026, 6, 21), "03:47", "19:58")],  # UTC, published times
)
def test_sun_times(day, sunrise, sunset):
    rise, noon, sets = sun_times(day, *PARIS)
    for got, expected in ((rise, sunrise), (sets, sunset)):
        want = datetime.combine(day, datetime.strptime(expected, "%H:%M").time(), timezone.utc)
        assert abs(got - want) < timedelta(minutes=5)
    assert rise < noon < sets


def test_slot_times_follow_the_season():
    winter, summer = slot_times(date(2026, 12, 21), *PARIS), slot_times(date(2026, 6, 21), *PARIS)
    assert winter["evening"].hour == 14  # 1 h before a 15:56 UTC sunset
    assert summer["evening"].hour == 18


def test_bank_links_slot_references_to_the_anchor(fixed_cut):
    scene = _scene()
    bank = ReferenceBank("key", _shifted(scene, 0, 0))
    # A midday frame of a camera that moved by 8 px becomes the midday reference, registered on the anchor
    bank.refresh(_shifted(scene, 8, 0), datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc), *PARIS)
    assert bank.refs["midday"].offset[0] * W == pytest.approx(8, abs=0.5)
    # The slot is not refreshed again the same day
    bank.refresh(_shifted(scene, 20, 0), datetime(2026, 12, 15, 12, 10, tzinfo=timezone.utc), *PARIS)
    assert bank.refs["midday"].offset[0] * W == pytest.approx(8, abs=0.5)
    # Far from the slot's time, a slot that has a reference keeps it
    bank.refresh(_shifted(scene, 20, 0), datetime(2026, 12, 16, 13, 0, tzinfo=timezone.utc), *PARIS)
    assert bank.refs["midday"].day == datetime(2026, 12, 15).date()

    shift = bank.measure(_shifted(scene, 10, 3))
    assert shift is not None
    assert shift[0] * W == pytest.approx(10, abs=0.5)
    assert shift[1] * H == pytest.approx(3, abs=0.5)


def test_bank_takes_the_local_evening_after_midnight_utc(fixed_cut):
    """In California in June, sunset is after midnight UTC: the evening slot belongs to the day before"""
    scene = _scene()
    bank = ReferenceBank("key", _shifted(scene, 0, 0))
    bank.refresh(_shifted(scene, 4, 0), datetime(2026, 6, 22, 2, 20, tzinfo=timezone.utc), 36.7, -119.8)
    assert set(bank.refs) == {"anchor", "evening"}
    assert bank.refs["evening"].day == date(2026, 6, 21)


def test_registration_ignores_text_burnt_into_the_image():
    """A name or a date written by the camera stays still when the camera moves: it must not hold the shift at 0"""
    scene = _scene() * 0.2 + 100  # low contrast terrain: the text would dominate the gradient

    def frame(dx: float) -> Image.Image:
        img = np.asarray(_shifted(scene, dx, 0)).copy()
        cv2.putText(img, "CAMERA 12  15-12-2026 12:00:00", (40, int(H * 0.95)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 3)
        cv2.putText(img, "15-12-2026 12:00:00", (40, int(H * 0.06)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 3)
        return Image.fromarray(img)

    r = register(prepare(frame(0), top=0.0), prepare(frame(30), top=0.0))
    assert r is not None
    assert r[0] * W == pytest.approx(30, abs=1)


def test_bank_ignores_frames_that_match_nothing(fixed_cut):
    bank = ReferenceBank("key", _shifted(_scene(0), 0, 0))
    other = _shifted(_scene(1), 0, 0)
    bank.refresh(other, datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc), *PARIS)
    assert set(bank.refs) == {"anchor"}
    assert bank.measure(other) is None


def test_register_leaves_cached_references_unchanged():
    """A crop OpenCV needs no padding for (640x240) must not be modified by registration"""
    frame = Image.fromarray(np.clip(_scene(), 0, 255).astype(np.uint8)).resize((1280, 1116))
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
