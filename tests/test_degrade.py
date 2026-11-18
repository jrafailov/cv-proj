import numpy as np
import pytest
from PIL import Image

from aigi import degrade


@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, (300, 400, 3), dtype=np.uint8))


@pytest.mark.parametrize("condition", degrade.CONDITIONS)
def test_deterministic(img, condition):
    a = np.asarray(degrade.apply(condition, img, seed=0))
    b = np.asarray(degrade.apply(condition, img, seed=0))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("condition", ["clean", "jpeg50", "downscale"])
def test_keeps_size(img, condition):
    assert degrade.apply(condition, img).size == img.size


def test_clean_is_identity(img):
    assert np.array_equal(np.asarray(degrade.clean(img)), np.asarray(img))


@pytest.mark.parametrize("condition", ["jpeg50", "downscale", "social"])
def test_damage_changes_pixels(img, condition):
    out = np.asarray(degrade.apply(condition, img).convert("RGB"), dtype=int)
    assert np.abs(out - np.asarray(img, dtype=int)).mean() > 1


def test_social_caps_long_side():
    big = Image.new("RGB", (2160, 1440), (120, 80, 40))
    assert degrade.social(big).size == (1080, 720)
    small = Image.new("RGB", (640, 480))
    assert degrade.social(small).size == (640, 480)


def test_unknown_condition(img):
    with pytest.raises(ValueError):
        degrade.apply("blur", img)
