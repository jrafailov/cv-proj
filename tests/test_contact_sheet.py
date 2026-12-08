import numpy as np
import pytest
from PIL import Image

from aigi.contact_sheet import build_sheet, input_order, platform_order, resize_to_crop


def _large_textured_image(size=2000):
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr)


@pytest.mark.parametrize("size", [(100, 300), (300, 100), (256, 256), (4000, 1000)])
def test_resize_to_crop_is_always_256x256(size):
    img = Image.new("RGB", size, "white")
    assert resize_to_crop(img).size == (256, 256)


def test_platform_order_loses_more_damage_than_input_order_on_a_large_image():
    # R1: a large original loses most of its damage in platform order's shrink-after-damage,
    # while input order damages the already-256 crop, so every image gets full severity.
    img = _large_textured_image()
    clean = resize_to_crop(img)

    def mean_abs_diff(a, b):
        return float(np.abs(np.asarray(a, dtype=int) - np.asarray(b, dtype=int)).mean())

    for condition in ["jpeg50", "downscale", "social"]:
        platform_diff = mean_abs_diff(clean, platform_order(img, condition))
        input_diff = mean_abs_diff(clean, input_order(img, condition))
        assert input_diff > platform_diff, f"{condition}: input order should damage more, not less"


def test_build_sheet_has_one_row_per_order_and_one_column_per_condition():
    img = Image.new("RGB", (256, 256), "white")
    sheet = build_sheet(img)
    # 4 conditions wide, 2 orders tall, each cell 256 + padding/label space
    assert sheet.width > 256 * 4
    assert sheet.height > 256 * 2
