"""The helpers the dataset build scripts share (src/aigi/build.py)."""

import hashlib

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from aigi import build
from helpers import encoded, opened, picture

# ---- JPEG quality


def test_quality_50_writes_the_standard_table():
    assert build.luminance_table_sum(50) == sum(build.STANDARD_LUMINANCE)


def test_table_shrinks_as_quality_rises():
    sums = [build.luminance_table_sum(quality) for quality in range(1, 101)]
    assert all(lower >= higher for lower, higher in zip(sums, sums[1:]))
    assert sums[-1] == 64  # quality 100 writes a table of ones


@pytest.mark.parametrize("quality", [1, 30, 50, 75, 90, 95, 100])
def test_estimate_reads_back_the_quality_pillow_saved_at(quality):
    img = opened(encoded(picture(0), "JPEG", quality=quality))
    assert build.estimate_jpeg_quality(img) == quality


# ---- the columns that describe an original


def test_describe_a_png():
    raw = encoded(picture(1, 300, 280), "PNG")
    assert build.describe_original(raw, opened(raw)) == {
        "orig_format": "PNG",
        "width": 300,
        "height": 280,
        "bytes": len(raw),
        "jpeg_quality": None,
        "has_exif": False,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def test_describe_a_jpeg_with_exif():
    exif = Image.Exif()
    exif[0x010F] = "a camera"  # the Make tag
    raw = encoded(picture(2), "JPEG", quality=75, exif=exif)
    described = build.describe_original(raw, opened(raw))
    assert described["orig_format"] == "JPEG"
    assert described["jpeg_quality"] == 75
    assert described["has_exif"] is True


def test_described_columns_are_in_the_manifest_order():
    raw = encoded(picture(1))
    assert [*build.describe_original(raw, opened(raw)), "crop_x", "crop_y"] == build.ORIGINAL_FILE_COLUMNS


def test_quality_is_estimated_only_for_the_named_formats():
    raw = encoded(picture(3), "JPEG", quality=90)
    assert build.describe_original(raw, opened(raw), jpeg_formats=("MPO",))["jpeg_quality"] is None
    assert build.describe_original(raw, opened(raw), jpeg_formats=("JPEG", "MPO"))["jpeg_quality"] == 90


# ---- resize and crop corner


@pytest.mark.parametrize(
    "size, expected",
    [((256, 256), (256, 256)), ((512, 384), (341, 256)), ((300, 1000), (256, 853)), ((1024, 1024), (256, 256))],
)
def test_resized_size(size, expected):
    assert build.resized_size(*size) == expected


@pytest.mark.parametrize("size", [(257, 5000), (5000, 257), (255, 255), (100, 300), (3, 1000)])
def test_the_short_side_lands_on_256_exactly(size):
    assert min(build.resized_size(*size)) == 256


def test_corner_is_the_center_outside_training():
    assert build.crop_corner(512, 384, "any", "practice", seed=0) == (42, 0)  # (341 - 256) // 2
    assert build.crop_corner(300, 1000, "any", "test", seed=0) == (0, 298)  # (853 - 256) // 2


def test_train_corner_comes_from_the_id_and_the_seed():
    # Pinned values. If these move, a rebuild no longer reproduces the stored training crops.
    assert build.crop_corner(900, 600, "cfs-000-0001", "train", seed=0) == (61, 0)
    assert build.crop_corner(600, 900, "cfs-000-0001", "train", seed=0) == (0, 85)
    corners = {build.crop_corner(900, 600, f"cfs-000-{i:04d}", "train", seed=0) for i in range(50)}
    assert len(corners) > 25  # different ids take different crops
    assert all(0 <= x <= 384 - 256 and y == 0 for x, y in corners)  # 900x600 resizes to 384x256
    assert build.crop_corner(900, 600, "cfs-000-0001", "train", seed=1) != (61, 0)


# ---- splitting a total across groups


def test_exact_shares():
    counts = build.proportional_counts(pd.Series({"a": 50, "b": 30, "c": 20}), 10)
    assert counts.to_dict() == {"a": 5, "b": 3, "c": 2}


def test_leftovers_go_to_the_largest_remainders():
    # Exact shares are 3.5, 2.8 and 0.7. The floors sum to 5, and the two left over go to b and c.
    counts = build.proportional_counts(pd.Series({"a": 35, "b": 28, "c": 7}), 7)
    assert counts.to_dict() == {"a": 3, "b": 3, "c": 1}


def test_counts_sum_to_the_total_and_stay_within_one_of_the_share():
    rng = np.random.default_rng(0)
    for _ in range(200):
        sizes = pd.Series(rng.integers(1, 1000, rng.integers(1, 30)))
        total = int(rng.integers(0, sizes.sum() + 1))
        counts = build.proportional_counts(sizes, total)
        assert counts.sum() == total
        assert (np.abs(counts - sizes / sizes.sum() * total) < 1).all()


# ---- choosing a subset


@pytest.fixture
def index():
    """A stand-in for the dataset's index: two real sources, three fake architectures, some images too small."""
    rng = np.random.default_rng(0)
    n = 4000
    label = rng.integers(0, 2, n)
    real_source = rng.choice(["coco", "ffhq"], n, p=[0.7, 0.3])
    architecture = rng.choice(["LatDiff", "GAN", "PixDiff"], n, p=[0.6, 0.3, 0.1])
    return pd.DataFrame(
        {
            "id": [f"cfs-{i // 1000:03d}-{i % 1000:04d}" for i in range(n)],
            "label": label,
            "group": np.where(label == 0, real_source, architecture),
            "width": rng.integers(200, 1200, n),
            "height": rng.integers(200, 1200, n),
        }
    )


def test_subset_is_half_real_and_half_fake(index):
    chosen = build.select_subset(index, 1000, seed=0)
    assert chosen["label"].value_counts().to_dict() == {0: 500, 1: 500}
    assert chosen["id"].is_unique


def test_subset_leaves_out_images_under_256(index):
    assert (index[["width", "height"]].min(axis=1) < build.CROP).any()  # the index has some
    chosen = build.select_subset(index, 1000, seed=0)
    assert (chosen[["width", "height"]].min(axis=1) >= build.CROP).all()


def test_each_group_keeps_its_share(index):
    chosen = build.select_subset(index, 1000, seed=0)
    eligible = index[index[["width", "height"]].min(axis=1) >= build.CROP]
    for label in (0, 1):
        share = eligible.loc[eligible["label"] == label, "group"].value_counts(normalize=True)
        got = chosen.loc[chosen["label"] == label, "group"].value_counts()
        assert (np.abs(got - share * 500) < 1).all()


def test_a_smaller_subset_is_inside_a_larger_one_with_the_same_splits(index):
    small = build.select_subset(index, 400, seed=0).set_index("id")["split"]
    large = build.select_subset(index, 2000, seed=0).set_index("id")["split"]
    assert set(small.index) <= set(large.index)
    assert (large[small.index] == small).all()


def test_every_twentieth_row_of_a_group_is_practice(index):
    chosen = build.select_subset(index, 2000, seed=0)
    assert set(chosen["split"]) == {"train", "practice"}
    for _, rows in chosen.groupby(["label", "group"]):
        practice_rows = np.flatnonzero(rows["split"] == "practice")
        assert list(practice_rows) == list(range(10, len(rows), 20))


def test_the_seed_decides_the_draw(index):
    first = build.select_subset(index, 400, seed=0)
    pd.testing.assert_frame_equal(first, build.select_subset(index, 400, seed=0))
    assert set(first["id"]) != set(build.select_subset(index, 400, seed=1)["id"])


# ---- with_shared_history / resize_and_crop (moved here from rebuild_from_originals.py,
# used by both the rebuild script and aigi.demo) ----


def test_with_shared_history_leaves_a_quality_75_jpeg_alone():
    raw = encoded(picture(0), fmt="JPEG", quality=75)
    img = build.with_shared_history(raw)
    assert build.estimate_jpeg_quality(opened(raw)) == 75
    assert img.size == picture(0).size


def test_with_shared_history_recompresses_anything_else():
    raw = encoded(picture(0), fmt="PNG")
    img = build.with_shared_history(raw)
    # recompressing is lossy, so just check it ran and gave back an image this size
    assert img.size == picture(0).size
    assert img.mode == "RGB"


def test_resize_and_crop_gives_a_256_square():
    img = picture(0, width=640, height=480)
    crop, x, y = build.resize_and_crop(img, image_id="im0", split="test", seed=0)
    assert crop.size == (256, 256)


def test_resize_and_crop_is_centered_outside_training():
    img = picture(0, width=640, height=480)
    _, x, y = build.resize_and_crop(img, image_id="im0", split="test", seed=0)
    new_w, new_h = build.resized_size(640, 480)
    assert (x, y) == ((new_w - 256) // 2, (new_h - 256) // 2)


def test_resize_and_crop_matches_crop_corner_for_training():
    img = picture(0, width=640, height=480)
    _, x, y = build.resize_and_crop(img, image_id="im0", split="train", seed=0)
    assert (x, y) == build.crop_corner(640, 480, "im0", "train", seed=0)
