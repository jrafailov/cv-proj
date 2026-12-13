"""The factor assignment and the cut of scripts/rebuild_matched_shrink.py. Needs no original files."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import rebuild_matched_shrink as matched
from helpers import picture, pixels


def first_manifest(short_sides):
    """One row per short side for each split and label."""
    rows = [{"id": f"cfs-{split}-{label}-{i:03d}", "split": split, "label": label, "width": side, "height": side + 100}
            for split in ("train", "practice") for label in (0, 1) for i, side in enumerate(short_sides)]  # fmt: skip
    return pd.DataFrame(rows)


def test_half_of_every_split_and_label_gets_factor_1_and_small_originals_are_among_them():
    first = first_manifest([300, 400, 600, 700, 800, 900, 1000, 2000])
    factor = matched.assign_factors(first, seed=0)
    assert set(factor) == {1, 2}
    counts = first.assign(factor=factor).groupby(["split", "label"])["factor"].value_counts().unstack()
    assert (counts[1] == 4).all() and (counts[2] == 4).all()
    assert (factor[first["width"] < 512] == 1).all()
    assert factor.equals(matched.assign_factors(first, seed=0))
    assert not factor.equals(matched.assign_factors(first, seed=1))


def test_the_assignment_does_not_depend_on_the_order_of_the_rows():
    first = first_manifest([300, 400, 600, 700, 800, 900, 1000, 2000])
    shuffled = first.sample(frac=1, random_state=3)
    by_id = dict(zip(first["id"], matched.assign_factors(first, seed=0)))
    assert dict(zip(shuffled["id"], matched.assign_factors(shuffled, seed=0))) == by_id


def test_more_than_half_small_originals_is_refused():
    with pytest.raises(ValueError, match="more than half the images can only take factor 1"):
        matched.assign_factors(first_manifest([300, 400, 500, 2000]), seed=0)


def test_cut_at_factor_1_is_a_crop_and_at_factor_2_a_512_square_resized():
    img = picture(0, 900, 700)
    square, x, y = matched.cut(img, "cfs-000-0001", "practice", 1, seed=0)
    assert (x, y) == (322, 222)
    assert np.array_equal(pixels(square), pixels(img)[222:478, 322:578])
    square, x, y = matched.cut(img, "cfs-000-0001", "practice", 2, seed=0)
    assert (x, y) == (194, 94) and square.size == (256, 256)
    expected = img.crop((194, 94, 706, 606)).resize((256, 256), Image.Resampling.BILINEAR)
    assert np.array_equal(pixels(square), pixels(expected))


def test_a_train_cut_is_seeded_by_the_image_id():
    img = picture(0, 900, 700)
    _, x, y = matched.cut(img, "cfs-000-0001", "train", 2, seed=0)
    assert 0 <= x <= 388 and 0 <= y <= 188
    assert matched.cut(img, "cfs-000-0001", "train", 2, seed=0)[1:] == (x, y)
    corners = {matched.cut(img, f"cfs-000-{i:04d}", "train", 2, seed=0)[1:] for i in range(20)}
    assert len(corners) > 1
