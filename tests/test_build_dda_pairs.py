"""`build_pair` of scripts/build_dda_pairs.py, on a made-up photo and fake in `tmp_path`."""

import pytest
from PIL import Image

import build_dda_pairs
from aigi import build
from helpers import picture


@pytest.fixture
def folders(tmp_path):
    """A source folder with one 400x300 pair and one 400x200 pair, and an empty output folder."""
    source, out = tmp_path / "source", tmp_path / "out"
    for folder in build_dda_pairs.FOLDERS.values():
        (source / folder).mkdir(parents=True)
    (out / "images" / "clean").mkdir(parents=True)
    for seed, (label, folder) in enumerate(build_dda_pairs.FOLDERS.items()):
        picture(seed, 400, 300).save(source / folder / "000000000009.png")
        picture(seed, 400, 200).save(source / folder / "000000000025.png")
    return source, out


def test_a_practice_pair_is_cropped_at_the_center_of_the_resized_image(folders):
    source, out = folders
    rows = build_dda_pairs.build_pair("000000000009.png", "practice", 90, source, out, "resized", seed=0)
    assert [row["id"] for row in rows] == ["dda-000000000009-real", "dda-000000000009-fake"]
    assert [row["label"] for row in rows] == [0, 1]
    for row in rows:
        # 400x300 resized to 341x256: the center crop starts 42 pixels in.
        assert (row["crop_x"], row["crop_y"], row["width"], row["height"]) == (42, 0, 400, 300)
        assert (row["split"], row["coco_file"], row["jpeg_quality"]) == ("practice", "000000000009.png", 90)
        saved = Image.open(out / row["path"])
        assert saved.size == (256, 256) and build.estimate_jpeg_quality(saved) == 95


def test_a_train_pair_shares_one_seeded_corner_at_native_resolution(folders):
    source, out = folders
    rows = build_dda_pairs.build_pair("000000000009.png", "train", 90, source, out, "native", seed=0)
    corner = (rows[0]["crop_x"], rows[0]["crop_y"])
    assert (rows[1]["crop_x"], rows[1]["crop_y"]) == corner
    assert 0 <= corner[0] <= 144 and 0 <= corner[1] <= 44
    again = build_dda_pairs.build_pair("000000000009.png", "train", 90, source, out, "native", seed=0)
    assert again == rows


def test_a_pair_under_256_on_its_short_side_is_left_out(folders):
    source, out = folders
    assert build_dda_pairs.build_pair("000000000025.png", "train", 90, source, out, "resized", seed=0) == []
    assert list((out / "images" / "clean").iterdir()) == []


def test_a_fake_of_another_size_stops_the_build(folders):
    source, out = folders
    picture(1, 300, 300).save(source / "sd2.0" / "000000000009.png")
    with pytest.raises(ValueError, match="not the size of the photo"):
        build_dda_pairs.build_pair("000000000009.png", "train", 90, source, out, "resized", seed=0)
