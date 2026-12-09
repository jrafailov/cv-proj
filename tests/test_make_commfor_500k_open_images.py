"""make_commfor_500k_open_images.py run on a made-up 500K set and a made-up folder of photos."""

import os

import pandas as pd
import pytest
from PIL import Image

import make_commfor_500k_open_images
from aigi import build
from aigi.dataset import load_manifest
from helpers import encoded, opened, picture
from rebuild_from_originals import resize_and_crop, with_shared_history

FIRST_COLUMNS = ["id", "dataset", "split", "label", "generator", "architecture"]
# file under the photo folder: (width, height, JPEG quality). Two are under 256 on the short side.
PHOTOS = {
    "validation/0a.jpg": (400, 300, 90),
    "validation/1b.jpg": (256, 256, 90),
    "validation/2c.jpg": (300, 255, 90),
    "validation/3d.jpg": (640, 480, 75),
    "validation/4e.jpg": (200, 500, 90),
    "validation/5f.jpg": (512, 384, 90),
    "validation/6a.jpg": (257, 700, 90),
    "validation/more/00.jpg": (1024, 768, 90),
}
USED = ["oi-0a", "oi-1b", "oi-3d", "oi-5f", "oi-6a", "oi-00"]  # in the order of the sorted file paths


def make_big(root, name, described):
    """A small 500K set laid out as on disk: 32 train rows and 4 practice rows, half real, with the
    practice images and the first 8 train images in the 50K set's folder. `described` gives its
    manifest the 16 columns; otherwise it has 7."""
    big_dir = root / name
    (big_dir / "images").mkdir(parents=True)
    (root / "v2" / "commfor_small" / "images" / "clean").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(36):
        image_id, split, label = f"cfs-000-{i:04d}", "train" if i < 32 else "practice", i % 2
        img = picture(i, 300 + i, 280)
        raw = encoded(img, "PNG") if i % 3 == 0 else encoded(img, "JPEG", quality=75)
        in_small = split == "practice" or i < 8
        path = f"../v2/commfor_small/images/clean/{image_id}.jpg" if in_small else f"images/{image_id}.jpg"
        crop, x, y = resize_and_crop(with_shared_history(raw), image_id, split, seed=0)
        crop.save(big_dir / path, quality=95)
        rows.append(
            {"id": image_id, "dataset": "commfor_small", "split": split, "label": label,
             "generator": ("COCO" if i % 4 else "FFHQ") if label == 0 else f"generator-{i % 3}",
             "architecture": "Real" if label == 0 else "LatDiff",
             **build.describe_original(raw, opened(raw)), "crop_x": x, "crop_y": y, "path": path}
        )  # fmt: skip
    manifest = pd.DataFrame(rows)
    if not described:
        manifest = manifest[[*FIRST_COLUMNS, "path"]]
    manifest.to_parquet(big_dir / "manifest_clean.parquet", index=False)
    return manifest


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """The folders the script reads, under the names they have on disk: the 500K set with a 7-column
    manifest, the same set with a 16-column manifest, and the photos."""
    root = tmp_path_factory.mktemp("data")
    make_big(root, "v2_500k", described=False)
    make_big(root, "v2_500k_described", described=True)
    source = root / "originals" / "open_images" / "validation"
    for i, (name, (width, height, quality)) in enumerate(PHOTOS.items()):
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        picture(100 + i, width, height).save(source / name, quality=quality)
    (source / "validation" / "labels.csv").write_text("not a photo")
    return root


def run(root, out, big="v2_500k", seed=0):
    make_commfor_500k_open_images.main(
        ["--big", str(root / big), "--source", str(root / "originals" / "open_images" / "validation"),
         "--out", str(out), "--seed", str(seed), "--workers", "1"]
    )  # fmt: skip
    return pd.read_parquet(out / "manifest_clean.parquet")


def files_of(folder):
    return {path.name: (path.stat().st_mtime_ns, path.read_bytes()) for path in folder.iterdir()}


@pytest.fixture(scope="module")
def built(root):
    """The script's output for the 7-column manifest, in the default folder next to the 500K set."""
    return run(root, root / "v2_500k_oi"), pd.read_parquet(root / "v2_500k" / "manifest_clean.parquet")


@pytest.fixture(scope="module")
def built_described(root):
    """The script's output for the 16-column manifest."""
    return run(root, root / "v2_500k_oi_described", big="v2_500k_described")


def test_photos_of_at_least_256_become_real_train_rows(root, built):
    manifest, big = built
    new = manifest[manifest["dataset"] == "open_images"]
    # Two photos are under 256 on the short side. The rest come last, in the order of their file paths.
    assert new["id"].tolist() == USED
    assert new.index.tolist() == list(range(len(big) - len(USED), len(big)))
    for column, value in [("split", "train"), ("label", 0), ("generator", "OpenImages"), ("architecture", "Real")]:
        assert (new[column] == value).all()
    assert sorted(path.name for path in (root / "v2_500k_oi" / "images").iterdir()) == sorted(f"{i}.jpg" for i in USED)


def test_a_photo_is_preprocessed_like_every_other_train_image(root, built):
    source = root / "originals" / "open_images" / "validation"
    for name in PHOTOS:
        image_id = f"oi-{name.split('/')[-1].removesuffix('.jpg')}"
        if image_id not in USED:
            continue
        crop, _, _ = resize_and_crop(with_shared_history((source / name).read_bytes()), image_id, "train", seed=0)
        stored = root / "v2_500k_oi" / "images" / f"{image_id}.jpg"
        assert stored.read_bytes() == encoded(crop, "JPEG", quality=95)
        assert Image.open(stored).size == (256, 256)


def test_the_set_keeps_its_size_its_balance_its_fakes_and_its_practice_rows(built):
    manifest, big = built
    assert len(manifest) == len(big)
    assert manifest["id"].is_unique
    assert manifest.groupby(["split", "label"]).size().to_dict() == big.groupby(["split", "label"]).size().to_dict()
    # Fake rows and practice rows are the input's, in the input's order.
    for untouched in [lambda df: df["label"] == 1, lambda df: df["split"] == "practice"]:
        after = manifest.loc[untouched(manifest), FIRST_COLUMNS].reset_index(drop=True)
        pd.testing.assert_frame_equal(after, big.loc[untouched(big), FIRST_COLUMNS].reset_index(drop=True))
    # The rows that stay keep their order, ahead of the Open Images rows.
    stayed = manifest[manifest["dataset"] != "open_images"]
    pd.testing.assert_frame_equal(
        stayed[FIRST_COLUMNS].reset_index(drop=True),
        big.loc[big["id"].isin(stayed["id"]), FIRST_COLUMNS].reset_index(drop=True),
    )


def test_the_removed_rows_are_real_train_rows_one_for_each_photo(built):
    manifest, big = built
    removed = big[~big["id"].isin(manifest["id"])]
    assert len(removed) == len(USED)
    assert (removed["split"] == "train").all() and (removed["label"] == 0).all()
    # The draw is the one pandas makes from the real train rows with the seed.
    real_train = big[(big["split"] == "train") & (big["label"] == 0)]
    assert set(removed["id"]) == set(real_train.sample(n=len(USED), random_state=0)["id"])


def test_paths_are_relative_to_the_output_folder(root, built):
    manifest, big = built
    out = root / "v2_500k_oi"
    assert not any(os.path.isabs(path) for path in manifest["path"])
    by_id = manifest.set_index("id")["path"]
    assert by_id["cfs-000-0000"] == "../v2/commfor_small/images/clean/cfs-000-0000.jpg"  # an image of the 50K set
    assert by_id["cfs-000-0035"] == "../v2/commfor_small/images/clean/cfs-000-0035.jpg"  # a practice row
    assert by_id["cfs-000-0009"] == "../v2_500k/images/cfs-000-0009.jpg"
    assert by_id["oi-0a"] == "images/oi-0a.jpg"
    # Training reads the manifest this way. Every row's file is there, and a 500K row's is the 500K set's own.
    loaded = load_manifest(out / "manifest_clean.parquet")
    assert len(loaded) == len(manifest)
    assert all(os.path.isfile(path) for path in loaded["path"])
    was = big.set_index("id")["path"]
    for row in loaded[loaded["dataset"] != "open_images"].itertuples():
        assert os.path.samefile(row.path, root / "v2_500k" / was[row.id])


def test_paths_follow_folders_that_are_not_the_default_ones(root, tmp_path):
    out = tmp_path / "somewhere" / "deeper" / "open_images_set"
    manifest = run(root, out)
    assert not any(os.path.isabs(path) for path in manifest["path"])
    assert manifest.set_index("id")["path"]["oi-0a"] == "images/oi-0a.jpg"
    loaded = load_manifest(out / "manifest_clean.parquet")
    assert all(os.path.isfile(path) for path in loaded["path"])
    practice = loaded[loaded["split"] == "practice"].iloc[0]
    assert os.path.samefile(practice["path"], root / "v2" / "commfor_small" / "images" / "clean" / f"{practice['id']}.jpg")


def test_a_second_run_writes_the_same_manifest_and_no_image(root):
    out = root / "v2_500k_oi_twice"
    first = run(root, out)
    before = files_of(out / "images")
    again = run(root, out)
    pd.testing.assert_frame_equal(again, first)
    assert files_of(out / "images") == before
    assert sorted(path.name for path in out.iterdir()) == ["images", "manifest_clean.parquet"]


def test_a_7_column_manifest_gets_no_column_added(built):
    manifest, big = built
    assert list(big.columns) == [*FIRST_COLUMNS, "path"]
    assert list(manifest.columns) == list(big.columns)
    assert manifest.dtypes.to_dict() == big.dtypes.to_dict()


def test_a_16_column_manifest_has_its_columns_filled_for_the_photos(root, built, built_described):
    out, manifest = root / "v2_500k_oi_described", built_described
    big = pd.read_parquet(root / "v2_500k_described" / "manifest_clean.parquet")
    assert len(big.columns) == 16
    assert list(manifest.columns) == list(big.columns)
    assert manifest.dtypes.to_dict() == big.dtypes.to_dict()
    assert not manifest.drop(columns="jpeg_quality").isna().any().any()

    # The same rows as for the 7-column manifest, whose paths go through that manifest's own folder.
    pd.testing.assert_frame_equal(manifest[FIRST_COLUMNS], built[0][FIRST_COLUMNS])
    assert manifest["path"].str.replace("../v2_500k_described/", "../v2_500k/").tolist() == built[0]["path"].tolist()

    # A row of the 500K set keeps what the 500K manifest says of it.
    stayed = manifest[manifest["dataset"] != "open_images"].set_index("id")[build.ORIGINAL_FILE_COLUMNS]
    pd.testing.assert_frame_equal(stayed, big.set_index("id").loc[stayed.index, build.ORIGINAL_FILE_COLUMNS])

    # A photo's row describes its own file, and its image is the crop that corner names.
    source = root / "originals" / "open_images" / "validation"
    files = {f"oi-{name.split('/')[-1].removesuffix('.jpg')}": source / name for name in PHOTOS}
    new = manifest[manifest["dataset"] == "open_images"]
    assert new["id"].tolist() == USED
    for row in new.itertuples():
        raw = files[row.id].read_bytes()
        described = build.describe_original(raw, opened(raw))
        assert {column: getattr(row, column) for column in described} == described
        crop, x, y = resize_and_crop(with_shared_history(raw), row.id, "train", seed=0)
        assert (row.crop_x, row.crop_y) == (x, y)
        assert (out / row.path).read_bytes() == encoded(crop, "JPEG", quality=95)
    assert new.set_index("id")["jpeg_quality"].to_dict() == {i: 75.0 if i == "oi-3d" else 90.0 for i in USED}


def test_a_folder_built_for_the_7_column_manifest_gets_the_columns_without_a_rebuild(root, built_described):
    out = root / "v2_500k_oi_upgraded"
    run(root, out)
    before = files_of(out / "images")
    manifest = run(root, out, big="v2_500k_described")
    assert files_of(out / "images") == before  # no image was written again
    pd.testing.assert_frame_equal(manifest, built_described)


def test_the_seed_decides_which_rows_are_removed(root, built):
    manifest, big = built
    same = run(root, root / "v2_500k_oi_seed0_again")
    pd.testing.assert_frame_equal(same, manifest)
    assert {name: raw for name, (_, raw) in files_of(root / "v2_500k_oi_seed0_again" / "images").items()} == {
        name: raw for name, (_, raw) in files_of(root / "v2_500k_oi" / "images").items()
    }

    other = run(root, root / "v2_500k_oi_seed1", seed=1)
    removed = set(big["id"]) - set(manifest["id"])
    removed_other = set(big["id"]) - set(other["id"])
    assert len(removed_other) == len(removed) == len(USED)
    assert removed_other != removed
    # The photos are the same ones, and the fakes and the practice rows do not depend on the seed.
    assert other.loc[other["dataset"] == "open_images", "id"].tolist() == USED
    untouched = lambda df: df[(df["label"] == 1) | (df["split"] == "practice")].reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(untouched(other), untouched(manifest))


def test_the_500k_folder_is_refused_as_the_output_folder(root):
    before = (root / "v2_500k" / "manifest_clean.parquet").read_bytes()
    with pytest.raises(ValueError, match="the 500K set's own folder"):
        run(root, root / "v2_500k")
    assert (root / "v2_500k" / "manifest_clean.parquet").read_bytes() == before


def test_a_manifest_with_other_columns_is_refused(root, tmp_path):
    big = pd.read_parquet(root / "v2_500k" / "manifest_clean.parquet")
    (tmp_path / "big").mkdir()
    big.assign(sha256="0" * 64, caption="a photo").to_parquet(tmp_path / "big" / "manifest_clean.parquet", index=False)
    with pytest.raises(ValueError, match="caption"):
        make_commfor_500k_open_images.main(["--big", str(tmp_path / "big"), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()

