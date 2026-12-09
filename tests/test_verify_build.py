"""scripts/verify_build.py on a made-up data folder laid out like the real one."""

import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

import make_commfor_500k
import make_commfor_eval
import make_commfor_subset
import rebuild_from_originals
import verify_build
from aigi import build
from helpers import PER_FILE, encoded, original_bytes, picture, small_index_row

SMALL_N, BIG_N = 60, 90  # the made-up training sets, in place of 50,000 and 500,000
ON_DISK = ["commfor_small", "commfor_eval", "v2_500k", "v2/commfor_small", "v2/commfor_eval"]  # no openfake


@pytest.fixture(autouse=True)
def tiny_sizes(monkeypatch):
    monkeypatch.setattr(verify_build, "SMALL_N", SMALL_N)
    monkeypatch.setattr(verify_build, "BIG_N", BIG_N)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """A data folder built by the real scripts' own functions from made-up originals."""
    root = tmp_path_factory.mktemp("repo")
    data = root / "data"

    # The training set's originals, its index, and the first version of the 50K set.
    originals = data / "originals" / "commfor_small" / "data"
    small = data / "commfor_small"
    originals.mkdir(parents=True)
    (small / "images").mkdir(parents=True)
    raws, index = {}, []
    for file_no in range(2):
        rows = [original_bytes(file_no * PER_FILE + row) for row in range(PER_FILE)]
        pq.write_table(pa.table({"image_data": rows}), originals / f"HFCF_small_{file_no}.parquet")
        for row, raw in enumerate(rows):
            index.append(small_index_row(file_no, row, raw))
            raws[index[-1]["id"]] = raw
    index = pd.DataFrame(index)
    index.to_parquet(small / "index.parquet", index=False)
    chosen = build.select_subset(index, SMALL_N, seed=0)
    records = [make_commfor_subset.preprocess(raws[row.id], row, small, seed=0) for row in chosen.itertuples()]
    pd.DataFrame(records).sort_values("id").to_parquet(small / "manifest_50000.parquet", index=False)

    # Eval's originals, in files of several row groups, and the first version of the test set.
    originals = data / "originals" / "commfor_eval" / "data"
    eval_dir = data / "commfor_eval"
    originals.mkdir(parents=True)
    (eval_dir / "images").mkdir(parents=True)
    records = []
    for file_no in range(2):
        rows = []
        for row in range(12):
            height = {3: 240, 7: 200}.get(row, 300)  # one kept whole on that side, one too small to use
            raw = encoded(picture(1000 + file_no * 12 + row, 330, height), "JPEG" if row % 2 else "PNG")
            rows.append({"image_data": raw, "label": row % 2, "model_name": f"generator-{row % 3}",
                         "architecture": "LatDiff", "real_source": "coco"})  # fmt: skip
        pq.write_table(pa.Table.from_pylist(rows), originals / f"CompEval-{file_no:05d}-of-00413.parquet", row_group_size=5)
        for row, meta in enumerate(rows):
            image_id = f"cfe-{file_no:03d}-{row:03d}"
            records.append(make_commfor_eval.preprocess(meta.pop("image_data"), image_id, meta, eval_dir))
    rows = pd.DataFrame(records)
    manifest = rows[rows["skip_reason"].isna()].drop(columns="skip_reason").sort_values("id")
    manifest = manifest.astype({column: int for column in ["label", "width", "height", "bytes", "crop_x", "crop_y"]})
    manifest.to_parquet(eval_dir / "manifest.parquet", index=False)

    # The rebuilt data and the 500K set, by the scripts themselves. They find ./data from the working folder.
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        for name in ("commfor_small", "commfor_eval"):
            rebuild_from_originals.main([name, "--workers", "1"])
        make_commfor_500k.main(["--n", str(BIG_N), "--workers", "1"])
    return data


def check(data, *args):
    return verify_build.main(["--data", str(data), "--n", "1000", *args])


def report_of(data, name):
    return json.loads((data / name / "BUILD.json").read_text())


def test_every_dataset_on_disk_is_reproduced(data, capsys):
    assert check(data) == 0
    printed = capsys.readouterr().out
    assert "openfake: skipped" in printed
    assert "5 datasets checked, 5 fully reproduced" in printed
    for name in ON_DISK:
        report = report_of(data, name)
        rebuild = report["rebuild"]
        assert rebuild["differences"] == []
        assert rebuild["files_identical"] == rebuild["files_compared"] > 0
        assert report["selection"].startswith(("reproduced", "not needed"))


def test_every_stored_file_of_a_sampled_image_is_compared(data):
    check(data)
    manifest = pd.read_parquet(data / "v2" / "commfor_small" / "manifest_clean.parquet")
    n_practice = int((manifest["split"] == "practice").sum())
    assert n_practice > 0
    # A train image is stored once. A practice image is stored under each of the four conditions.
    assert report_of(data, "v2/commfor_small")["rebuild"]["files_compared"] == SMALL_N + 3 * n_practice
    eval_rows = len(pd.read_parquet(data / "commfor_eval" / "manifest.parquet"))
    assert eval_rows == 22  # 24 originals, two under 224 pixels
    assert report_of(data, "v2/commfor_eval")["rebuild"]["files_compared"] == 4 * eval_rows
    # The 500K check covers the images built into its own folder. The 50K ones are checked where they sit.
    big = pd.read_parquet(data / "v2_500k" / "manifest_clean.parquet")
    assert report_of(data, "v2_500k")["rebuild"]["images_rebuilt"] == int(big["path"].str.startswith("images/").sum())


def test_build_json_names_the_script_the_arguments_and_the_manifests(data):
    check(data)
    report = report_of(data, "v2_500k")
    assert report["built_by"] == {"script": "scripts/make_commfor_500k.py", "arguments": f"--n {BIG_N} --seed 0"}
    assert report_of(data, "v2/commfor_eval")["built_by"]["arguments"] == "commfor_eval --seed 0"
    assert report_of(data, "commfor_eval")["built_by"] == {"script": "scripts/make_commfor_eval.py", "arguments": "--seed 0"}
    assert report["checked_with"]["commit"] == verify_build.git("rev-parse", "HEAD").stdout.strip()
    assert set(report["checked_with"]) >= {"commit_is_on_origin_main", "uncommitted_changes_in_scripts_or_src", "pillow", "date"}

    path = data / "v2_500k" / "manifest_clean.parquet"
    summary = report["manifests"]["manifest_clean.parquet"]
    manifest = pd.read_parquet(path)
    assert summary["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert summary["rows"] == len(manifest) == sum(summary["rows_by_split_and_label"].values())
    assert summary["rows_by_split_and_label"]["train, fake"] == int(((manifest["split"] == "train") & (manifest["label"] == 1)).sum())
    assert sorted(report_of(data, "v2/commfor_eval")["manifests"]) == sorted(f"manifest_{c}.parquet" for c in rebuild_from_originals.CONDITIONS)


@pytest.fixture
def copy(data, tmp_path):
    """A copy of the data folder that a test may damage."""
    return shutil.copytree(data, tmp_path / "data")


def test_a_changed_and_a_missing_image_are_reported(copy, capsys):
    big = pd.read_parquet(copy / "v2_500k" / "manifest_clean.parquet")
    changed = big.loc[big["path"].str.startswith("images/"), "path"].iloc[0]
    Image.open(copy / "v2_500k" / changed).save(copy / "v2_500k" / changed, quality=60)  # same crop, encoded again
    eval_id = pd.read_parquet(copy / "commfor_eval" / "manifest.parquet")["id"].iloc[0]
    (copy / "commfor_eval" / "images" / f"{eval_id}.jpg").unlink()
    wrong_crop = copy / "v2" / "commfor_eval" / "images" / "jpeg50" / f"{eval_id}.jpg"
    Image.open(wrong_crop).crop((0, 0, 200, 200)).save(wrong_crop, quality=95)

    assert check(copy) == 1
    assert "Not reproduced: commfor_eval, v2_500k, v2/commfor_eval" in capsys.readouterr().out
    (found,) = report_of(copy, "v2_500k")["rebuild"]["differences"]
    assert found["file"] == changed and found["difference"].startswith("pixels differ by at most")
    (found,) = report_of(copy, "commfor_eval")["rebuild"]["differences"]
    assert found == {"id": eval_id, "file": f"images/{eval_id}.jpg", "difference": "the stored file is missing"}
    (found,) = report_of(copy, "v2/commfor_eval")["rebuild"]["differences"]
    assert found["file"] == f"images/jpeg50/{eval_id}.jpg"
    assert found["difference"] == "sizes differ: stored 200x200, rebuilt 256x256"
    rebuild = report_of(copy, "v2/commfor_eval")["rebuild"]
    assert rebuild["files_identical"] == rebuild["files_compared"] - 1
    assert report_of(copy, "v2/commfor_small")["rebuild"]["differences"] == []  # untouched


def test_a_manifest_that_disagrees_with_the_rebuild_is_reported(copy):
    path = copy / "v2" / "commfor_small" / "manifest_clean.parquet"
    manifest = pd.read_parquet(path)
    manifest.loc[0, "crop_x"] += 1
    manifest.to_parquet(path, index=False)
    assert check(copy, "--datasets", "v2/commfor_small") == 1
    (found,) = report_of(copy, "v2/commfor_small")["rebuild"]["differences"]
    assert found["id"] == manifest.loc[0, "id"] and found["file"] == "the manifest"
    assert found["difference"].startswith("crop_x is ")


def test_other_build_arguments_do_not_give_the_manifest(data, monkeypatch, capsys):
    monkeypatch.setattr(verify_build, "SMALL_N", 40)  # not the size the made-up set was built with
    assert check(data, "--datasets", "commfor_small") == 1
    selection = report_of(data, "commfor_small")["selection"]
    assert selection.startswith("DIFFERS: select_subset(index, 40, seed=0) leaves out 20 manifest rows")
    assert report_of(data, "commfor_small")["rebuild"]["differences"] == []  # the images themselves still match


def test_an_absolute_manifest_path_is_reported_and_the_stored_file_is_kept(copy):
    folder = copy / "commfor_eval"
    manifest = pd.read_parquet(folder / "manifest.parquet")
    stored = folder / manifest.loc[0, "path"]
    before = stored.read_bytes()
    manifest.loc[0, "path"] = str(stored)  # what a manifest built with absolute paths holds
    manifest.to_parquet(folder / "manifest.parquet", index=False)

    assert check(copy, "--datasets", "commfor_eval") == 1
    assert stored.read_bytes() == before  # not overwritten by the rebuild and not removed
    rebuild = report_of(copy, "commfor_eval")["rebuild"]
    assert rebuild["differences"] == [
        {"id": manifest.loc[0, "id"], "file": str(stored), "difference": "not rebuilt: the manifest path is not relative to the dataset's folder"}
    ]  # fmt: skip
    assert rebuild["files_identical"] == rebuild["files_compared"] == len(manifest) - 1  # every other image still checks


def test_leaves_its_folder():
    assert verify_build.leaves_its_folder("/data/commfor_eval/images/a.jpg")
    assert verify_build.leaves_its_folder("../v2/commfor_small/images/a.jpg")
    assert not verify_build.leaves_its_folder("images/clean/a.jpg")


def test_a_dataset_that_is_not_here_is_skipped(tmp_path, capsys):
    assert verify_build.main(["--data", str(tmp_path)]) == 1  # nothing checked is not a pass
    printed = capsys.readouterr().out
    assert printed.count("skipped") == 7 and "0 datasets checked" in printed


# ---- the parts


def test_read_originals_gives_the_wanted_rows_across_row_groups(tmp_path):
    values = [bytes([i]) * 3 for i in range(23)]
    pq.write_table(pa.table({"image_data": values, "other": list(range(23))}), tmp_path / "plain.parquet", row_group_size=5)
    got = dict(verify_build.read_originals(tmp_path / "plain.parquet", "image_data", {0, 4, 5, 17, 22}))
    assert got == {row: values[row] for row in (0, 4, 5, 17, 22)}
    assert dict(verify_build.read_originals(tmp_path / "plain.parquet", "image_data", {99})) == {}  # no such row


def test_read_originals_unwraps_openfakes_image_struct(tmp_path):
    images = [{"bytes": bytes([i]) * 2, "path": f"{i}.png"} for i in range(8)]
    pq.write_table(pa.table({"image": images}), tmp_path / "struct.parquet", row_group_size=3)
    assert dict(verify_build.read_originals(tmp_path / "struct.parquet", "image", {2, 6})) == {2: b"\x02\x02", 6: b"\x06\x06"}


def test_compare_files(tmp_path):
    img = picture(0, 256, 256)
    img.save(tmp_path / "a.jpg", quality=95)
    img.save(tmp_path / "same.jpg", quality=95)
    img.save(tmp_path / "other_quality.jpg", quality=90)
    img.crop((0, 0, 256, 224)).save(tmp_path / "other_size.jpg", quality=95)
    assert verify_build.compare_files(tmp_path / "a.jpg", tmp_path / "same.jpg") is None
    assert verify_build.compare_files(tmp_path / "none.jpg", tmp_path / "a.jpg") == "the stored file is missing"
    assert verify_build.compare_files(tmp_path / "other_size.jpg", tmp_path / "a.jpg") == "sizes differ: stored 256x224, rebuilt 256x256"
    assert verify_build.compare_files(tmp_path / "other_quality.jpg", tmp_path / "a.jpg").startswith("pixels differ by at most")


def test_the_sample_is_drawn_from_a_limited_number_of_original_files():
    rows = pd.DataFrame({"id": [f"cfs-{file_no:03d}-{row:04d}" for file_no in range(10) for row in range(30)]})
    sample, n_files = verify_build.draw_sample(rows, n=50, seed=0, max_files=3)
    assert n_files == 3 and len(sample) == 50 and sample["file"].nunique() == 3
    assert sample["id"].tolist() == [f"cfs-{file_no:03d}-{row:04d}" for file_no, row in zip(sample["file"], sample["row"])]
    pd.testing.assert_frame_equal(sample, verify_build.draw_sample(rows, n=50, seed=0, max_files=3)[0])
    everything, n_files = verify_build.draw_sample(rows, n=1000, seed=0, max_files=0)
    assert n_files == 10 and len(everything) == 300  # no limit, and never more rows than there are


def test_compare_fields_treats_an_empty_quality_as_equal_and_skips_absent_columns():
    row = next(pd.DataFrame({"id": ["a"], "jpeg_quality": [np.nan], "crop_x": [3]}).itertuples())
    assert verify_build.compare_fields({"jpeg_quality": None, "crop_x": 3, "sha256": "not in this manifest"}, row) == []
    assert verify_build.compare_fields({"crop_x": 4}, row) == ["crop_x is 3 in the manifest and 4 rebuilt"]
