"""Whole scripts run on made-up data: the 500K manifest, scoring a run, drawing the figures."""

import hashlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

import make_commfor_500k
import make_figures
import score_v2
from aigi import build, evaluate
from aigi.models import create_model
from helpers import encoded, opened, picture
from rebuild_from_originals import resize_and_crop, with_shared_history

# ---- make_commfor_500k.py

PER_FILE = 52  # images in each made-up original file


def original_bytes(i):
    """One made-up original. Formats and sizes vary, and two in each file are under 256 pixels."""
    rng = np.random.default_rng(i)
    width, height = (int(side) for side in rng.integers(256, 420, 2))
    if i % PER_FILE >= PER_FILE - 2:
        height = 200
    img = picture(i, width, height)
    if i % 3 == 0:
        return encoded(img, "PNG")
    return encoded(img, "JPEG", quality=75 if i % 3 == 1 else 90)


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory):
    """Two original files, the dataset's index, and a small rebuilt set made the way the 50K set was."""
    root = tmp_path_factory.mktemp("commfor")
    originals = root / "originals" / "data"
    originals.mkdir(parents=True)
    raws, index = {}, []
    for file_no in range(2):
        rows = [original_bytes(file_no * PER_FILE + row) for row in range(PER_FILE)]
        pq.write_table(pa.table({"image_data": rows}), originals / f"HFCF_small_{file_no}.parquet")
        for row, raw in enumerate(rows):
            image_id = f"cfs-{file_no:03d}-{row:04d}"
            raws[image_id] = raw
            width, height = opened(raw).size
            label = row % 2
            # Reals are grouped by source and fakes by architecture, as in make_commfor_subset.py.
            model_name = ("coco" if row % 5 else "ffhq") if label == 0 else f"generator-{row % 4}"
            architecture = "Real" if label == 0 else ("LatDiff" if row % 5 else "GAN")
            index.append(
                {"label": label, "architecture": architecture, "model_name": model_name, "file": file_no, "row": row,
                 "width": width, "height": height, "id": image_id, "group": model_name if label == 0 else architecture}
            )  # fmt: skip
    index = pd.DataFrame(index)
    index.to_parquet(root / "index.parquet", index=False)

    small_dir = root / "v2" / "commfor_small"
    (small_dir / "images" / "clean").mkdir(parents=True)
    rows = []
    for row in build.select_subset(index, 60, seed=0).itertuples():
        raw = raws[row.id]
        crop, x, y = resize_and_crop(with_shared_history(raw), row.id, row.split, seed=0)
        crop.save(small_dir / "images" / "clean" / f"{row.id}.jpg", quality=95)
        rows.append(
            {"id": row.id, "dataset": "commfor_small", "split": row.split, "label": row.label,
             "generator": row.model_name, "architecture": row.architecture,
             **build.describe_original(raw, opened(raw)), "crop_x": x, "crop_y": y,
             "path": f"images/clean/{row.id}.jpg"}
        )  # fmt: skip
    pd.DataFrame(rows).to_parquet(small_dir / "manifest_clean.parquet", index=False)
    return root, raws


def build_500k(root, out):
    make_commfor_500k.main(
        ["--n", "90", "--out", str(out), "--workers", "1", "--index", str(root / "index.parquet"),
         "--small", str(root / "v2" / "commfor_small"), "--originals", str(root / "originals")]
    )  # fmt: skip
    return pd.read_parquet(out / "manifest_clean.parquet")


def test_500k_manifest_carries_the_original_file_columns(tiny_dataset):
    root, raws = tiny_dataset
    out = root / "v2_500k"
    manifest = build_500k(root, out)
    small = pd.read_parquet(root / "v2" / "commfor_small" / "manifest_clean.parquet")

    # The 50K manifest's columns, in its order and with its types.
    assert list(manifest.columns) == list(small.columns)
    assert manifest.dtypes.to_dict() == small.dtypes.to_dict()
    assert manifest["id"].is_unique
    assert manifest["split"].value_counts().to_dict() == {"train": 86, "practice": 2}
    # The practice split is the 50K set's own, not the larger one the 90-image selection would give.
    assert set(manifest.loc[manifest["split"] == "practice", "id"]) == set(small.loc[small["split"] == "practice", "id"])

    # Every row describes its own original, and its image is the crop that corner names.
    for row in manifest.itertuples():
        raw = raws[row.id]
        described = build.describe_original(raw, opened(raw))
        assert (row.orig_format, row.width, row.height, row.bytes) == tuple(described[c] for c in ["orig_format", "width", "height", "bytes"])
        assert row.sha256 == hashlib.sha256(raw).hexdigest()
        assert (row.jpeg_quality == described["jpeg_quality"]) or (np.isnan(row.jpeg_quality) and described["jpeg_quality"] is None)
        crop, x, y = resize_and_crop(with_shared_history(raw), row.id, row.split, seed=0)
        assert (row.crop_x, row.crop_y) == (x, y)
        assert np.array_equal(np.asarray(Image.open(out / row.path)), np.asarray(opened(encoded(crop, "JPEG", quality=95))))
    assert set(manifest["orig_format"]) == {"PNG", "JPEG"}
    assert set(manifest["jpeg_quality"].dropna()) == {75.0, 90.0}

    # The rows of the 50K set are carried over unchanged, apart from where their image is.
    carried = manifest[manifest["id"].isin(small["id"])].set_index("id").drop(columns="path")
    pd.testing.assert_frame_equal(carried.sort_index(), small.set_index("id").drop(columns="path").sort_index())


def test_500k_rows_keep_the_order_the_script_always_wrote(tiny_dataset):
    """Training reads the manifest in row order, so adding columns must not move a row."""
    root, _ = tiny_dataset
    manifest = build_500k(root, root / "v2_500k")
    chosen = build.select_subset(pd.read_parquet(root / "index.parquet"), 90, seed=0)
    small = pd.read_parquet(root / "v2" / "commfor_small" / "manifest_clean.parquet")
    expected = [*chosen.loc[chosen["split"] == "train", "id"], *small.loc[small["split"] == "practice", "id"]]
    assert manifest["id"].tolist() == expected


def test_a_folder_built_by_the_older_script_gets_the_columns_without_a_rebuild(tiny_dataset):
    root, _ = tiny_dataset
    out = root / "v2_500k_old"
    fresh = build_500k(root, out)
    # Put the folder in the state the older script left: a ".done" marker per file, no tables.
    for part in (out / "parts").glob("*.parquet"):
        part.with_suffix(".done").touch()
        part.unlink()
    (out / "manifest_clean.parquet").unlink()
    before = {path.name: (path.stat().st_mtime_ns, path.read_bytes()) for path in (out / "images").iterdir()}
    again = build_500k(root, out)
    pd.testing.assert_frame_equal(again, fresh)
    after = {path.name: (path.stat().st_mtime_ns, path.read_bytes()) for path in (out / "images").iterdir()}
    assert after == before  # no image was written again


def test_500k_stops_when_an_original_cannot_be_described(tiny_dataset):
    root, _ = tiny_dataset
    out = root / "v2_500k_broken"
    build_500k(root, out)
    part = sorted((out / "parts").glob("*.parquet"))[0]
    pd.read_parquet(part).iloc[1:].to_parquet(part, index=False)  # one image's row is gone
    with pytest.raises(ValueError, match="1 train rows have no description"):
        build_500k(root, out)


# ---- scoring a run: `taught` is read from its config


def make_run(folder, **extra):
    """A run folder with an untrained Atto, as aigi.train leaves it."""
    folder.mkdir(parents=True)
    torch.manual_seed(0)
    torch.save({"model": create_model("atto", pretrained=False).state_dict()}, folder / "checkpoint.pt")
    config = {"run_id": folder.name, "git_commit": "0000000", "model": "atto", "seed": 0, **extra}
    OmegaConf.save(OmegaConf.create(config), folder / "config.yaml")
    return folder


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    """A taught run and a run from before the config had `taught`, scored by both scoring scripts."""
    root = tmp_path_factory.mktemp("scoring")
    data = root / "v2" / "commfor_small"
    (data / "images").mkdir(parents=True)
    rows = []
    for i in range(8):
        picture(i, 256, 256).save(data / "images" / f"{i}.jpg", quality=95)
        rows.append({"id": f"img-{i}", "split": "practice", "label": i % 2, "path": f"images/{i}.jpg"})
    for condition in score_v2.CONDITIONS:
        pd.DataFrame(rows).to_parquet(data / f"manifest_{condition}.parquet", index=False)

    runs = [make_run(root / "runs" / "taught-atto-s0", taught=True), make_run(root / "runs" / "old-atto-s0")]
    for run in runs:
        overrides = {"manifest": str(data / "manifest_clean.parquet"), "conditions": ["clean", "jpeg50"],
                     "device": "cpu", "n_bootstrap": 20, "results_dir": str(root / "results")}  # fmt: skip
        evaluate.evaluate(run, OmegaConf.merge(OmegaConf.create(evaluate.DEFAULTS), overrides))
        score_v2.main([str(run), "--data", str(root / "v2"), "--results-dir", str(root / "results_v2"),
                       "--test-sets", "practice", "--num-workers", "0"])  # fmt: skip
    return root


@pytest.mark.parametrize("results_dir, n_conditions", [("results", 2), ("results_v2", 4)])
def test_taught_reaches_the_results_table(scored, results_dir, n_conditions):
    results = pd.read_parquet(scored / results_dir / "results.parquet")
    assert len(results) == 2 * n_conditions
    assert results["taught"].dtype == bool
    assert results.groupby("run_id")["taught"].unique().map(list).to_dict() == {
        "taught-atto-s0": [True],
        "old-atto-s0": [False],
    }


def test_scores_have_one_row_per_image_and_condition(scored):
    scores = pd.read_parquet(scored / "results_v2" / "scores.parquet")
    assert len(scores) == 2 * 4 * 8
    assert not scores.duplicated(["run_id", "test_set", "condition", "id"]).any()


# ---- make_figures.py: the 500K figures from one command


def ladder_results(run_ids, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for run_id in run_ids:
        model = next(m for m in make_figures.MODELS if f"-{m}-" in run_id)
        for test_set in make_figures.TEST_SETS:
            for condition in make_figures.CONDITIONS:
                rows.append(
                    {"run_id": run_id, "model": model, "taught": False, "test_set": test_set, "condition": condition,
                     "auroc": rng.uniform(0.6, 0.99), "fpr": rng.uniform(0, 0.5), "fnr": rng.uniform(0, 0.5)}
                )  # fmt: skip
    return pd.DataFrame(rows)


@pytest.fixture
def ladder_tables(tmp_path):
    """The 500K ladder as it sits on the Drive: one table with all four models at 1e-4, one with Base at 5e-5."""
    seeds = range(3)
    first = [f"big500k-{model}-s{seed}" for model in make_figures.MODELS for seed in seeds]
    second = [f"fix-big500k-base-s{seed}-lr5e5" for seed in seeds] + [f"fix-v2-base-s{seed}-lr5e5" for seed in seeds]
    ladder_results(first, seed=0).to_parquet(tmp_path / "500k.parquet", index=False)
    ladder_results(second, seed=1).to_parquet(tmp_path / "base_lr5e5.parquet", index=False)
    return tmp_path


def test_the_500k_figures_draw_from_one_command(ladder_tables):
    out = ladder_tables / "figures"
    make_figures.main(
        ["--rebuilt", "--out", str(out),
         "--results", str(ladder_tables / "500k.parquet"), str(ladder_tables / "base_lr5e5.parquet"),
         "--prefix", "big500k-atto-", "big500k-pico-", "big500k-nano-", "fix-big500k-base-"]
    )  # fmt: skip
    drawn = sorted(path.name for path in out.iterdir())
    # No versions figure: that one compares the 50K ladder's two versions of the data.
    assert drawn == ["figure1_accuracy_per_cost.png", "figure2_full_grid.png", "figure5_error_rates.png"]
    assert all(Image.open(out / name).size[0] > 1000 for name in drawn)


def test_a_prefix_that_matches_no_run_stops_with_a_message(ladder_tables):
    with pytest.raises(SystemExit, match="no untaught run with prefix nothing-"):
        make_figures.main(["--rebuilt", "--out", str(ladder_tables / "figures"), "--prefix", "nothing-",
                           "--results", str(ladder_tables / "500k.parquet")])  # fmt: skip
