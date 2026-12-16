"""The functions in scripts/ that need no data: no image folder, no model weights, no network."""

import hashlib
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf
from PIL import Image

import equalize_jpeg_history
import fill_thresholds
import harness_check
import jpeg_history_test
import make_commfor_eval
import make_commfor_subset
import make_fake_data
import make_figures
import make_openfake
import metadata_classifier
import rebuild_from_originals
import shrink_factor_check
import teacher_logits
from aigi import build, evaluate
from helpers import encoded, opened, picture, pixels

# ---- fill_thresholds.py


def scores_table():
    """One run. Its 100 clean practice reals score 0 to 99. A test set has 4 reals and 4 fakes."""
    practice = pd.DataFrame(
        {"run_id": "r", "test_set": "practice", "condition": "clean", "label": 0, "score": np.arange(100.0)}
    )
    test = pd.DataFrame(
        {"run_id": "r", "test_set": "commfor_eval", "condition": "jpeg50",
         "label": [0, 0, 0, 0, 1, 1, 1, 1], "score": [10.0, 50.0, 95.0, 99.0, 0.0, 94.0, 96.0, 200.0]}
    )  # fmt: skip
    return pd.concat([practice, test], ignore_index=True)


def test_threshold_is_the_score_5_percent_of_clean_practice_reals_exceed():
    assert fill_thresholds.thresholds(scores_table())["r"] == pytest.approx(94.05)


def test_threshold_ignores_fakes_damaged_images_and_other_test_sets():
    scores = scores_table()
    extra = pd.DataFrame(
        {"run_id": "r", "test_set": ["practice", "practice", "commfor_eval"],
         "condition": ["clean", "jpeg50", "clean"], "label": [1, 0, 0], "score": 1e6}
    )  # fmt: skip
    with_extra = pd.concat([scores, extra], ignore_index=True)
    assert fill_thresholds.thresholds(with_extra)["r"] == pytest.approx(94.05)


def test_error_rates_at_the_runs_threshold():
    scores = scores_table()
    rates = fill_thresholds.error_rates(scores, fill_thresholds.thresholds(scores))
    practice = rates.loc[("r", "practice", "clean")]
    assert practice["fpr"] == pytest.approx(0.05)
    assert np.isnan(practice["fnr"])  # the practice rows here are all real
    test = rates.loc[("r", "commfor_eval", "jpeg50")]
    assert test["threshold"] == pytest.approx(94.05)
    assert test["fpr"] == 0.5  # reals at 95 and 99 are called fake
    assert test["fnr"] == 0.5  # fakes at 0 and 94 are called real


def test_a_run_with_no_clean_practice_scores_gets_no_rates():
    scores = scores_table()
    scores = scores[scores["test_set"] != "practice"]
    assert fill_thresholds.error_rates(scores, fill_thresholds.thresholds(scores)).empty


# ---- jpeg_history_test.py


def test_arrival_format():
    assert jpeg_history_test.arrival_format(float("nan")) == "not JPEG"
    assert jpeg_history_test.arrival_format(75) == "JPEG q75"
    assert jpeg_history_test.arrival_format(60) == "JPEG below q75"
    assert jpeg_history_test.arrival_format(90) == "JPEG above q75"


def test_reals_are_grouped_by_source_and_fakes_by_format():
    manifest = pd.DataFrame(
        {"label": [0, 0, 1, 1], "generator": ["g1", "g2", "g1", "g2"],
         "real_source": ["coco", "ffhq", "coco", "ffhq"], "jpeg_quality": [75, np.nan, np.nan, 90]}
    )  # fmt: skip
    assert list(jpeg_history_test.group_of(manifest)) == [
        "real, coco, JPEG q75", "real, ffhq, not JPEG", "fake, not JPEG", "fake, JPEG above q75",
    ]  # fmt: skip
    # OpenFake has no `real_source` column. Its reals' source is in `generator`.
    openfake = jpeg_history_test.group_of(manifest.drop(columns="real_source"))
    assert list(openfake[:2]) == ["real, g1, JPEG q75", "real, g2, not JPEG"]


def test_jpeg75_is_one_pass_at_quality_75_with_420_chroma():
    img = picture(0)
    expected = opened(encoded(img, "JPEG", quality=75, subsampling=2))
    out = jpeg_history_test.jpeg75(img)
    assert out.size == img.size
    assert np.array_equal(pixels(out), pixels(expected))
    assert build.estimate_jpeg_quality(out) == 75


def test_called_fake_table():
    manifest = pd.DataFrame(
        {"id": list("abcd"), "label": [0, 0, 1, 1], "generator": ["coco", "coco", "g", "g"],
         "jpeg_quality": [75, 75, np.nan, np.nan]}
    )  # fmt: skip
    scores = pd.DataFrame(
        {"run_id": "r", "condition": ["clean"] * 4 + ["jpeg75"] * 4, "id": list("abcd") * 2,
         "score": [1.0, -1.0, 2.0, 3.0, -1.0, -1.0, 2.0, -3.0]}
    )  # fmt: skip
    table = jpeg_history_test.called_fake_table(scores, manifest)
    reals, fakes = "real, coco, JPEG q75 (n=2)", "fake, not JPEG (n=2)"
    assert table.loc[reals, ("r", "clean")] == 0.5
    assert table.loc[reals, ("r", "jpeg75")] == 0.0
    assert table.loc[fakes, ("r", "clean")] == 1.0
    assert table.loc[fakes, ("r", "jpeg75")] == 0.5


# ---- harness_check.py


def test_first_version_data_gets_the_damage_added_when_scored():
    first = "data/commfor_eval/manifest.parquet"
    assert harness_check.manifest_for("jpeg50", first) == (Path(first), "jpeg50")


def test_rebuilt_data_is_scored_as_stored_from_each_conditions_manifest():
    manifest, damage = harness_check.manifest_for("jpeg50", "unused.parquet", rebuilt="data/v2/openfake")
    assert manifest == Path("data/v2/openfake/manifest_jpeg50.parquet")
    assert damage == "clean"


def test_is_paired():
    like_eval = pd.DataFrame({"generator": ["a", "a", "b", "b"], "label": [0, 1, 0, 1]})
    like_openfake = pd.DataFrame({"generator": ["imagenet", "a", "b"], "label": [0, 1, 1]})
    assert harness_check.is_paired(like_eval)
    assert not harness_check.is_paired(like_openfake)


def test_per_generator_metrics():
    scored = pd.DataFrame(
        {"generator": ["a"] * 4 + ["b"] * 4, "label": [0, 0, 1, 1] * 2,
         "score": [-2.0, -1.0, 1.0, 2.0, -1.0, 1.0, -1.0, 1.0]}
    )  # fmt: skip
    table = harness_check.per_generator(scored).set_index("generator")
    # a is separated perfectly. b's scores say nothing about its labels.
    assert table.loc["a"].to_dict() == {"n": 4, "average_precision": 1.0, "accuracy": 1.0, "auroc": 1.0}
    assert table.loc["b"].to_dict() == {"n": 4, "average_precision": 0.5, "accuracy": 0.5, "auroc": 0.5}


# ---- make_figures.py


def results_table(run_ids, taught=False, auroc=0.8):
    """Every test set and condition for each run. A run id is '<anything>-<model>-s<seed>...'."""
    rows = []
    for run_id in run_ids:
        model = next(m for m in make_figures.MODELS if f"-{m}-" in run_id)
        for test_set in make_figures.TEST_SETS:
            for condition in make_figures.CONDITIONS:
                rows.append(
                    {"run_id": run_id, "model": model, "taught": taught, "test_set": test_set,
                     "condition": condition, "auroc": auroc, "fpr": 0.05, "fnr": 0.3}
                )  # fmt: skip
    return pd.DataFrame(rows)


def test_ladder_means_over_the_seeds():
    results = pd.concat(
        [results_table(["v2-atto-s0"], auroc=0.70), results_table(["v2-atto-s1"], auroc=0.80),
         results_table(["v2-atto-s2"], auroc=0.90)]
    )  # fmt: skip
    row = make_figures.ladder_means(results, prefix="v2-").loc[("practice", "clean", "atto")]
    assert row["mean"] == pytest.approx(0.80)
    assert (row["min"], row["max"], row["count"]) == (0.70, 0.90, 3)


def test_ladder_means_takes_several_prefixes_and_drops_taught_runs():
    results = pd.concat(
        [
            results_table(["big500k-atto-s0", "big500k-base-s0"], auroc=0.70),
            results_table(["fix-big500k-base-s0-lr5e5"], auroc=0.90),
            results_table(["big500koi-atto-s0"], auroc=0.10),  # another ladder
            results_table(["big500k-atto-s9"], taught=True, auroc=0.10),
        ]
    )
    means = make_figures.ladder_means(results, prefix=["big500k-atto-", "fix-big500k-base-"])
    assert means.loc[("practice", "clean", "atto"), "mean"] == pytest.approx(0.70)
    assert means.loc[("practice", "clean", "atto"), "count"] == 1
    assert means.loc[("practice", "clean", "base"), "mean"] == pytest.approx(0.90)  # not the 1e-4 Base


def test_read_results_joins_tables_and_refuses_a_run_scored_twice(tmp_path):
    results_table(["big500k-atto-s0"]).to_parquet(tmp_path / "a.parquet")
    results_table(["fix-big500k-base-s0-lr5e5"]).to_parquet(tmp_path / "b.parquet")
    both = make_figures.read_results([tmp_path / "a.parquet", tmp_path / "b.parquet"])
    assert set(both["run_id"]) == {"big500k-atto-s0", "fix-big500k-base-s0-lr5e5"}
    with pytest.raises(ValueError, match="big500k-atto-s0"):
        make_figures.read_results([tmp_path / "a.parquet", tmp_path / "a.parquet"])


def test_read_results_reads_a_table_saved_as_csv(tmp_path):
    table = pd.DataFrame({"run_id": ["a", "b"], "test_set": "commfor_eval", "condition": "clean", "auroc": [0.7, 0.8]})
    table.to_csv(tmp_path / "ladder.csv", index=False)
    table.to_parquet(tmp_path / "ladder.parquet")
    pd.testing.assert_frame_equal(make_figures.read_results([tmp_path / "ladder.csv"]), make_figures.read_results([tmp_path / "ladder.parquet"]))


def test_missing_cells():
    whole = make_figures.ladder_means(results_table([f"v2-{m}-s0" for m in make_figures.MODELS]), prefix="v2-")
    assert make_figures.missing_cells(whole) == []
    no_base = make_figures.ladder_means(results_table(["v2-atto-s0", "v2-pico-s0", "v2-nano-s0"]), prefix="v2-")
    missing = make_figures.missing_cells(no_base)
    assert len(missing) == 12 and all(model == "base" for _, _, model in missing)


def test_seeds_text():
    assert make_figures.seeds_text(pd.DataFrame({"count": [3, 3]})) == "3 seeds"
    assert make_figures.seeds_text(pd.DataFrame({"count": [1, 3]})) == "1 to 3 seeds"


def test_spread_labels_keeps_a_gap_the_order_and_the_top():
    values = [0.90, 0.91, 0.60, 0.905]
    placed = make_figures.spread_labels(values, gap=0.03, top=0.995)
    by_height = sorted(placed)
    assert all(above - below >= 0.03 - 1e-12 for below, above in zip(by_height, by_height[1:]))
    assert max(placed) <= 0.995 + 1e-12
    assert np.argsort(placed).tolist() == np.argsort(values).tolist()
    assert make_figures.spread_labels([0.5, 0.7, 0.9], gap=0.03, top=0.995) == pytest.approx([0.5, 0.7, 0.9])


# ---- shrink_factor_check.py


def test_shrink_factor_is_the_short_side_over_256():
    manifest = pd.DataFrame({"width": [256, 512, 1024, 300], "height": [256, 768, 512, 1000]})
    assert shrink_factor_check.shrink_factor(manifest).tolist() == [1.0, 2.0, 2.0, 300 / 256]


def test_is_whole():
    shrink = pd.Series([1.0, 2.0, 2.37, 0.5, 3.0])
    assert shrink_factor_check.is_whole(shrink).tolist() == [True, True, False, False, True]


def test_source_of():
    eval_like = pd.DataFrame({"label": [0, 1], "generator": ["g", "g"], "real_source": ["coco", "coco"]})
    openfake_like = pd.DataFrame({"label": [0, 0, 1], "generator": ["imagenet", "docci", "flux"]})
    assert shrink_factor_check.source_of("commfor_eval", eval_like).tolist() == ["coco", "coco"]
    assert shrink_factor_check.source_of("openfake", openfake_like).tolist() == ["imagenet", "docci", "all"]
    assert shrink_factor_check.source_of("practice", openfake_like).tolist() == ["all", "all", "all"]


def test_raw_auroc_does_not_care_which_class_is_larger():
    manifest = pd.DataFrame({"label": [0, 0, 1, 1], "width": [256, 300, 600, 900], "height": 2000})
    assert shrink_factor_check.raw_auroc(manifest) == 1.0
    assert shrink_factor_check.raw_auroc(manifest.assign(label=1 - manifest["label"])) == 1.0


def test_share_by_bin_drops_small_bins(monkeypatch):
    monkeypatch.setattr(shrink_factor_check, "MIN_N", 2)
    scored = pd.DataFrame(
        {"label": [0, 0, 0, 0, 0], "source": "coco", "shrink": [1.0, 1.2, 2.0, 2.4, 5.0],
         "called_fake": [True, False, True, True, True]}
    )  # fmt: skip
    table = shrink_factor_check.share_by_bin(scored, by_source=True).set_index("bin")
    assert table.loc["<1.5", ["n", "share_fake"]].tolist() == [2, 0.5]
    assert table.loc["1.5-2.5", ["n", "share_fake"]].tolist() == [2, 1.0]
    assert ">=4.5" not in table.index  # one image only


# ---- rebuild_from_originals.py


def test_a_quality_75_jpeg_is_kept_as_it_is():
    raw = encoded(picture(0), "JPEG", quality=75)
    assert np.array_equal(pixels(rebuild_from_originals.with_shared_history(raw)), pixels(opened(raw)))


@pytest.mark.parametrize("fmt, options", [("PNG", {}), ("JPEG", {"quality": 92}), ("WEBP", {"quality": 80})])
def test_any_other_original_gets_one_pass_at_quality_75(fmt, options):
    raw = encoded(picture(0), fmt, **options)
    expected = opened(encoded(opened(raw).convert("RGB"), "JPEG", quality=75, subsampling=2))
    assert np.array_equal(pixels(rebuild_from_originals.with_shared_history(raw)), pixels(expected))


@pytest.mark.parametrize("split", ["train", "practice", "test"])
def test_resize_then_crop(split):
    img = picture(0, 900, 600)
    crop, x, y = rebuild_from_originals.resize_and_crop(img, "cfs-000-0001", split, seed=0)
    assert crop.size == (256, 256)
    assert (x, y) == build.crop_corner(900, 600, "cfs-000-0001", split, seed=0)
    resized = pixels(img.resize((384, 256), Image.Resampling.BILINEAR))
    assert np.array_equal(pixels(crop), resized[y : y + 256, x : x + 256])


def test_only_test_images_are_built_under_every_condition():
    assert rebuild_from_originals.conditions_for("train") == ["clean"]
    assert rebuild_from_originals.conditions_for("test") == ["clean", "jpeg50", "downscale", "social"]


# ---- make_commfor_eval.py (make_openfake.py crops with the same function)


def test_eval_file_name():
    assert make_commfor_eval.file_name(7) == "data/CompEval-00007-of-00413.parquet"


def test_eval_crop_is_the_center_256(tmp_path):
    raw = encoded(picture(0, 400, 300), "PNG")
    fields = make_commfor_eval.crop_and_save(raw, tmp_path / "a.jpg")
    assert (fields["crop_x"], fields["crop_y"]) == (72, 22)
    assert fields["sha256"] == hashlib.sha256(raw).hexdigest()
    assert list(fields) == build.ORIGINAL_FILE_COLUMNS
    saved = Image.open(tmp_path / "a.jpg")
    assert saved.size == (256, 256) and build.estimate_jpeg_quality(saved) == 95


def test_a_side_between_224_and_256_is_kept_whole(tmp_path):
    fields = make_commfor_eval.crop_and_save(encoded(picture(0, 400, 240)), tmp_path / "a.jpg")
    assert Image.open(tmp_path / "a.jpg").size == (256, 240)
    assert (fields["crop_x"], fields["crop_y"]) == (72, 0)


def test_a_side_under_224_is_refused(tmp_path):
    with pytest.raises(ValueError, match="under 224"):
        make_commfor_eval.crop_and_save(encoded(picture(0, 400, 200)), tmp_path / "a.jpg")


def test_a_bad_image_is_recorded_and_does_not_stop_the_run(tmp_path):
    (tmp_path / "images").mkdir()
    meta = {"label": 1, "model_name": "gen", "architecture": "LatDiff", "real_source": "coco"}
    good = make_commfor_eval.preprocess(encoded(picture(0)), "cfe-000-000", meta, tmp_path)
    bad = make_commfor_eval.preprocess(b"not an image", "cfe-000-001", meta, tmp_path)
    assert good["skip_reason"] is None and good["path"] == "images/cfe-000-000.jpg"
    assert (good["generator"], good["real_source"], good["split"]) == ("gen", "coco", "test")
    assert bad["skip_reason"] and "path" not in bad


# ---- make_commfor_subset.py

Row = namedtuple("Row", "id split label model_name architecture")


def test_subset_crop_is_seeded_for_train_and_centered_for_practice(tmp_path):
    (tmp_path / "images").mkdir()
    raw = encoded(picture(0, 400, 300), "JPEG", quality=75)
    train = make_commfor_subset.preprocess(raw, Row("cfs-000-0000", "train", 1, "gen", "LatDiff"), tmp_path, seed=0)
    again = make_commfor_subset.preprocess(raw, Row("cfs-000-0000", "train", 1, "gen", "LatDiff"), tmp_path, seed=0)
    practice = make_commfor_subset.preprocess(raw, Row("cfs-000-0001", "practice", 1, "gen", "LatDiff"), tmp_path, seed=0)
    assert (practice["crop_x"], practice["crop_y"]) == (72, 22)
    assert 0 <= train["crop_x"] <= 144 and 0 <= train["crop_y"] <= 44
    assert train == again
    assert (train["generator"], train["architecture"], train["jpeg_quality"]) == ("gen", "LatDiff", 75)
    assert Image.open(tmp_path / train["path"]).size == (256, 256)


def test_subset_skips_an_image_under_256(tmp_path, capsys):
    (tmp_path / "images").mkdir()
    row = Row("cfs-000-0002", "train", 0, "coco", "Real")
    assert make_commfor_subset.preprocess(encoded(picture(0, 400, 200)), row, tmp_path, seed=0) is None
    assert "400x200 is under 256" in capsys.readouterr().out


# ---- make_openfake.py


def openfake_index():
    models = ["flux"] * 30 + ["sdxl"] * 5 + ["imagenet"] * 60 + ["docci"] * 20
    labels = ["fake"] * 35 + ["real"] * 80
    return pd.DataFrame({"id": [f"openfake-00-{i:04d}" for i in range(115)], "label": labels, "model": models})


def test_openfake_sample_caps_each_generator_and_matches_reals_to_fakes():
    chosen = make_openfake.select(openfake_index(), per_generator=10, seed=0)
    # 10 flux and all 5 sdxl. The 15 reals are split 3 to 1, as imagenet and docci are in the index.
    assert chosen["model"].value_counts().to_dict() == {"imagenet": 11, "flux": 10, "sdxl": 5, "docci": 4}
    assert chosen["id"].is_unique


def test_openfake_sample_does_not_depend_on_the_order_of_the_index():
    index = openfake_index()
    shuffled = index.sample(frac=1, random_state=3)
    first = make_openfake.select(index, per_generator=10, seed=0)
    pd.testing.assert_frame_equal(first, make_openfake.select(shuffled, per_generator=10, seed=0))
    assert set(first["id"]) != set(make_openfake.select(index, per_generator=10, seed=1)["id"])


def test_a_second_openfake_sample_shares_no_image_with_the_first():
    index = openfake_index()
    first = make_openfake.select(index, per_generator=10, seed=0)
    second = make_openfake.select(index, per_generator=10, seed=1, exclude=first["id"])
    assert not set(first["id"]) & set(second["id"])
    # The first sample took all 5 sdxl, so sdxl has nothing left. The 10 reals are split
    # as what is left of imagenet (49) and docci (16) are.
    assert second["model"].value_counts().to_dict() == {"flux": 10, "imagenet": 8, "docci": 2}
    # Nothing excluded is the same draw as before.
    pd.testing.assert_frame_equal(make_openfake.select(index, 10, 0, exclude=[]), first)


def test_counts_left_after_an_exclusion():
    index = openfake_index()
    first = make_openfake.select(index, per_generator=10, seed=0)
    second = make_openfake.select(index, per_generator=10, seed=1, exclude=first["id"])
    left = make_openfake.counts_left(index, first["id"], second).set_index("model")
    assert left.loc["sdxl"].to_dict() == {"label": "fake", "in_split": 5, "excluded": 5, "left": 0, "drawn": 0}
    assert left.loc["flux"].to_dict() == {"label": "fake", "in_split": 30, "excluded": 10, "left": 20, "drawn": 10}
    assert left.loc["imagenet", "left"] == 49 and left.loc["docci", "left"] == 16
    assert left["drawn"].sum() == len(second)


def test_openfake_rows_are_read_from_originals_on_disk(tmp_path, monkeypatch):
    def no_download(*args, **kwargs):
        raise AssertionError("a file was downloaded")

    monkeypatch.setattr(make_openfake, "hf_hub_download", no_download)
    originals, out = tmp_path / "originals", tmp_path / "out"
    (originals / "core").mkdir(parents=True)
    (out / "images").mkdir(parents=True)
    (out / "parts").mkdir()
    images = [{"bytes": encoded(picture(i, 300, 280)), "path": f"{i}.png"} for i in range(7)]
    pq.write_table(pa.table({"image": images}), originals / make_openfake.file_name(0), row_group_size=3)
    wanted = pd.DataFrame({
        "id": ["openfake-00-0002", "openfake-00-0005"], "row": [2, 5], "label": ["fake", "real"],
        "model": ["flux", "docci"], "type": ["t", "t"], "release_date": ["2025", "2025"], "row_id": ["a", "b"],
    })
    assert make_openfake.process_file(0, wanted, out, originals) == "file 0: 2 images"
    part = pd.read_parquet(out / "parts" / "00.parquet")
    assert part["id"].tolist() == ["openfake-00-0002", "openfake-00-0005"] and part["skip_reason"].isna().all()
    # The crop is the center of the right original: row 2, not row 0.
    saved = np.asarray(Image.open(out / "images" / "openfake-00-0002.jpg"), dtype=int)
    want = np.asarray(picture(2, 300, 280).convert("RGB").crop((22, 12, 278, 268)), dtype=int)
    assert saved.shape == (256, 256, 3) and np.abs(saved - want).max() <= 8


def test_an_image_with_the_checksum_of_an_excluded_file_is_left_out(tmp_path):
    (tmp_path / "images").mkdir()
    row = SimpleNamespace(id="openfake-00-0007", label="fake", model="flux", type="t", release_date="2025", row_id="a")
    seen, new = encoded(picture(1, 300, 280)), encoded(picture(2, 300, 280))
    excluded_files = frozenset({hashlib.sha256(seen).hexdigest()})

    left_out = make_openfake.preprocess(seen, row, tmp_path, excluded_files)
    assert left_out["skip_reason"] == make_openfake.SAME_FILE and "path" not in left_out
    assert not (tmp_path / "images" / "openfake-00-0007.jpg").exists()

    kept = make_openfake.preprocess(new, row, tmp_path, excluded_files)
    assert kept["skip_reason"] is None and (tmp_path / kept["path"]).exists()
    # With nothing excluded, the first image is kept as before.
    assert make_openfake.preprocess(seen, row, tmp_path)["skip_reason"] is None


# ---- the smaller scripts


def test_crop_metadata_reads_the_file_header(tmp_path):
    picture(0, 256, 256).save(tmp_path / "a.jpg", quality=95)
    picture(1, 256, 224).save(tmp_path / "b.jpg", quality=75)
    table = metadata_classifier.crop_metadata([tmp_path / "a.jpg", tmp_path / "b.jpg"])
    assert table["format"].tolist() == ["JPEG", "JPEG"]
    assert table[["width", "height"]].values.tolist() == [[256, 256], [256, 224]]
    assert table["bytes"].tolist() == [(tmp_path / "a.jpg").stat().st_size, (tmp_path / "b.jpg").stat().st_size]
    assert table["quant_table_sum"].tolist() == [build.luminance_table_sum(95), build.luminance_table_sum(75)]
    assert table["has_exif"].tolist() == [False, False]


def test_equalize_adds_a_quality_75_pass_on_the_originals_block_grid(tmp_path):
    source = tmp_path / "source.jpg"
    picture(0, 256, 256).save(source, quality=95)
    for name, (crop_x, crop_y) in {"at_0": (0, 0), "at_16": (16, 32), "at_5": (5, 9)}.items():
        equalize_jpeg_history.equalize(source, tmp_path / f"{name}.jpg", crop_x, crop_y)
    out = {name: Image.open(tmp_path / f"{name}.jpg") for name in ("at_0", "at_16", "at_5")}
    assert all(img.size == (256, 256) and build.estimate_jpeg_quality(img) == 95 for img in out.values())
    # With no offset the result is the plain pipeline: quality 75 with 4:2:0 chroma, then saved at 95.
    plain = opened(encoded(opened(encoded(Image.open(source), "JPEG", quality=75, subsampling=2)), "JPEG", quality=95))
    assert np.array_equal(pixels(out["at_0"]), pixels(plain))
    # A crop offset of a whole number of 16-pixel blocks leaves the grid where it was. Any other moves it.
    assert np.array_equal(pixels(out["at_16"]), pixels(out["at_0"]))
    assert not np.array_equal(pixels(out["at_5"]), pixels(out["at_0"]))


def test_fake_data_image():
    real = make_fake_data.make_image(np.random.default_rng(0), fake=False)
    fake = make_fake_data.make_image(np.random.default_rng(0), fake=True)
    assert real.size == fake.size == (256, 256) and real.mode == "RGB"
    assert not np.array_equal(pixels(real), pixels(fake))  # the fake carries the added pattern


def test_five_crops_come_in_the_named_order():
    model = SimpleNamespace(pretrained_cfg={"mean": (0.0, 0.0, 0.0), "std": (1.0, 1.0, 1.0)})
    img = picture(0, 256, 256)
    crops = teacher_logits.five_crop_transform(model)(img)
    assert tuple(crops.shape) == (5, 3, 224, 224)
    corners = {"top_left": (0, 0), "top_right": (32, 0), "bottom_left": (0, 32), "bottom_right": (32, 32), "center": (16, 16)}
    assert list(corners) == teacher_logits.CROPS
    whole = pixels(img).transpose(2, 0, 1) / 255
    for crop, (x, y) in zip(crops, corners.values()):
        assert np.allclose(crop.numpy(), whole[:, y : y + 224, x : x + 224], atol=1e-6)


# ---- aigi.evaluate


def test_taught_comes_from_the_runs_config():
    assert evaluate.is_taught(OmegaConf.create({"taught": True})) is True
    assert evaluate.is_taught(OmegaConf.create({"taught": False})) is False
    # A run trained before distillation existed has no such key. None of those had a teacher.
    assert evaluate.is_taught(OmegaConf.create({"run_id": "ladder-atto"})) is False


def test_append_replaces_rows_with_the_same_key(tmp_path):
    path = tmp_path / "results.parquet"
    key = ["run_id", "condition"]
    evaluate.append(path, pd.DataFrame({"run_id": ["a", "a", "b"], "condition": ["clean", "jpeg50", "clean"], "auroc": [0.1, 0.2, 0.3]}), key)
    evaluate.append(path, pd.DataFrame({"run_id": ["a", "c"], "condition": ["clean", "clean"], "auroc": [0.9, 0.4]}), key)
    table = pd.read_parquet(path).set_index(key)["auroc"]
    assert table.to_dict() == {("a", "jpeg50"): 0.2, ("b", "clean"): 0.3, ("a", "clean"): 0.9, ("c", "clean"): 0.4}
