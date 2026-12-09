"""The table code of scripts/jpeg50_shift.py, on made-up manifests and scores."""

import pandas as pd
import pytest

import jpeg50_shift


@pytest.fixture
def test_set(tmp_path, monkeypatch):
    """One test set of three images whose originals are 256, 512 and 2048 pixels on the short side."""
    path = tmp_path / "manifest_clean.parquet"
    pd.DataFrame({"id": ["a", "b", "c"], "label": [0, 1, 1], "generator": ["coco", "DFGAN", "DFGAN"],
                  "width": [256, 512, 4000], "height": [300, 900, 2048]}).to_parquet(path)  # fmt: skip
    monkeypatch.setattr(jpeg50_shift, "TEST_SETS", {"commfor_eval": str(path)})


def results_folder(folder, run_id):
    folder.mkdir()
    rows = [{"run_id": run_id, "model": "base", "test_set": test_set, "condition": condition, "auroc": auroc}
            for test_set, by_condition in {"commfor_eval": {"clean": 0.80, "jpeg50": 0.85, "social": 0.1},
                                           "practice": {"clean": 0.99, "jpeg50": 0.90}}.items()
            for condition, auroc in by_condition.items()]  # fmt: skip
    pd.DataFrame(rows).to_parquet(folder / "results.parquet")
    scores = pd.DataFrame(
        {"run_id": run_id, "test_set": "commfor_eval", "id": ["a", "b", "c"] * 3, "label": [0, 1, 1] * 3,
         "condition": ["clean"] * 3 + ["jpeg50"] * 3 + ["social"] * 3,
         "score": [0.0, 1.0, 2.0, 0.5, 0.0, 2.0, 9.0, 9.0, 9.0]}
    )  # fmt: skip
    practice = pd.DataFrame({"run_id": run_id, "test_set": "practice", "id": ["p"] * 2, "label": 0,
                             "condition": ["clean", "jpeg50"], "score": [0.0, 5.0]})  # fmt: skip
    pd.concat([scores, practice]).to_parquet(folder / "scores.parquet")
    return folder


def test_shrink_bins_are_cut_from_the_short_side_over_256(test_set):
    bins = jpeg50_shift.shrink_bins().set_index("id")
    assert bins["bin"].to_dict() == {"a": "[0.0, 1.5)", "b": "[2.0, 3.0)", "c": "[6.0, inf)"}
    assert (bins["test_set"] == "commfor_eval").all()


def test_shift_is_the_jpeg50_score_minus_the_clean_score_of_the_same_image(test_set, tmp_path):
    rows = jpeg50_shift.shifts(results_folder(tmp_path / "results", "v2-base-s0"), jpeg50_shift.shrink_bins())
    rows = rows.set_index("id")
    assert rows["shift"].to_dict() == {"a": 0.5, "b": -1.0, "c": 0.0}  # the practice image is not a test image
    assert rows["bin"].to_dict() == {"a": "[0.0, 1.5)", "b": "[2.0, 3.0)", "c": "[6.0, inf)"}
    assert (rows["model"] == "base").all()


def test_a_run_at_learning_rate_5e5_is_kept_apart_as_its_own_model(test_set, tmp_path):
    folder = results_folder(tmp_path / "results", "fix-v2-base-s0-lr5e5")
    assert (jpeg50_shift.shifts(folder, jpeg50_shift.shrink_bins())["model"] == "base-lr5e5").all()
    assert (jpeg50_shift.auroc_changes(folder)["model"] == "base-lr5e5").all()


def test_auroc_change_is_jpeg50_minus_clean_per_run_and_test_set(tmp_path):
    changes = jpeg50_shift.auroc_changes(results_folder(tmp_path / "results", "v2-base-s0")).set_index("test_set")
    assert changes["auroc_change"].to_dict() == pytest.approx({"commfor_eval": 0.05, "practice": -0.09})
    assert list(changes.columns) == ["run_id", "model", "auroc_change"]


def test_the_command_writes_one_row_per_cell_with_both_shifts_and_their_gap(test_set, tmp_path):
    folder = results_folder(tmp_path / "results", "big500k-base-s0")
    out = tmp_path / "out"
    jpeg50_shift.main(["--platform", str(folder), "--input", str(folder), "--out", str(out)])
    cells = pd.read_csv(out / "cells.csv").set_index(["order", "test_set"])
    row = cells.loc[("platform", "commfor_eval")]
    assert row["ladder"] == "500K" and row["seeds"] == 1
    assert row[["auroc_change", "real_shift", "fake_shift", "gap"]].to_dict() == pytest.approx(
        {"auroc_change": 0.05, "real_shift": 0.5, "fake_shift": -0.5, "gap": -1.0}
    )
    assert (out / "shift_by_bin.csv").exists() and (out / "shift_by_class.csv").exists()
    assert set(pd.read_csv(out / "summary.csv")["base"]) == {"base"}  # the one Base that was scored
    assert (out / "bin_sources.csv").exists()


def made_up_cells():
    """Two ladders' worth of cells: every model at 50K and 500K on both test sets and practice, both orders."""
    rows = []
    for order in ["platform", "input"]:
        for size in ["50K", "500K"]:
            for model in ["atto", "pico", "nano", "base", "base-lr5e5"]:
                for test_set in ["commfor_eval", "openfake", "practice"]:
                    up = order == "platform" and model in ("atto", "pico") and test_set != "practice"
                    change = 0.02 if up else -0.03 if model != "base" else -0.001
                    shifts = {} if test_set == "practice" else {"real_shift": -0.5 if up else 0.2, "fake_shift": -0.1, "gap": 0.4 if up else -0.3}
                    rows.append({"order": order, "ladder": size, "model": model, "test_set": test_set, "auroc_change": change, "seeds": 3, **shifts})  # fmt: skip
    return pd.DataFrame(rows)


def made_up_bins():
    return pd.DataFrame(
        [{"order": "platform", "ladder": "500K", "model": model, "test_set": "commfor_eval", "label": 0, "bin": "[0.0, 1.5)", "n": n, "mean_shift": shift}
         for model, n, shift in [("atto", 10, -1.0), ("pico", 10, -1.0), ("nano", 10, -1.0), ("base-lr5e5", 30, 1.0), ("base", 1000, 9.0)]]
    )  # fmt: skip


def test_the_summary_counts_one_ladder_and_ignores_the_other_base():
    facts = jpeg50_shift.summarize(made_up_cells(), made_up_bins(), "base-lr5e5").set_index("quantity")["value"]
    assert facts["platform: cells"] == 24 and facts["input: cells"] == 24  # not 30: the other Base is left out
    assert facts["platform, test sets: cells"] == 16
    assert facts["platform, test sets: cells at or above clean"] == 8  # Atto and Pico, two sizes, two test sets
    assert facts["platform, test sets: small-model cells at or above clean"] == "8 of 12"
    assert facts["platform, test sets: Base cells at or above clean"] == "0 of 4"
    assert facts["platform, test sets: cells where reals move toward real"] == 8
    assert facts["platform, test sets: cells where the AUROC change has the sign of the gap"] == 16
    assert facts["input: cells where AUROC falls"] == 24
    # The bin mean is weighted by images and leaves the other Base's 1,000 images out: (30 * -1 + 30 * 1) / 60.
    assert facts["platform, Eval reals, 500K, shrink [0.0, 1.5): mean shift"] == pytest.approx(0.0)


def test_the_summary_for_the_first_base_uses_its_rows():
    facts = jpeg50_shift.summarize(made_up_cells(), made_up_bins(), "base").set_index("quantity")["value"]
    assert facts["platform: cells"] == 24
    assert facts["platform, practice: largest absolute AUROC change"] == pytest.approx(0.03)  # the small models' practice cells


def test_bin_sources_counts_reals_by_source_and_fakes_by_generator(tmp_path, monkeypatch):
    path = tmp_path / "manifest_clean.parquet"
    pd.DataFrame({"id": list("abcd"), "label": [0, 0, 1, 1], "width": [256, 4000, 512, 512], "height": [300, 3000, 512, 512],
                  "real_source": ["LAION", "RAISE", None, None], "generator": ["x", "y", "DFGAN", "DFGAN"]}).to_parquet(path)  # fmt: skip
    monkeypatch.setattr(jpeg50_shift, "TEST_SETS", {"commfor_eval": str(path)})
    counts = jpeg50_shift.bin_sources().set_index(["label", "bin", "group"])["n"].to_dict()
    assert counts == {(0, "[0.0, 1.5)", "LAION"): 1, (0, "[6.0, inf)", "RAISE"): 1, (1, "[2.0, 3.0)", "DFGAN"): 2}
