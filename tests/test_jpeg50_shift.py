"""The table code of scripts/jpeg50_shift.py, on made-up manifests and scores."""

import pandas as pd
import pytest

import jpeg50_shift


@pytest.fixture
def test_set(tmp_path, monkeypatch):
    """One test set of three images whose originals are 256, 512 and 2048 pixels on the short side."""
    path = tmp_path / "manifest_clean.parquet"
    pd.DataFrame({"id": ["a", "b", "c"], "width": [256, 512, 4000], "height": [300, 900, 2048]}).to_parquet(path)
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
