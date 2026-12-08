"""The table code of scripts/score_input_order.py. Needs no data and no model."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))  # the scripts are plain files

import score_input_order  # noqa: E402


def results(run_ids, clean=0.9, drop=0.1):
    """Every test set and condition for each run. A damaged condition scores `drop` below clean."""
    rows = []
    for run_id in run_ids:
        for test_set in score_input_order.TEST_SETS:
            for condition in score_input_order.CONDITIONS:
                auroc = clean if condition == "clean" else clean - drop
                rows.append({"run_id": run_id, "model": run_id.split("-")[1], "test_set": test_set,
                             "condition": condition, "auroc": auroc})  # fmt: skip
    return pd.DataFrame(rows)


def test_drop_is_taken_within_each_run_then_averaged_over_the_seeds():
    table = pd.concat([results(["v2-atto-s0"], clean=0.9, drop=0.10), results(["v2-atto-s1"], clean=0.8, drop=0.30)])
    row = score_input_order.damage_drops(table).loc[("v2", "atto", "practice", "jpeg50")]
    assert row["mean"] == pytest.approx(0.20)
    assert (row["min"], row["max"]) == (pytest.approx(0.10), pytest.approx(0.30))
    assert row["seeds"] == 2


def test_the_ladder_is_the_first_part_of_the_run_id():
    table = score_input_order.damage_drops(results(["v2-atto-s0", "big500k-atto-s0"]))
    assert set(table.index.get_level_values("ladder")) == {"v2", "big500k"}
    assert "clean" not in table.index.get_level_values("condition")


def test_platform_results_are_read_from_several_folders(tmp_path):
    for folder, run_ids in {"results_v2": ["v2-atto-s0"], "results_v2_pilot": ["big500k-atto-s0"]}.items():
        (tmp_path / folder).mkdir()
        results(run_ids).to_parquet(tmp_path / folder / "results.parquet", index=False)
    both = score_input_order.read_platform_results([tmp_path / "results_v2", tmp_path / "results_v2_pilot"])
    assert set(both["run_id"]) == {"v2-atto-s0", "big500k-atto-s0"}
    one = score_input_order.read_platform_results([tmp_path / "results_v2"])
    assert set(one["run_id"]) == {"v2-atto-s0"}
    with pytest.raises(SystemExit, match="v2-atto-s0"):
        score_input_order.read_platform_results([tmp_path / "results_v2", tmp_path / "results_v2"])


def test_the_two_order_table_covers_both_ladders_in_one_call(tmp_path, capsys):
    """Will's case on pull request 13: the 50K and 500K platform results sit in two folders."""
    out = tmp_path / "results_v2_input"
    out.mkdir()
    (out / score_input_order.MARKER).write_text("made by the test\n")
    results(["v2-atto-s0", "big500k-atto-s0"], drop=0.05).to_parquet(out / "results.parquet", index=False)
    for folder, run_ids in {"results_v2": ["v2-atto-s0"], "results_v2_pilot": ["big500k-atto-s0"]}.items():
        (tmp_path / folder).mkdir()
        results(run_ids, drop=0.20).to_parquet(tmp_path / folder / "results.parquet", index=False)

    score_input_order.main(["--table-only", "--results-dir", str(out), "--platform-results",
                            str(tmp_path / "results_v2"), str(tmp_path / "results_v2_pilot")])  # fmt: skip
    table = pd.read_csv(out / "damage_drops.csv")
    assert len(table) == 2 * 3 * 3  # two ladders, three test sets, three damaged conditions
    assert table[["mean_input", "mean_platform"]].notna().all().all()  # no ladder is left empty
    assert table["mean_input"].tolist() == pytest.approx([0.05] * 18)
    assert table["mean_platform"].tolist() == pytest.approx([0.20] * 18)
    assert "Damage drop in both orders" in capsys.readouterr().out

    # With one folder only, the other ladder's platform columns are empty, which is what the review found.
    score_input_order.main(["--table-only", "--results-dir", str(out), "--platform-results", str(tmp_path / "results_v2")])
    table = pd.read_csv(out / "damage_drops.csv").set_index("ladder")
    assert table.loc["v2", "mean_platform"].notna().all() and table.loc["big500k", "mean_platform"].isna().all()
