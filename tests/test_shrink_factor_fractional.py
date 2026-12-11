"""The table step of scripts/shrink_factor_fractional.py, on made-up scores. The build step is not run."""

import math

import pandas as pd
import pytest

import shrink_factor_fractional as fractional


def scores_file(folder, called_fake_of_ten, run_ids=("v2-atto-s0",)):
    """Ten reals and ten fakes per run. `called_fake_of_ten` reals score above 0; every fake does."""
    folder.mkdir(parents=True)
    parts = []
    for run_id in run_ids:
        reals = [1.0] * called_fake_of_ten + [-1.0] * (10 - called_fake_of_ten)
        parts.append(pd.DataFrame({"run_id": run_id, "condition": "clean", "label": [0] * 10 + [1] * 10, "score": reals + [1.0] * 10}))
        parts.append(pd.DataFrame({"run_id": run_id, "condition": ["jpeg50"], "label": [0], "score": [99.0]}))
    pd.concat(parts).to_parquet(folder / "scores.parquet")


def test_table_measures_how_far_2_37_lies_from_the_line_between_2_and_3(tmp_path, monkeypatch):
    results, at_two, new = tmp_path / "results", tmp_path / "k2", tmp_path / "new"
    results.mkdir()
    pd.DataFrame({"run_id": ["v2-atto-s0", "v2-pico-s0"], "model": ["atto", "pico"], "seed": 0, "threshold": 0.0}).to_parquet(
        results / "results.parquet"
    )
    scores_file(at_two, 2, run_ids=("v2-atto-s0", "v2-pico-s0"))
    scores_file(new / "k2.37", 5)
    scores_file(new / "k3", 4)
    monkeypatch.setattr(fractional, "LADDERS", {"50K": (str(results), str(at_two), str(new))})

    fractional.table(tmp_path / "out")
    table = pd.read_csv(tmp_path / "out" / "whole_against_fractional.csv")
    # Pico has no scores at the two new factors, so it has no row.
    assert table[["ladder", "model", "run_id", "label"]].values.tolist() == [
        ["50K", "atto", "v2-atto-s0", 0], ["50K", "atto", "v2-atto-s0", 1],
    ]  # fmt: skip
    reals, fakes = table.iloc[0], table.iloc[1]
    on_the_line = 20 + math.log(2.37 / 2) / math.log(3 / 2) * (40 - 20)
    assert reals[["k2", "k2.37", "k3"]].tolist() == [20.0, 50.0, 40.0]
    assert reals["on_the_line"] == pytest.approx(on_the_line, abs=0.005)
    assert reals["off_the_line"] == pytest.approx(50 - on_the_line, abs=0.005)
    assert fakes[["k2", "k2.37", "k3", "on_the_line", "off_the_line"]].tolist() == [100.0, 100.0, 100.0, 100.0, 0.0]
