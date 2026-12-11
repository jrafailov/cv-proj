"""The table code of scripts/shrink_factor_direct.py, on made-up scores."""

import pandas as pd
import pytest

import shrink_factor_direct as direct


def results_folder(folder, run_ids, threshold=0.0):
    folder.mkdir()
    rows = [{"run_id": run_id, "model": "atto", "seed": seed, "threshold": threshold, "condition": condition}
            for seed, run_id in enumerate(run_ids) for condition in ("clean", "jpeg50")]  # fmt: skip
    pd.DataFrame(rows).to_parquet(folder / "results.parquet")
    return folder


def shrink_folder(folder, scores_by_factor, run_id="v2-atto-s0"):
    """Scores of two reals and two fakes at each factor, and a damaged row that is not counted."""
    for k, scores in scores_by_factor.items():
        (folder / f"k{k}").mkdir(parents=True)
        clean = pd.DataFrame({"run_id": run_id, "condition": "clean", "label": [0, 0, 1, 1], "score": scores})
        damaged = pd.DataFrame({"run_id": run_id, "condition": ["jpeg50"], "label": [0], "score": [99.0]})
        pd.concat([clean, damaged]).to_parquet(folder / f"k{k}" / "scores.parquet")
    return folder


def test_thresholds_names_the_ladder_and_refuses_a_run_in_two_folders(tmp_path):
    small = results_folder(tmp_path / "small", ["v2-atto-s0", "v2-atto-s1"], threshold=0.5)
    big = results_folder(tmp_path / "big", ["big500k-atto-s0"])
    runs = direct.thresholds([f"50K={small}", f"500K={big}"])
    assert runs["ladder"].to_dict() == {"v2-atto-s0": "50K", "v2-atto-s1": "50K", "big500k-atto-s0": "500K"}
    assert runs.loc["v2-atto-s1", ["model", "seed", "threshold"]].tolist() == ["atto", 1, 0.5]
    with pytest.raises(ValueError, match="more than one results folder"):
        direct.thresholds([f"50K={small}", f"again={small}"])


def test_share_called_fake_per_factor_and_its_spread(tmp_path):
    runs = direct.thresholds([f"50K={results_folder(tmp_path / 'results', ['v2-atto-s0'])}"])
    scores = {1: [1.0, 1.0, 1.0, 1.0], 2: [1.0, -1.0, 1.0, 1.0], 4: [-1.0, -1.0, 1.0, 1.0], 8: [-1.0, -1.0, 3.0, -1.0]}
    table = direct.by_factor(shrink_folder(tmp_path / "shrink", scores), runs)
    reals = table[table["label"] == 0].set_index("factor")
    assert reals["n"].tolist() == [2, 2, 2, 2]
    assert reals["share"].to_dict() == {1: 1.0, 2: 0.5, 4: 0.0, 8: 0.0}
    fakes = table[table["label"] == 1].set_index("factor")
    assert fakes["mean_score"].to_dict() == {1: 1.0, 2: 1.0, 4: 1.0, 8: 1.0}

    spread = direct.spread(table).set_index("label")
    assert spread.loc[0, ["k1", "k2", "k4", "k8", "spread"]].tolist() == [100.0, 50.0, 0.0, 0.0, 100.0]
    assert spread.loc[1, ["k1", "k2", "k4", "k8", "spread"]].tolist() == [100.0, 100.0, 100.0, 50.0, 50.0]


def test_a_scored_run_with_no_threshold_stops_the_table(tmp_path):
    runs = direct.thresholds([f"50K={results_folder(tmp_path / 'results', ['v2-atto-s0'])}"])
    scores = {k: [0.0, 0.0, 0.0, 0.0] for k in direct.FACTORS}
    with pytest.raises(ValueError, match="no threshold for .*v2-pico-s0"):
        direct.by_factor(shrink_folder(tmp_path / "shrink", scores, run_id="v2-pico-s0"), runs)
