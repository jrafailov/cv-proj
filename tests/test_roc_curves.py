import numpy as np
import pandas as pd
import pytest

from roc_curves import GRID, curves, main, model_of, run_curves


def made_up_scores(seed=0):
    """Two seeds of two models on one test set and condition. Base separates the classes
    perfectly; Atto's scores are noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for run_id in ["big500koi-atto-s0", "big500koi-atto-s1", "big500koi-base-s0-lr5e5", "big500koi-base-s1-lr5e5"]:
        labels = np.repeat([0, 1], 200)
        scores = labels + rng.normal(0, 0.01, 400) if "base" in run_id else rng.normal(0, 1, 400)
        rows.append(pd.DataFrame({"run_id": run_id, "test_set": "openfake", "condition": "clean",
                                  "id": range(400), "label": labels, "score": scores}))  # fmt: skip
    return pd.concat(rows, ignore_index=True)


def test_model_of_reads_the_model_out_of_a_run_id():
    assert model_of("big500koi-base-s0-lr5e5") == "base"
    assert model_of("big500koi-atto-s2") == "atto"
    assert model_of("fix-big500k-base-s0-lr5e5") == "base"
    with pytest.raises(ValueError):
        model_of("commfor-model-224")


def test_curves_gives_one_curve_per_model_averaged_over_its_seeds():
    result = curves(made_up_scores())
    assert set(result["model"]) == {"atto", "base"}
    assert (result.groupby("model").size() == len(GRID)).all()
    assert (result["seeds"] == 2).all()
    base = result[result["model"] == "base"]
    assert base["auroc"].iloc[0] == pytest.approx(1.0)
    assert base["tpr"].iloc[1:].min() == pytest.approx(1.0)  # perfect: every fake caught at any rate above zero
    atto = result[result["model"] == "atto"]
    assert 0.4 < atto["auroc"].iloc[0] < 0.6
    assert atto["tpr"].is_monotonic_increasing


def test_curves_stops_when_a_run_does_not_match_the_results_table():
    scores = made_up_scores()
    table = pd.DataFrame({"run_id": scores["run_id"].unique(), "test_set": "openfake", "condition": "clean", "auroc": 0.123})
    with pytest.raises(SystemExit, match="in the table"):
        curves(scores, table.set_index(["run_id", "test_set", "condition"]))


def test_main_writes_the_csv(tmp_path):
    path = tmp_path / "scores.parquet"
    made_up_scores().to_parquet(path)
    out = tmp_path / "roc" / "curves.csv"
    main(["--scores", str(path), "--check", "", "--out", str(out)])
    written = pd.read_csv(out)
    assert list(written.columns) == ["model", "test_set", "condition", "seeds", "auroc", "fpr", "tpr"]
    assert len(written) == 2 * len(GRID)


def test_main_pools_score_files_keeps_only_the_checked_runs_and_writes_every_run(tmp_path):
    scores = made_up_scores()
    base = scores["run_id"].str.contains("base")
    scores[~base].to_parquet(tmp_path / "small.parquet")
    scores[base].to_parquet(tmp_path / "base.parquet")
    table = run_curves(scores)[["run_id", "test_set", "condition", "auroc"]]
    table[table["run_id"] != "big500koi-atto-s1"].to_csv(tmp_path / "table.csv", index=False)
    out = tmp_path / "runs.csv"
    main(["--scores", str(tmp_path / "small.parquet"), str(tmp_path / "base.parquet"),
          "--check", str(tmp_path / "table.csv"), "--out", "", "--runs-out", str(out)])  # fmt: skip
    written = pd.read_csv(out)
    assert set(written["run_id"]) == {"big500koi-atto-s0", "big500koi-base-s0-lr5e5", "big500koi-base-s1-lr5e5"}
    assert len(written) == 3 * len(GRID)


def test_run_curves_stops_when_the_scores_lack_a_checked_run():
    scores = made_up_scores()
    table = run_curves(scores)[["run_id", "test_set", "condition", "auroc"]].set_index(["run_id", "test_set", "condition"])
    with pytest.raises(SystemExit, match="no rows for"):
        run_curves(scores[scores["run_id"] != "big500koi-atto-s0"], table)
