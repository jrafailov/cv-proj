"""The row gathering of scripts/lr_check_table.py, on made-up results tables."""

import pandas as pd

import lr_check_table


def results_folder(folder, run_ids):
    folder.mkdir()
    pd.DataFrame({"run_id": run_ids, "auroc": 0.8}).to_parquet(folder / "results.parquet")
    return str(folder)


def test_rows_takes_the_runs_with_each_folders_prefix_and_names_the_order_and_rate(tmp_path, monkeypatch):
    small = results_folder(tmp_path / "small", ["500k-atto-lr5e5-s0", "500k-pico-lr5e5-s0", "other-run"])
    base = results_folder(tmp_path / "base", ["fix-big500k-base-s0-lr5e5", "fix-v2-base-s0-lr5e5"])
    sources = {"platform": {"5e-5": [(small, "500k-"), (base, "fix-big500k-base-"), (str(tmp_path / "not there"), "x-")]}}
    monkeypatch.setattr(lr_check_table, "SOURCES", sources)
    rows = lr_check_table.rows("platform", "5e-5")
    assert rows["run_id"].tolist() == ["500k-atto-lr5e5-s0", "500k-pico-lr5e5-s0", "fix-big500k-base-s0-lr5e5"]
    assert (rows["order"] == "platform").all() and (rows["rate"] == "5e-5").all()


def test_per_seed_has_one_row_per_small_model_run_with_its_last_epoch_loss():
    runs = [("atto", 0, "1e-4", "big500k-atto-s0"), ("atto", 0, "5e-5", "500k-atto-lr5e5-s0"), ("base", 0, "1e-4", "big500k-base-s0")]
    table = pd.DataFrame(
        [
            {"order": order, "model": model, "seed": seed, "rate": rate, "run_id": run_id, "test_set": test_set,
             "condition": condition, "auroc": 0.71234 if test_set == "commfor_eval" else 0.9}
            for model, seed, rate, run_id in runs
            for order in ("platform", "input")
            for test_set in ("practice", "commfor_eval", "openfake")
            for condition in ("clean", "jpeg50")
        ]
    )  # fmt: skip
    logs = {"big500k-atto-s0": {"losses": [0.5, 0.22719]}, "big500k-base-s0": {"losses": [0.1]}}
    out = lr_check_table.per_seed(table, logs)
    assert out["run_id"].tolist() == ["big500k-atto-s0", "500k-atto-lr5e5-s0"]  # no Base, one row per run, 1e-4 first
    assert list(out.columns) == ["model", "seed", "rate", "commfor_eval", "openfake", "practice", "run_id", "final_training_loss"]
    assert out["commfor_eval"].tolist() == [0.7123, 0.7123]
    assert out["final_training_loss"].iloc[0] == 0.2272  # the last epoch, rounded
    assert pd.isna(out["final_training_loss"].iloc[1])  # no log on this machine for that run
