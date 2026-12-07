"""scripts/check_results.py on made-up scores, where the right answer is known."""

import importlib.util
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aigi.metrics import auroc, bootstrap_auroc

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
N_BOOTSTRAP = 50


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = load_script("check_results")
fill = load_script("fill_thresholds")
KEY = check.KEY


@pytest.fixture
def scores():
    """Two runs, each scored on two test sets under two conditions. Scores are float32, as on disk."""
    rng = np.random.default_rng(0)
    parts = []
    for run_id in ["run-a", "run-b"]:
        for test_set, n in [("practice", 80), ("other", 60)]:
            labels = np.arange(n) % 2
            for condition in ["clean", "jpeg50"]:
                parts.append(
                    pd.DataFrame(
                        {
                            "run_id": run_id,
                            "test_set": test_set,
                            "condition": condition,
                            "id": [f"{test_set}-{i}" for i in range(n)],
                            "label": labels,
                            "score": (rng.normal(size=n) + 1.5 * labels).astype(np.float32),
                        }
                    )
                )
    return pd.concat(parts, ignore_index=True)


@pytest.fixture
def results(scores):
    """What the pipeline stores: aigi.metrics for the AUROC columns, fill_thresholds.py for the rest."""
    rows = []
    for key, group in scores.groupby(KEY, sort=False):
        labels, values = group["label"].to_numpy(), group["score"].to_numpy()
        low, high = bootstrap_auroc(labels, values, n_resamples=N_BOOTSTRAP, seed=0)
        rows.append(
            dict(zip(KEY, key))
            | {"git_commit": "0" * 40, "n_real": int((labels == 0).sum()), "n_fake": int(labels.sum())}
            | {"auroc": auroc(labels, values), "auroc_lo": low, "auroc_hi": high}
        )
    rates = fill.error_rates(scores, fill.thresholds(scores))
    return pd.DataFrame(rows).join(rates, on=KEY)


def compared(results, scores, **kwargs):
    return check.compare(results, check.recompute(scores, n_bootstrap=N_BOOTSTRAP), **kwargs)


def test_recompute_agrees_with_the_pipeline(results, scores):
    values = compared(results, scores)
    assert len(values) == len(results) * len(check.CHECKED)
    assert (values["status"] == "match").all()
    assert values["difference"].max() < 1e-12


def test_threshold_gives_the_target_rate_on_clean_practice_reals(scores):
    recomputed = check.recompute(scores, n_bootstrap=N_BOOTSTRAP)
    clean_practice = recomputed[(recomputed["test_set"] == "practice") & (recomputed["condition"] == "clean")]
    assert clean_practice["fpr"].tolist() == pytest.approx([0.05, 0.05])
    assert recomputed.groupby("run_id")["threshold"].nunique().eq(1).all()


def test_a_changed_value_is_reported_and_nothing_else(results, scores):
    results.loc[3, "auroc"] += 1e-3
    values = compared(results, scores)
    wrong = values[values["status"] != "match"]
    assert len(wrong) == 1
    row = wrong.iloc[0]
    assert (row["column"], row["status"]) == ("auroc", "differs")
    assert tuple(row[KEY]) == tuple(results.loc[3, KEY])
    assert row["difference"] == pytest.approx(1e-3)


def test_a_change_inside_the_tolerance_is_a_match(results, scores):
    results.loc[3, "auroc"] += 1e-8
    assert (compared(results, scores)["status"] == "match").all()
    assert (compared(results, scores, tolerance=1e-9)["status"] == "differs").sum() == 1


def test_empty_stored_values_are_counted_apart(results, scores):
    results[["threshold", "fpr", "fnr"]] = np.nan
    status = compared(results, scores)["status"].value_counts()
    assert status["empty"] == 3 * len(results)
    assert status["match"] == 5 * len(results)
    assert "differs" not in status


def test_a_stored_row_without_scores_is_reported(results, scores):
    one_group = (scores["run_id"] == "run-b") & (scores["test_set"] == "other") & (scores["condition"] == "jpeg50")
    values = compared(results, scores[~one_group])
    assert (values["status"] == "no scores").sum() == len(check.CHECKED)
    assert check.key_problems(results, scores[~one_group]) == [
        "1 groups are missing from scores.parquet, for example run-b/other/jpeg50"
    ]


def test_a_run_never_scored_on_clean_practice_has_no_threshold(scores):
    without = scores[~((scores["run_id"] == "run-b") & (scores["test_set"] == "practice"))]
    recomputed = check.recompute(without, n_bootstrap=N_BOOTSTRAP).set_index("run_id")
    assert recomputed.loc["run-b", ["threshold", "fpr", "fnr"]].isna().all().all()
    assert recomputed.loc["run-a", ["threshold", "fpr", "fnr"]].notna().all().all()


def test_row_order_decides_the_interval(scores):
    """The bootstrap draws by position. This is why recompute() must not sort the scores."""
    in_order = check.recompute(scores, n_bootstrap=N_BOOTSTRAP)
    shuffled = check.recompute(scores.sample(frac=1, random_state=0), n_bootstrap=N_BOOTSTRAP)
    both = in_order.merge(shuffled, on=KEY, suffixes=("", "_shuffled"))
    assert both["auroc"].tolist() == pytest.approx(both["auroc_shuffled"].tolist())
    assert not np.allclose(both["auroc_lo"], both["auroc_lo_shuffled"])


def test_clean_tables_have_no_key_or_pairing_problems(results, scores):
    assert check.key_problems(results, scores) == []
    assert check.pairing_problems(scores) == []


def test_key_problems(results, scores):
    twice = pd.concat([results, results.iloc[[0]]], ignore_index=True)
    assert check.key_problems(twice, scores) == ["1 groups have more than one row in results.parquet"]
    assert check.key_problems(results.iloc[1:], scores) == [
        "1 groups are missing from results.parquet, for example run-a/practice/clean"
    ]


def test_pairing_problems(scores):
    repeated = pd.concat([scores, scores.iloc[[0]]], ignore_index=True)
    assert "1 rows repeat an image inside one run, test set and condition" in check.pairing_problems(repeated)

    assert check.pairing_problems(scores.drop(index=5)) == [
        "practice: 1 of 80 images are not scored by every run and condition"
    ]

    relabelled = scores.copy()
    relabelled.loc[5, "label"] = 1 - relabelled.loc[5, "label"]
    assert check.pairing_problems(relabelled) == ["practice: 1 images carry both labels"]


def test_commits_off_ref(tmp_path):
    def git(*args):
        done = subprocess.run(["git", "-C", str(tmp_path), *args], capture_output=True, text=True, check=True)
        return done.stdout.strip()

    git("init", "-q", "-b", "main")
    commit = ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m"]
    git(*commit, "on main")
    on_main = git("rev-parse", "HEAD")
    git("switch", "-q", "-c", "side")
    git(*commit, "on a branch")
    on_side = git("rev-parse", "HEAD")

    off = check.commits_off_ref([on_main, on_side, "f" * 40, "unknown", "--help"], ref="main", repo=tmp_path)
    assert off == {
        on_side: "is not on main",
        "f" * 40: "is not in this clone",
        "unknown": "is not a commit hash",
        "--help": "is not a commit hash",
    }
