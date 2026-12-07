"""Recompute results.parquet from scores.parquet and report every value that differs.

    uv run python scripts/check_results.py <results folder> [<results folder> ...]

Each folder holds the results.parquet and scores.parquet that `aigi.evaluate`
and scripts/fill_thresholds.py write. For every run, test set and condition this
script works out the following again from the scores alone and compares each
with the stored value:

    n_real, n_fake         how many images carry each label
    auroc                  aigi.metrics.auroc
    auroc_lo, auroc_hi     aigi.metrics.bootstrap_auroc, 1,000 resamples, seed 0
    threshold, fpr, fnr    the roadmap's rule, written here a second time and not
                           imported from fill_thresholds.py: a run's threshold is
                           the score that 5% of its undamaged practice reals exceed

A value differs when it is off by more than --tolerance. A stored value that is
empty is counted apart and is not a difference, because `aigi.evaluate` leaves
the threshold columns empty until fill_thresholds.py runs.

Four more checks, on things the statistics rely on:

    the two tables cover the same runs, test sets and conditions, once each
    no image is scored twice in one of those groups
    inside a test set, every run and condition scored the same images with the
    same labels (a paired comparison needs this)
    every git_commit is on --main-ref

Exits with status 1 if a value differs or a check fails. --out writes every
compared value to a CSV, one row per value.
"""

import argparse
import os
import re
import subprocess
import sys
import textwrap
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from aigi.metrics import auroc, bootstrap_auroc

KEY = ["run_id", "test_set", "condition"]
CHECKED = ["n_real", "n_fake", "auroc", "auroc_lo", "auroc_hi", "threshold", "fpr", "fnr"]
TARGET_FPR = 0.05


def run_thresholds(scores):
    """run_id -> the score that TARGET_FPR of the run's clean practice-split reals exceed."""
    reals = scores[(scores["test_set"] == "practice") & (scores["condition"] == "clean") & (scores["label"] == 0)]
    return {
        run_id: float(np.quantile(group.to_numpy(dtype=float), 1 - TARGET_FPR))
        for run_id, group in reals.groupby("run_id", sort=False)["score"]
    }


def _auroc_with_interval(task):
    labels, scores, n_bootstrap, seed = task
    if labels.min() == labels.max():  # one class only, so AUROC is undefined
        return np.nan, np.nan, np.nan
    low, high = bootstrap_auroc(labels, scores, n_resamples=n_bootstrap, seed=seed)
    return auroc(labels, scores), low, high


def recompute(scores, n_bootstrap=1000, seed=0, jobs=1):
    """One row per (run, test set, condition) with the CHECKED columns, from the scores alone.

    Rows keep the order they have in `scores`, which is the order they were
    scored in. The bootstrap draws by position, so the interval only comes out
    the same when that order is kept.
    """
    groups = [
        (key, group["label"].to_numpy(), group["score"].to_numpy(dtype=float))
        for key, group in scores.groupby(KEY, sort=False)
    ]
    tasks = [(labels, values, n_bootstrap, seed) for _, labels, values in groups]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            stats = list(pool.map(_auroc_with_interval, tasks, chunksize=2))
    else:
        stats = [_auroc_with_interval(task) for task in tasks]

    thresholds = run_thresholds(scores)
    rows = []
    for (key, labels, values), (value, low, high) in zip(groups, stats):
        fake = labels == 1
        threshold = thresholds.get(key[0], np.nan)
        fpr = fnr = np.nan
        if not np.isnan(threshold):
            called_fake = values > threshold
            fpr = called_fake[~fake].mean() if (~fake).any() else np.nan
            fnr = (~called_fake[fake]).mean() if fake.any() else np.nan
        rows.append(
            dict(zip(KEY, key))
            | {"n_real": int((~fake).sum()), "n_fake": int(fake.sum())}
            | {"auroc": value, "auroc_lo": low, "auroc_hi": high}
            | {"threshold": threshold, "fpr": fpr, "fnr": fnr}
        )
    return pd.DataFrame(rows, columns=KEY + CHECKED)


def compare(results, recomputed, tolerance=1e-6):
    """One row per stored or recomputed value, with a `status`.

    match        both are there and agree within the tolerance, or both are empty
    differs      both are there and disagree
    empty        the stored value is empty and the scores give one
    no scores    the stored value cannot be recomputed from the scores
    """
    both = results[KEY + CHECKED].merge(recomputed, on=KEY, how="outer", suffixes=("_stored", "_recomputed"))
    parts = []
    for column in CHECKED:
        part = both[KEY].copy()
        part["column"] = column
        part["stored"] = both[f"{column}_stored"].astype(float)
        part["recomputed"] = both[f"{column}_recomputed"].astype(float)
        parts.append(part)
    values = pd.concat(parts, ignore_index=True)
    values["difference"] = (values["stored"] - values["recomputed"]).abs()
    no_stored, no_recomputed = values["stored"].isna(), values["recomputed"].isna()
    values["status"] = np.select(
        [no_stored & no_recomputed, no_stored, no_recomputed, values["difference"] > tolerance],
        ["match", "empty", "no scores", "differs"],
        default="match",
    )
    return values


def key_problems(results, scores):
    """Ways the two tables fail to cover the same (run, test set, condition) groups once each."""
    problems = []
    repeated = results[results.duplicated(KEY, keep=False)]
    if len(repeated):
        problems.append(f"{repeated[KEY].drop_duplicates().shape[0]} groups have more than one row in results.parquet")
    in_results = set(map(tuple, results[KEY].drop_duplicates().to_numpy()))
    in_scores = set(map(tuple, scores[KEY].drop_duplicates().to_numpy()))
    for missing, where in [(in_results - in_scores, "scores.parquet"), (in_scores - in_results, "results.parquet")]:
        if missing:
            examples = ", ".join("/".join(key) for key in sorted(missing)[:3])
            problems.append(f"{len(missing)} groups are missing from {where}, for example {examples}")
    return problems


def pairing_problems(scores):
    """Ways the runs and conditions of one test set fail to share the same images and labels."""
    problems = []
    twice = int(scores.duplicated(KEY + ["id"]).sum())
    if twice:
        problems.append(f"{twice} rows repeat an image inside one run, test set and condition")
    for test_set, part in scores.groupby("test_set", sort=False):
        n_groups = part.groupby(["run_id", "condition"], sort=False).ngroups
        per_image = part.groupby("id", sort=False)["label"].agg(["size", "nunique"])
        not_everywhere = int((per_image["size"] != n_groups).sum())
        if not_everywhere:
            problems.append(f"{test_set}: {not_everywhere} of {len(per_image)} images are not scored by every run and condition")
        two_labels = int((per_image["nunique"] > 1).sum())
        if two_labels:
            problems.append(f"{test_set}: {two_labels} images carry both labels")
    return problems


def commits_off_ref(commits, ref="origin/main", repo="."):
    """commit -> why it does not count as on `ref`. Empty when every commit is an ancestor of it."""

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True).returncode == 0

    problems = {}
    for commit in commits:
        if not re.fullmatch(r"[0-9a-f]{7,40}", str(commit)):
            problems[commit] = "is not a commit hash"
        elif not git("cat-file", "-e", f"{commit}^{{commit}}"):
            problems[commit] = "is not in this clone"
        elif not git("merge-base", "--is-ancestor", commit, ref):
            problems[commit] = f"is not on {ref}"
    return problems


def check_folder(folder, args):
    """Print the report for one folder. Returns (every compared value, number of problems)."""
    results = pd.read_parquet(folder / "results.parquet")
    scores = pd.read_parquet(folder / "scores.parquet")
    print(f"\n{folder}: {len(results)} rows, {results['run_id'].nunique()} runs, {len(scores):,} scores")

    values = compare(results, recompute(scores, args.n_bootstrap, args.seed, args.jobs), args.tolerance)
    counts = values.groupby(["column", "status"], sort=False).size().unstack(fill_value=0)
    counts = counts.reindex(index=CHECKED, columns=["match", "differs", "empty", "no scores"], fill_value=0)
    counts["largest difference"] = values.groupby("column")["difference"].max().map("{:.1e}".format)
    print(textwrap.indent(counts.rename_axis(index=None, columns=None).to_string(), "  "))

    wrong = values[values["status"].isin(["differs", "no scores"])]
    for row in wrong.itertuples():
        print(f"  {row.status}: {row.run_id} {row.test_set} {row.condition} {row.column}"
              f"  stored {row.stored!r}  recomputed {row.recomputed!r}")  # fmt: skip

    problems = key_problems(results, scores) + pairing_problems(scores)
    commits = sorted(results["git_commit"].dropna().unique())
    off = commits_off_ref(commits, args.main_ref, args.repo)
    problems += [f"git_commit {commit} {reason}" for commit, reason in off.items()]
    if not off:
        print(f"  commits: {', '.join(c[:7] for c in commits)}, all on {args.main_ref}")
    for problem in problems:
        print(f"  problem: {problem}")
    if not problems:
        print("  the two tables cover the same groups, and every run and condition of a test set scored the same images")
    return values.assign(folder=str(folder)), len(wrong) + len(problems)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folders", nargs="+", type=Path, help="folders holding results.parquet and scores.parquet")
    p.add_argument("--tolerance", type=float, default=1e-6)
    p.add_argument("--n-bootstrap", type=int, default=1000, help="must match the scoring run for the intervals to agree")
    p.add_argument("--seed", type=int, default=0, help="the bootstrap seed the scoring run used")
    p.add_argument("--jobs", type=int, default=os.cpu_count(), help="processes for the bootstrap")
    p.add_argument("--main-ref", default="origin/main")
    p.add_argument("--repo", default=Path(__file__).resolve().parent.parent, help="clone to look the commits up in")
    p.add_argument("--out", type=Path, help="write every compared value to this CSV")
    args = p.parse_args()

    compared, n_problems = [], 0
    for folder in args.folders:
        values, n = check_folder(folder, args)
        compared.append(values)
        n_problems += n
    compared = pd.concat(compared, ignore_index=True)
    if args.out:
        compared[["folder"] + KEY + ["column", "stored", "recomputed", "difference", "status"]].to_csv(args.out, index=False)

    status = compared["status"].value_counts()
    print(f"\n{len(compared)} values across {len(args.folders)} folder(s): {status.get('match', 0)} match, "
          f"{status.get('differs', 0)} differ by more than {args.tolerance:g}, {status.get('empty', 0)} stored empty, "
          f"{status.get('no scores', 0)} cannot be recomputed. {n_problems} problems in all.")  # fmt: skip
    sys.exit(1 if n_problems else 0)


if __name__ == "__main__":
    main()
