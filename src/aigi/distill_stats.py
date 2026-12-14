"""K4: the statistics of the plan's rule 7, from saved scores.

    uv run python -m aigi.distill_stats --scores results_distillation results_ladder \
        --teacher big500koi-base-s0-lr5e5 --order input --out outputs/statistics/distillation-input

Reads `scores.parquet` in each --scores folder. A run id with `-taught-` in it is
a taught student, one with `-control-` is its control (the same code path with
alpha 0), and the same id without either word is the run of the original
ladder. The teacher is one run, named by --teacher. The students are Atto and
Pico, with the same seeds in every arm.

Every quantity is a difference of seed-mean AUROCs on the same resamples of the
test images, and is judged by rule 4 as aigi.stats does (aigi.stats.compare).

Tables written to --out, each for every test set in the scores:

    gain.csv                  taught minus control, per student and condition
    gain_damaged_minus_clean.csv
                              hypothesis 2: the gain under a damaged condition minus the
                              gain on clean
    gain_atto_minus_pico.csv  hypothesis 3: Atto's gain minus Pico's
    gap_closed.csv            (taught - control) / (teacher - control). Blank where the
                              teacher leads the control by less than 0.02, because the
                              ratio is then noise
    five_crop_cost.csv        control minus the original ladder's run: what training on
                              five fixed crops costs against random crops. Written only
                              when the original runs are in the scores
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from aigi.stats import CLEAN, MEANINGFUL, bootstrap_aurocs, compare, interval, parse_run

STUDENTS = ["atto", "pico"]
ARMS = ["taught", "control", "original"]


def arm_of(run_id: str) -> str:
    for arm in ["taught", "control"]:
        if f"-{arm}-" in run_id:
            return arm
    return "original"


class DistillationScores:
    """The scores of the students and the teacher on one test set, lined up image by image."""

    def __init__(self, scores: pd.DataFrame, test_set: str, teacher: str):
        rows = scores[scores["test_set"] == test_set]
        run_ids = set(rows["run_id"].unique())
        if teacher not in run_ids:
            raise ValueError(f"{test_set}: the teacher run {teacher!r} is not in the scores")
        runs = {}
        for run_id in run_ids - {teacher}:
            model, seed = parse_run(run_id)
            if model in STUDENTS:
                if (arm_of(run_id), model, seed) in runs:
                    raise ValueError(f"{test_set}: two runs are the same arm, model and seed: {run_id}")
                runs[(arm_of(run_id), model, seed)] = run_id
        seeds = {(arm, model): sorted(s for a, m, s in runs if (a, m) == (arm, model)) for arm in ARMS for model in STUDENTS}
        needed = {key: value for key, value in seeds.items() if key[0] != "original"}
        if any(not s for s in needed.values()) or len({tuple(s) for s in needed.values()}) != 1:
            raise ValueError(f"{test_set}: taught and control need the same seeds for each student, got {needed}")
        self.test_set = test_set
        self.seeds = seeds[("taught", STUDENTS[0])]
        self.has_original = all(seeds[("original", model)] == self.seeds for model in STUDENTS)
        self.arms = ARMS if self.has_original else ARMS[:2]
        self.conditions = [CLEAN] + sorted(c for c in rows["condition"].unique() if c != CLEAN)

        used = [runs[(arm, model, seed)] for arm in self.arms for model in STUDENTS for seed in self.seeds] + [teacher]
        wide = rows[rows["run_id"].isin(used)].pivot(index="id", columns=["run_id", "condition"], values="score").sort_index()
        if wide.isna().any().any():
            raise ValueError(f"{test_set}: not every run scored every image under every condition")
        labels = rows.groupby("id")["label"].agg(["min", "max"]).sort_index().loc[wide.index]
        if (labels["min"] != labels["max"]).any():
            raise ValueError(f"{test_set}: an image has two labels")
        self.labels = labels["max"].to_numpy()

        def of_run(run_id):
            return np.stack([wide[(run_id, c)].to_numpy() for c in self.conditions], axis=-1)

        self.students = np.stack([
            np.stack([np.stack([of_run(runs[(arm, model, seed)]) for seed in self.seeds], axis=-2) for model in STUDENTS], axis=-3)
            for arm in self.arms], axis=-4)  # image, arm, student, seed, condition
        self.teacher = of_run(teacher)  # image, condition

    def aurocs(self, n_resamples: int, seed: int):
        """AUROC on the images as they are (entry 0) and on each resample. The same seed gives
        the students and the teacher the same resamples."""
        students = bootstrap_aurocs(self.labels, self.students, n_resamples, seed)["all"]
        teacher = bootstrap_aurocs(self.labels, self.teacher, n_resamples, seed)["all"]
        return students, teacher


def tables(scores: pd.DataFrame, teacher: str, n_resamples: int = 1000, seed: int = 0) -> dict:
    """Every table, as {file name: DataFrame}."""
    out = {name: [] for name in ["gain", "gain_damaged_minus_clean", "gain_atto_minus_pico", "gap_closed", "five_crop_cost"]}
    for test_set in sorted(scores["test_set"].unique()):
        data = DistillationScores(scores, test_set, teacher)
        aurocs, teacher_aurocs = data.aurocs(n_resamples, seed)  # resample, arm, student, seed, condition
        taught, control = aurocs[:, 0], aurocs[:, 1]
        gain = taught - control  # resample, student, seed, condition
        clean = data.conditions.index(CLEAN)
        for m, model in enumerate(STUDENTS):
            for c, condition in enumerate(data.conditions):
                key = {"test_set": test_set, "model": model, "condition": condition}
                out["gain"].append({**key, "taught": float(taught[0, m, :, c].mean()), "control": float(control[0, m, :, c].mean()),
                                    **compare(gain[0, m, :, c], gain[1:, m, :, c].mean(axis=1))})
                if c != clean:
                    more = gain[:, m, :, c] - gain[:, m, :, clean]
                    out["gain_damaged_minus_clean"].append({**key, **compare(more[0], more[1:].mean(axis=1))})

                # The teacher is one run, so its lead is over the seed-mean of the control.
                lead = teacher_aurocs[:, c] - control[:, m, :, c].mean(axis=1)
                low, high = interval(lead[1:])
                row = {**key, "teacher": float(teacher_aurocs[0, c]), "control": float(control[0, m, :, c].mean()),
                       "teacher_lead": float(lead[0]), "lead_low": low, "lead_high": high,
                       "gap_closed": np.nan, "gap_closed_low": np.nan, "gap_closed_high": np.nan, "note": ""}
                if lead[0] >= MEANINGFUL:
                    closed = gain[:, m, :, c].mean(axis=1) / lead
                    row["gap_closed"] = float(closed[0])
                    row["gap_closed_low"], row["gap_closed_high"] = interval(closed[1:])
                else:
                    row["note"] = f"blank: the teacher leads the control by less than {MEANINGFUL}"
                out["gap_closed"].append(row)

                if data.has_original:
                    cost = control[:, m, :, c] - aurocs[:, 2, m, :, c]
                    out["five_crop_cost"].append({**key, **compare(cost[0], cost[1:].mean(axis=1))})
        for c, condition in enumerate(data.conditions):
            more = gain[:, 0, :, c] - gain[:, 1, :, c]
            out["gain_atto_minus_pico"].append({"test_set": test_set, "condition": condition, **compare(more[0], more[1:].mean(axis=1))})
    return {name: pd.DataFrame(rows) for name, rows in out.items()}


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scores", nargs="+", required=True, help="results folders that hold a scores.parquet")
    p.add_argument("--teacher", required=True, help="run id of the teacher")
    p.add_argument("--runs", default=".", help="a regular expression; only runs whose id it matches are read")
    p.add_argument("--test-sets", nargs="+", help="only these test sets. Default: every one in the scores")
    p.add_argument("--order", required=True, choices=["input", "platform"], help="the damage order these scores were made in")
    p.add_argument("--out", required=True)
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    scores = pd.concat(pd.read_parquet(Path(folder) / "scores.parquet") for folder in args.scores)
    wanted = re.compile(args.runs)
    keep = {run_id for run_id in scores["run_id"].unique() if wanted.search(run_id)}
    scores = scores[scores["run_id"].isin(keep)]
    if args.test_sets:
        scores = scores[scores["test_set"].isin(args.test_sets)]
    if scores.empty:
        raise SystemExit(f"no scores in {args.scores} for runs matching {args.runs!r} and these test sets")
    if scores.duplicated(["run_id", "test_set", "condition", "id"]).any():
        raise SystemExit("a run has two scores for one image and condition: the folders overlap")
    print(f"{args.order} order, teacher {args.teacher}: {len(keep)} runs read")

    result = tables(scores, args.teacher, args.resamples, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in result.items():
        if table.empty:
            continue
        table.insert(0, "order", args.order)
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
    print(result["gain"].drop(columns=["per_seed"]).to_string(index=False))
    print(f"written to {out}")
    return result


if __name__ == "__main__":
    main()
