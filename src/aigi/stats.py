"""L3: the statistics of the plan's rules 4 to 6, from saved scores.

    uv run python -m aigi.stats --scores results_a results_b --runs '^big500k-' \
        --name plain-500k --order input --out outputs/statistics/plain-500k-input \
        --manifests data/v2 --generators docs/generator_dates.csv

Reads `scores.parquet` (one row per run, test set, condition and image, from
aigi.evaluate) in each --scores folder and keeps the runs whose id matches
--runs. The model and the seed are read from the run id. A ladder is Atto,
Pico, Nano and Base with the same seeds for each.

The paired bootstrap (rule 4). Test images are resampled 1,000 times, reals and
fakes separately, as aigi.metrics.bootstrap_auroc does. One resample is used
for every model, seed and condition of a test set, so any two AUROCs that are
compared were computed on the same images. Each quantity is computed on the
seed-mean AUROC of each resample, and its interval is the 2.5th to 97.5th
percentile over the resamples. A comparison then has one of three outcomes:

    difference                 the interval excludes zero, the estimate is at
                               least 0.02 away from zero, and the sign is the
                               same in every seed
    no meaningful difference   the whole interval lies inside -0.02 to 0.02
    open                       anything else

Tables written to --out, each for every test set in the scores (rule 5):

    aurocs.csv             seed-mean AUROC of every model and condition, with its interval
    clean_size_effect.csv  a smaller model's clean AUROC minus a larger one's
    damage_drop.csv        clean AUROC minus AUROC under a condition, per model, with the
                           rule 6 verdict against the 0.10 limit and the rule 8 red flag
    drop_difference.csv    a smaller model's damage drop minus a larger one's
    how_small.csv          rule 6: the smallest model whose damage drop stays inside 0.10
    novelty.csv            AUROC on the fakes of one group of generators minus another
                           group's, each against every real of the test set. Needs
                           --manifests and --generators
    cross_dataset.csv      AUROC on one test set minus another. The two sets share no
                           image, so each side has its own resamples. The reals change
                           along with the generators, so this is not a generator effect
    error_rates.csv        reals called fake and fakes called real at each run's own
                           threshold, the score that 5% of its clean practice reals
                           exceed. Needs the practice split in the scores. The threshold
                           is fixed, and the test images are resampled
    by_architecture.csv    AUROC on the fakes of each architecture group of the manifest,
                           against every real of the test set. Needs --manifests, and a
                           manifest whose fakes have an `architecture`

With --against-scores and --against-runs a second ladder, scored on the same
images, is compared with the first on the same resamples:

    ladder_difference.csv  this ladder's AUROC minus the other's, judged by rule 4, and
                           the same difference for the two error rates

A seed of one model is paired with the same seed number of the other model for
the per-seed sign. Seed numbers of two models share nothing but the number.

Two samples of one test set (task L4). --test-sets keeps only the named test
sets. --only-generators-in takes a manifest and drops, from every test set that
is kept, the fakes of a generator that has no fake in that manifest. The reals
all stay. With both, the first OpenFake sample can be scored on the generators
it shares with a second sample:

    ... --test-sets openfake --manifests data/v2 \
        --only-generators-in data/openfake_confirmation/data/v2/openfake/manifest_clean.parquet
"""

import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from aigi.metrics import fixed_fpr_threshold

MODELS = ["atto", "pico", "nano", "base"]  # smallest first
CLEAN = "clean"
MEANINGFUL = 0.02  # rule 4
DROP_LIMIT = 0.10  # rule 6
LEVEL = 0.95
GROUP_PAIRS = [("in_training", "absent"), ("same_family", "absent")]  # novelty.csv
TARGET_FPR = 0.05  # the practice threshold, as in scripts/fill_thresholds.py
PRACTICE = "practice"
ARCHITECTURE = "architecture: "  # prefix of the fake groups made from a manifest's architecture column


def parse_run(run_id: str) -> tuple[str, int]:
    """The model and the seed in a run id. A run id with no `-s<number>` is seed 0."""
    models = [m for m in MODELS if re.search(rf"(^|-){m}(-|$)", run_id)]
    if len(models) != 1:
        raise ValueError(f"cannot read one model name out of run id {run_id!r}")
    seed = re.search(r"-s(\d+)(-|$)", run_id)
    return models[0], int(seed.group(1)) if seed else 0


class Ranking:
    """One score vector, sorted once, so that the AUROC of any resample is one pass over it."""

    def __init__(self, scores):
        scores = np.asarray(scores, dtype=float)
        self.order = np.argsort(scores, kind="stable")
        in_order = scores[self.order]
        starts = np.flatnonzero(np.r_[True, in_order[1:] != in_order[:-1]])
        # Images with the same score form one group. With no ties every group is one image.
        self.tie_starts = None if len(starts) == len(scores) else starts

    def auroc(self, fake_counts, real_counts) -> float:
        """AUROC of a resample. `fake_counts[i]` is how often image i was drawn as a fake, and
        `real_counts[i]` how often as a real, so one of the two is zero for every image.
        Ties count half, as in aigi.metrics.auroc."""
        fakes, reals = fake_counts[self.order], real_counts[self.order]
        if self.tie_starts is not None:
            fakes = np.add.reduceat(fakes, self.tie_starts)
            reals = np.add.reduceat(reals, self.tie_starts)
        reals_below = np.cumsum(reals) - reals
        return float(np.sum(fakes * (reals_below + 0.5 * reals)) / (fakes.sum() * reals.sum()))


def resample_counts(labels, n_resamples: int, seed: int):
    """Yield (fake_counts, real_counts): first the images as they are, then `n_resamples`
    resamples in which the reals and the fakes are each drawn with replacement."""
    is_fake = np.asarray(labels).astype(bool)
    fake_idx, real_idx = np.flatnonzero(is_fake), np.flatnonzero(~is_fake)
    if len(fake_idx) == 0 or len(real_idx) == 0:
        raise ValueError("AUROC needs at least one real and one fake")
    yield is_fake.astype(float), (~is_fake).astype(float)
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        fake_counts, real_counts = np.zeros(len(is_fake)), np.zeros(len(is_fake))
        fake_counts[fake_idx] = np.bincount(rng.integers(0, len(fake_idx), len(fake_idx)), minlength=len(fake_idx))
        real_counts[real_idx] = np.bincount(rng.integers(0, len(real_idx), len(real_idx)), minlength=len(real_idx))
        yield fake_counts, real_counts


def bootstrap_aurocs(labels, scores, n_resamples: int = 1000, seed: int = 0, fake_groups=None):
    """AUROC of every score vector on the images as they are and on each resample.

    `scores` has one row per image and any further axes (model, seed, condition). Returns
    {group: array}: the array has the further axes of `scores` after a first axis of length
    1 + n_resamples, whose entry 0 is the AUROC on the images as they are. The group "all"
    uses every fake. `fake_groups` maps a name to a mask over the images, and the AUROC of
    that group counts only its fakes, against every real. A group with no fake is left out.
    """
    scores = np.asarray(scores, dtype=float)
    vectors = scores.reshape(len(scores), -1)
    rankings = [Ranking(vectors[:, j]) for j in range(vectors.shape[1])]
    is_fake = np.asarray(labels).astype(bool)
    masks = {"all": np.ones(len(scores), bool)}
    for name, mask in (fake_groups or {}).items():
        mask = np.asarray(mask, bool)
        if (mask & is_fake).any():
            masks[name] = mask
    out = {name: np.empty((1 + n_resamples, len(rankings))) for name in masks}
    for i, (fake_counts, real_counts) in enumerate(resample_counts(labels, n_resamples, seed)):
        for name, mask in masks.items():
            counts = fake_counts if name == "all" else fake_counts * mask
            if counts.sum() == 0:  # a resample that drew no fake of a small group
                out[name][i] = np.nan
                continue
            out[name][i] = [r.auroc(counts, real_counts) for r in rankings]
    return {name: values.reshape((1 + n_resamples,) + scores.shape[1:]) for name, values in out.items()}


def interval(resampled, level: float = LEVEL) -> tuple[float, float]:
    alpha = (1 - level) / 2
    low, high = np.nanquantile(resampled, [alpha, 1 - alpha])
    return float(low), float(high)


def compare(per_seed, resampled) -> dict:
    """Rule 4 for one quantity that is a difference.

    `per_seed` is the quantity in each seed, on the images as they are. `resampled` is the
    quantity on the seed-mean AUROC of each resample.
    """
    per_seed = np.asarray(per_seed, dtype=float)
    estimate = float(per_seed.mean())
    low, high = interval(resampled)
    same_sign = bool((per_seed > 0).all() or (per_seed < 0).all())
    if (low > 0 or high < 0) and abs(estimate) >= MEANINGFUL and same_sign:
        outcome = "difference"
    elif low > -MEANINGFUL and high < MEANINGFUL:
        outcome = "no meaningful difference"
    else:
        outcome = "open"
    return {"estimate": estimate, "low": low, "high": high,
            "per_seed": " ".join(f"{v:+.4f}" for v in per_seed), "same_sign_in_every_seed": same_sign, "outcome": outcome}


def within_limit(low: float, high: float) -> str:
    """Rule 6 for one damage drop: inside the 0.10 limit, over it, or open."""
    if high < DROP_LIMIT:
        return "inside"
    if low > DROP_LIMIT:
        return "over"
    return "open"


class LadderScores:
    """The scores of one ladder on one test set, lined up image by image."""

    def __init__(self, scores: pd.DataFrame, test_set: str):
        rows = scores[scores["test_set"] == test_set]
        parsed = {run_id: parse_run(run_id) for run_id in rows["run_id"].unique()}
        seeds = {model: sorted(s for m, s in parsed.values() if m == model) for model in MODELS}
        if any(not seeds[m] for m in MODELS) or len({tuple(s) for s in seeds.values()}) != 1:
            raise ValueError(f"{test_set}: every model needs the same seeds, got {seeds}")
        if len(parsed) != len(set(parsed.values())):
            raise ValueError(f"{test_set}: two runs have the same model and seed: {sorted(parsed)}")
        self.test_set = test_set
        self.seeds = seeds[MODELS[0]]
        self.conditions = [CLEAN] + sorted(c for c in rows["condition"].unique() if c != CLEAN)
        wide = rows.pivot(index="id", columns=["run_id", "condition"], values="score").sort_index()
        if wide.isna().any().any():
            raise ValueError(f"{test_set}: not every run scored every image under every condition")
        labels = rows.groupby("id")["label"].agg(["min", "max"]).sort_index()
        if (labels["min"] != labels["max"]).any():
            raise ValueError(f"{test_set}: an image has two labels")
        self.ids = wide.index.to_numpy()
        self.labels = labels["max"].to_numpy()
        run_of = {key: run_id for run_id, key in parsed.items()}
        self.scores = np.stack([
            np.stack([
                np.stack([wide[(run_of[(model, seed)], c)].to_numpy() for c in self.conditions], axis=-1)
                for seed in self.seeds], axis=-2)
            for model in MODELS], axis=-3)  # image, model, seed, condition

    def condition(self, name: str) -> int:
        return self.conditions.index(name)


def auroc_rows(data: LadderScores, aurocs) -> list[dict]:
    rows = []
    for m, model in enumerate(MODELS):
        for c, condition in enumerate(data.conditions):
            per_seed = aurocs[0, m, :, c]
            low, high = interval(aurocs[1:, m, :, c].mean(axis=1))
            rows.append({"test_set": data.test_set, "model": model, "condition": condition, "auroc": float(per_seed.mean()),
                         "low": low, "high": high, "per_seed": " ".join(f"{v:.4f}" for v in per_seed)})
    return rows


def clean_size_effect_rows(data: LadderScores, aurocs) -> list[dict]:
    clean = aurocs[..., data.condition(CLEAN)]  # resample, model, seed
    rows = []
    for small, large in combinations(range(len(MODELS)), 2):
        difference = clean[:, small] - clean[:, large]
        rows.append({"test_set": data.test_set, "model": MODELS[small], "against": MODELS[large],
                     **compare(difference[0], difference[1:].mean(axis=1))})
    return rows


def damage_drops(data: LadderScores, aurocs):
    """Clean AUROC minus AUROC under each damaged condition: resample, model, seed, damaged condition."""
    clean = data.condition(CLEAN)
    damaged = [c for c in range(len(data.conditions)) if c != clean]
    return aurocs[..., [clean]] - aurocs[..., damaged], [data.conditions[c] for c in damaged]


def damage_drop_rows(data: LadderScores, aurocs) -> list[dict]:
    drops, damaged = damage_drops(data, aurocs)
    rows = []
    for m, model in enumerate(MODELS):
        for c, condition in enumerate(damaged):
            row = compare(drops[0, m, :, c], drops[1:, m, :, c].mean(axis=1))
            rows.append({"test_set": data.test_set, "model": model, "condition": condition, **row,
                         "against_0.10_limit": within_limit(row["low"], row["high"]),
                         # Rule 8: a damaged condition above clean with an interval that excludes zero.
                         "red_flag_damage_helps": row["high"] < 0})
    return rows


def drop_difference_rows(data: LadderScores, aurocs) -> list[dict]:
    drops, damaged = damage_drops(data, aurocs)
    rows = []
    for small, large in combinations(range(len(MODELS)), 2):
        for c, condition in enumerate(damaged):
            difference = drops[:, small, :, c] - drops[:, large, :, c]
            rows.append({"test_set": data.test_set, "model": MODELS[small], "against": MODELS[large], "condition": condition,
                         **compare(difference[0], difference[1:].mean(axis=1))})
    return rows


def how_small_rows(drop_rows: list[dict]) -> list[dict]:
    """Rule 6: for each test set and damaged condition, the smallest model inside the limit."""
    table = pd.DataFrame(drop_rows)
    rows = []
    for (test_set, condition), group in table.groupby(["test_set", "condition"], sort=False):
        verdicts = group.set_index("model")["against_0.10_limit"].reindex(MODELS)
        inside = [m for m in MODELS if verdicts[m] == "inside"]
        if not inside:
            answer = "no tested model stays inside the limit"
        elif inside[0] == MODELS[0]:
            answer = f"at least as small as {MODELS[0]}, the smallest we tested"
        else:
            answer = inside[0]
        rows.append({"test_set": test_set, "condition": condition, "smallest_model_inside": answer,
                     **{f"{m}_drop": verdicts[m] for m in MODELS}})
    return rows


def novelty_rows(data: LadderScores, by_group: dict, group_sizes: dict) -> list[dict]:
    """AUROC on the fakes of one group of generators minus another's, both against every real."""
    rows = []
    for first, second in GROUP_PAIRS:
        for m, model in enumerate(MODELS):
            for c, condition in enumerate(data.conditions):
                row = {"test_set": data.test_set, "model": model, "condition": condition, "fakes": first, "minus_fakes": second,
                       "n_generators": group_sizes.get(first, 0), "n_generators_minus": group_sizes.get(second, 0)}
                if first in by_group and second in by_group:
                    difference = by_group[first][:, m, :, c] - by_group[second][:, m, :, c]
                    row.update(compare(difference[0], difference[1:].mean(axis=1)))
                else:
                    missing = first if first not in by_group else second
                    row["outcome"] = f"blank: the test set has no {missing} generator"
                rows.append(row)
    return rows


def cross_dataset_rows(per_test_set: dict) -> list[dict]:
    """Seed-mean AUROC on one test set minus another's. The resamples of the two sets are independent."""
    rows = []
    for (first, (data, aurocs)), (second, (other, other_aurocs)) in combinations(per_test_set.items(), 2):
        if data.seeds != other.seeds:
            continue
        for m, model in enumerate(MODELS):
            for condition in data.conditions:
                if condition not in other.conditions:
                    continue
                difference = aurocs[:, m, :, data.condition(condition)] - other_aurocs[:, m, :, other.condition(condition)]
                rows.append({"test_set": first, "minus_test_set": second, "model": model, "condition": condition,
                             **compare(difference[0], difference[1:].mean(axis=1))})
    return rows


def practice_thresholds(practice: LadderScores) -> np.ndarray:
    """One threshold per model and seed: the score that 5% of its clean practice reals exceed."""
    clean = practice.scores[..., practice.condition(CLEAN)]  # image, model, seed
    return np.array([[fixed_fpr_threshold(practice.labels, clean[:, m, s], TARGET_FPR) for s in range(clean.shape[2])]
                     for m in range(clean.shape[1])])


def bootstrap_error_rates(data: LadderScores, thresholds: np.ndarray, n_resamples: int, seed: int):
    """(fpr, fnr), each with the axes resample, model, seed, condition. Entry 0 is the images as
    they are. The resamples are the ones bootstrap_aurocs draws for the same labels and seed."""
    called_fake = (data.scores > thresholds[None, :, :, None]).reshape(len(data.scores), -1).astype(float)
    shape = (1 + n_resamples,) + data.scores.shape[1:]
    fpr, fnr = np.empty((1 + n_resamples, called_fake.shape[1])), np.empty((1 + n_resamples, called_fake.shape[1]))
    for i, (fake_counts, real_counts) in enumerate(resample_counts(data.labels, n_resamples, seed)):
        fpr[i] = real_counts @ called_fake / real_counts.sum()
        fnr[i] = fake_counts @ (1 - called_fake) / fake_counts.sum()
    return fpr.reshape(shape), fnr.reshape(shape)


def error_rate_rows(data: LadderScores, fpr, fnr) -> list[dict]:
    rows = []
    for m, model in enumerate(MODELS):
        for c, condition in enumerate(data.conditions):
            row = {"test_set": data.test_set, "model": model, "condition": condition}
            for name, rates in [("fpr", fpr), ("fnr", fnr)]:
                per_seed = rates[0, m, :, c]
                low, high = interval(rates[1:, m, :, c].mean(axis=1))
                row.update({name: float(per_seed.mean()), f"{name}_low": low, f"{name}_high": high,
                            f"{name}_per_seed": " ".join(f"{v:.4f}" for v in per_seed)})
            rows.append(row)
    return rows


def architecture_groups(data: LadderScores, manifests: Path):
    """Masks over the images for each architecture group of the fakes, and each group's
    number of generators and of fakes. None if the manifest has no architecture for its fakes."""
    manifest_path = manifests / data.test_set / "manifest_clean.parquet"
    if not manifest_path.exists() or "architecture" not in pd.read_parquet(manifest_path).columns:
        return None
    manifest = pd.read_parquet(manifest_path, columns=["id", "label", "generator", "architecture"]).set_index("id").reindex(data.ids)
    fakes = manifest[manifest["label"] == 1]
    if fakes["architecture"].isna().all():
        return None
    masks = {ARCHITECTURE + name: ((manifest["label"] == 1) & (manifest["architecture"] == name)).to_numpy()
             for name in sorted(fakes["architecture"].dropna().unique())}
    sizes = fakes.groupby("architecture").agg(n_generators=("generator", "nunique"), n_fakes=("generator", "size"))
    return masks, sizes


def architecture_rows(data: LadderScores, by_group: dict, sizes: pd.DataFrame) -> list[dict]:
    rows = []
    for name in sizes.index:
        aurocs = by_group[ARCHITECTURE + name]
        for row in auroc_rows(data, aurocs):
            rows.append({"test_set": row.pop("test_set"), "architecture": name, "n_generators": int(sizes.loc[name, "n_generators"]),
                         "n_fakes": int(sizes.loc[name, "n_fakes"]), **row})
    return rows


def ladder_difference_rows(data: LadderScores, other: LadderScores, against: str, n_resamples: int, seed: int,
                           thresholds=None, other_thresholds=None) -> list[dict]:
    """This ladder minus another one scored on the same images, on the same resamples."""
    if not (np.array_equal(data.ids, other.ids) and np.array_equal(data.labels, other.labels)
            and data.seeds == other.seeds and data.conditions == other.conditions):
        raise ValueError(f"{data.test_set}: the two ladders were not scored on the same images, seeds and conditions")
    aurocs = bootstrap_aurocs(data.labels, data.scores, n_resamples, seed)["all"]
    other_aurocs = bootstrap_aurocs(other.labels, other.scores, n_resamples, seed)["all"]
    rates = None
    if thresholds is not None and other_thresholds is not None:
        rates = [a - b for a, b in zip(bootstrap_error_rates(data, thresholds, n_resamples, seed),
                                       bootstrap_error_rates(other, other_thresholds, n_resamples, seed))]
    rows = []
    for m, model in enumerate(MODELS):
        for c, condition in enumerate(data.conditions):
            difference = aurocs[:, m, :, c] - other_aurocs[:, m, :, c]
            row = {"test_set": data.test_set, "model": model, "condition": condition, "against": against,
                   "auroc": float(aurocs[0, m, :, c].mean()), "auroc_against": float(other_aurocs[0, m, :, c].mean()),
                   **compare(difference[0], difference[1:].mean(axis=1))}
            for name, rate in zip(["fpr", "fnr"], rates or []):
                low, high = interval(rate[1:, m, :, c].mean(axis=1))
                row.update({f"{name}_minus": float(rate[0, m, :, c].mean()), f"{name}_low": low, f"{name}_high": high})
            rows.append(row)
    return rows


def generator_groups(data: LadderScores, manifests: Path, generators: pd.DataFrame):
    """Masks over the images for each training status of the generators (task V8), and how
    many generators have each status. None if this test set has no manifest or no status."""
    manifest_path = manifests / data.test_set / "manifest_clean.parquet"
    status = generators[generators["dataset"] == data.test_set].set_index("generator")["v8_training_status"]
    if not manifest_path.exists() or status.empty:
        return None
    manifest = pd.read_parquet(manifest_path, columns=["id", "label", "generator"]).set_index("id").reindex(data.ids)
    is_fake = manifest["label"] == 1
    if manifest["label"].isna().any() or not manifest.loc[is_fake, "generator"].isin(status.index).all():
        raise ValueError(f"{data.test_set}: a scored image has no manifest row, or a generator has no training status")
    of_image = manifest["generator"].map(status).where(is_fake)
    masks = {name: (of_image == name).to_numpy() for name in status.unique()}
    return masks, status.value_counts().to_dict()


def keep_generators(scores: pd.DataFrame, manifests: Path, generators: set) -> pd.DataFrame:
    """`scores` without the fakes whose generator is not in `generators`. Prints what was dropped."""
    kept = []
    for test_set, rows in scores.groupby("test_set", sort=False):
        manifest = pd.read_parquet(manifests / test_set / "manifest_clean.parquet", columns=["id", "label", "generator"])
        fakes = manifest[manifest["label"] == 1]
        dropped = fakes[~fakes["generator"].isin(generators)]
        if len(dropped) == len(fakes):
            raise ValueError(f"{test_set}: none of its generators is in the manifest given, so no fake would be left")
        names = sorted(dropped["generator"].unique())
        print(f"{test_set}: {len(dropped)} fakes of {len(names)} generators left out: {' '.join(names) or 'none'}")
        kept.append(rows[~rows["id"].isin(set(dropped["id"]))])
    return pd.concat(kept)


def tables(scores: pd.DataFrame, n_resamples: int = 1000, seed: int = 0, manifests=None, generators=None,
           against: pd.DataFrame = None, against_name: str = "") -> dict:
    """Every table, as {file name: DataFrame}, for the runs in `scores`. `against` holds the
    scores of a second ladder to compare with."""
    names = ["aurocs", "clean_size_effect", "damage_drop", "drop_difference", "novelty", "error_rates", "by_architecture",
             "ladder_difference"]
    out = {name: [] for name in names}
    test_sets = sorted(scores["test_set"].unique())
    thresholds = practice_thresholds(LadderScores(scores, PRACTICE)) if PRACTICE in test_sets else None
    other_thresholds = None
    if against is not None and PRACTICE in set(against["test_set"]):
        other_thresholds = practice_thresholds(LadderScores(against, PRACTICE))
    per_test_set = {}
    for test_set in test_sets:
        data = LadderScores(scores, test_set)
        groups = generator_groups(data, Path(manifests), generators) if manifests and generators is not None else None
        architectures = architecture_groups(data, Path(manifests)) if manifests else None
        fake_groups = {**(groups[0] if groups else {}), **(architectures[0] if architectures else {})}
        by_group = bootstrap_aurocs(data.labels, data.scores, n_resamples, seed, fake_groups=fake_groups)
        aurocs = by_group["all"]
        per_test_set[test_set] = (data, aurocs)
        out["aurocs"] += auroc_rows(data, aurocs)
        out["clean_size_effect"] += clean_size_effect_rows(data, aurocs)
        out["damage_drop"] += damage_drop_rows(data, aurocs)
        out["drop_difference"] += drop_difference_rows(data, aurocs)
        if groups:
            out["novelty"] += novelty_rows(data, by_group, groups[1])
        if architectures:
            out["by_architecture"] += architecture_rows(data, by_group, architectures[1])
        if thresholds is not None:
            out["error_rates"] += error_rate_rows(data, *bootstrap_error_rates(data, thresholds, n_resamples, seed))
        if against is not None and test_set in set(against["test_set"]):
            out["ladder_difference"] += ladder_difference_rows(data, LadderScores(against, test_set), against_name, n_resamples, seed,
                                                               thresholds, other_thresholds)
    out["how_small"] = how_small_rows(out["damage_drop"])
    out["cross_dataset"] = cross_dataset_rows(per_test_set)
    return {name: pd.DataFrame(rows) for name, rows in out.items()}


def read_scores(folders, runs: str, test_sets=None) -> pd.DataFrame:
    """The scores of the runs whose id matches `runs`, from the scores.parquet of each folder."""
    scores = pd.concat(pd.read_parquet(Path(folder) / "scores.parquet") for folder in folders)
    wanted = re.compile(runs)
    scores = scores[scores["run_id"].isin({run_id for run_id in scores["run_id"].unique() if wanted.search(run_id)})]
    if scores.empty:
        raise SystemExit(f"no run id in {folders} matches {runs!r}")
    if scores.duplicated(["run_id", "test_set", "condition", "id"]).any():
        raise SystemExit("a run has two scores for one image and condition: the folders overlap")
    if test_sets:
        scores = scores[scores["test_set"].isin(test_sets)]
        if scores.empty:
            raise SystemExit(f"none of the test sets {test_sets} is in the scores")
    return scores


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scores", nargs="+", required=True, help="results folders that hold a scores.parquet")
    p.add_argument("--runs", required=True, help="a regular expression; the runs whose id it matches are the ladder")
    p.add_argument("--name", required=True, help="what to call this ladder in the tables")
    p.add_argument("--order", required=True, choices=["input", "platform"], help="the damage order these scores were made in")
    p.add_argument("--out", required=True)
    p.add_argument("--manifests", help="a folder with <test set>/manifest_clean.parquet, for novelty.csv")
    p.add_argument("--generators", help="docs/generator_dates.csv, for novelty.csv")
    p.add_argument("--test-sets", nargs="+", help="only these test sets. Default: every one in the scores")
    p.add_argument("--only-generators-in", metavar="MANIFEST",
                   help="drop the fakes of generators that have no fake in this manifest. Needs --manifests")
    p.add_argument("--against-scores", nargs="+", help="results folders of a second ladder, scored on the same images")
    p.add_argument("--against-runs", help="a regular expression for the second ladder's run ids")
    p.add_argument("--against-name", default="other", help="what to call the second ladder in ladder_difference.csv")
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    scores = read_scores(args.scores, args.runs, args.test_sets)
    if args.only_generators_in:
        if not args.manifests:
            raise SystemExit("--only-generators-in needs --manifests")
        shared = pd.read_parquet(args.only_generators_in, columns=["label", "generator"])
        scores = keep_generators(scores, Path(args.manifests), set(shared.loc[shared["label"] == 1, "generator"]))
    run_ids = sorted(scores["run_id"].unique())
    print(f"{args.name}, {args.order} order: {len(run_ids)} runs: {' '.join(run_ids)}")

    generators = pd.read_csv(args.generators) if args.generators else None
    against = None
    if args.against_scores:
        if not args.against_runs:
            raise SystemExit("--against-scores needs --against-runs")
        against = read_scores(args.against_scores, args.against_runs, args.test_sets)
        if args.only_generators_in:
            against = keep_generators(against, Path(args.manifests), set(shared.loc[shared["label"] == 1, "generator"]))
    result = tables(scores, args.resamples, args.seed, args.manifests, generators, against, args.against_name)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in result.items():
        if table.empty:
            continue
        table.insert(0, "ladder", args.name)
        table.insert(1, "order", args.order)
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
    print(result["how_small"].to_string(index=False))
    print(f"written to {out}")
    return result


if __name__ == "__main__":
    main()
