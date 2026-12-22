"""Write the report's numbers and tables from the statistics tables.

    uv run python scripts/report_numbers.py

Reads the CSV files that `aigi.stats` and `aigi.distill_stats` wrote, in
`docs/results/statistics/<run>/`, and the tables beside them that `text_macros`,
`source_macros` and `retrain_macros` name below, and writes into `report/`:

    numbers.tex                 one macro per number, for use in the text
    tables/ladder_aurocs.tex    seed-mean AUROC of every model and condition, both ladders
    tables/size_and_damage.tex  hypothesis 1: each smaller model against Base, on clean
                                AUROC and on the damage drop
    tables/how_small.tex        rule 6: each model's damage drop against the 0.10 limit
    tables/distillation.tex     rule 7: the gain from distillation, both sets of runs
    tables/confirmation.tex     task L4: the first OpenFake sample beside the confirmation
                                sample, on the generators the two share
    tables/ladder_difference.tex  AUROC with Open Images minus AUROC on the plain 500K
                                ladder, with rule 4's marks
    tables/by_architecture.tex  clean AUROC on the fakes of each architecture group of
                                Eval, both ladders
    tables/same_family.tex      AUROC on same-family fakes minus AUROC on absent fakes,
                                headline ladder, with the comparison rule's marks
    tables/error_rate_change.tex  change in the two error rates on clean images, Open
                                Images ladder minus the plain 500K ladder

A table file holds a `tabular` only. The section that uses it supplies the float,
the caption and the label:

    \\begin{table}[t]\\centering\\small
      \\input{tables/size_and_damage}
      \\caption{...}\\label{tab:size}
    \\end{table}

`ladder_aurocs` spans both columns and goes in a `table*`. The others fit one
column at \\small.

In `size_and_damage` every number is a smaller model's value minus Base's: its
clean AUROC, then its damage drop under each condition. In `distillation` every
number is taught minus control. Marks: an asterisk is rule 4's "difference", a
small circle is "open", and no mark is "no meaningful difference". In `confirmation`
"first" is the first OpenFake sample on the generators both samples have and "new"
is the confirmation sample. In `how_small`
a damage drop is "in" when its whole interval is under 0.10, "over" when its
whole interval is above, and "open" otherwise. The tables are in input order
(damage on the 256 crop), the primary measure. Platform order is in the macros.

Macro names are built from the parts of a number, in this order, each with a
capital: what it is, the ladder or set of runs, the damage order, the test set,
the model, the condition. `\\AurocOiInputEvalBaseClean` is the seed-mean AUROC of
Base on clean Eval images, Open Images ladder, input order. LaTeX allows no digit
in a macro name, so JPEG 50 is `JpegFifty`. `numbers.tex` lists every macro.

    Auroc            seed-mean AUROC                                  ladder
    SizeEffect       clean AUROC minus Base's (input order only)      ladder
    Drop             clean AUROC minus AUROC under the condition      ladder
    DropVsBase       the model's Drop minus Base's                    ladder
    Gain             taught minus control                             runs
    GainOverClean    Gain under the condition minus Gain on clean     runs
    GainAttoOverPico Atto's Gain minus Pico's (no model in the name)  runs
    GapClosed        Gain over the teacher's lead, in percent         runs
    Novelty          AUROC on same-family fakes minus absent fakes    ladder
                     (rule 5; both against every real of the test set)
    NoveltyGenerators, NoveltyGeneratorsAbsent
                     how many generators are same-family and how      ladder
                     many absent (no model or condition: fixed per
                     test set)

    AurocSeed        clean AUROC of one seed; the name ends in Zero,   ladder
                     One or Two and has no order (clean is the same
                     in both)
    AurocSeedSpread  highest seed minus lowest, clean, no order       ladder
    Fpr, Fnr         reals called fake, fakes called real, at the     ladder
                     run's practice threshold, in percent
    OiMinusPlain     AUROC with Open Images minus plain 500K, same    (none)
                     images. FprOiMinusPlain and FnrOiMinusPlain are
                     the same for the two rates, in percentage points
    Architecture     AUROC on one architecture group of Eval's fakes  ladder
                     against every real. Eval only, so the group
                     (Commercial, Gan, LatDiff, PixDiff, Other)
                     stands where the test set does

Counts, all in input order over Eval and OpenFake:

    DropVsBaseBothComparisons, ...LosesMore, ...LosesLess, ...NoDifference, ...Open
                     the damage drops of the smaller models against Base's, by rule 4's
                     outcome. LosesMore and LosesLess are differences. `Oi` or `Plain`
                     in place of `Both` counts one ladder
    OiMinusPlainInputCells, ...Higher, ...Lower, ...NoDifference, ...Open
                     the cells of OiMinusPlain. Higher and Lower are differences.
                     `Platform` in place of `Input` counts platform order
    ArchitectureGenerators<Group>
                     how many generators the group has

Ladders: `Oi` (500K with Open Images), `Plain` (500K). Runs: `Record` (the twelve
distillation runs of record), `Repeat` (the same twelve trained a second time).

Quoted in the text, and held by no macro above (`text_macros`):

    DropVsBaseBoth<Condition>Comparisons, ...Below, ...Above, ...LosesLess, ...LosesMore,
    ...NoDifference, ...Open
                     the damage drops of the smaller models against Base's under one
                     condition, both ladders, input order. Below and Above count by sign
                     alone (Below: the smaller model lost less than Base). LosesLess and
                     LosesMore are the differences among them
    DropVsBasePlatformBoth<Condition>..., ConfirmDrop<Condition>...
                     the same seven counts in platform order, and on the confirmation sample
    DropVsBaseBoth<Condition><TestSet>...
                     the same seven counts on one test set, input order
    DropVsBaseBothJpegFiftyLosesLess<TestSet>, ...Min, ...Max
                     the JPEG 50 differences with the smaller model losing less, on one
                     test set: how many, and the smallest and largest, without a sign
    DropShareVsBaseBothJpegFiftyComparisons, ...Below
                     the JPEG 50 drop as a share of the clean AUROC above 0.5 (seed means):
                     the comparisons, and those where the smaller model's share is the lower
    SocialBelowJpegFiftyCellsOi, SocialBelowJpegFiftyOi
                     model and test-set cells of the Open Images ladder, and those where
                     social leaves a lower seed-mean AUROC than JPEG 50
    PlatformJpegFiftySmallCells, PlatformJpegFiftySmallKept,
    PlatformJpegFiftyBaseCells, PlatformJpegFiftyBaseFell
                     platform order under JPEG 50, both ladders, test sets: the smaller
                     models' cells and those at or above the clean seed-mean AUROC, and
                     Base's cells and those below it
    DamagedComparisons<Ladder>, DamagedBaseAhead<Ladder>
                     a smaller model against Base under a damage condition, input order,
                     and in how many of them Base has the higher seed-mean AUROC
    PracticeAurocMinOi, PracticeAurocMaxOi, PracticeAurocSeedMinOi
                     clean AUROC on the practice split: the lowest and highest seed mean
                     of the four models, and the lowest single run
    FprOverPracticeMinOi, FprOverPracticeMaxOi
                     a model's clean false-positive rate on a test set over its rate on
                     the practice split, lowest and highest of the eight
    NoveltyCellsOiInputEval, NoveltyDifferencesOiInputEval
                     the Novelty cells of Eval and how many are differences
    GainMoveMax      largest change in Gain between the two sets of runs, input order
    GainOverCleanMoveMax<TestSet>
                     largest change in GainOverClean between the two sets of runs on one
                     test set, input order
    GainCells<Student>, GainOutcomeChanges<Student>
                     the Gain cells of a student and how many change their outcome
                     between the two sets of runs
    LrCheck<TestSet>Min, ...Max, ...Base, ...LeadMin
                     the learning-rate check (`docs/results/learning-rate-check`): clean
                     AUROC of Atto, Pico and Nano at 5e-5 on the plain 500K set, lowest
                     and highest, Base's, and Base's lead over the best of the three
    LrCheckJpegFiftyComparisons, LrCheckJpegFiftyBelow
                     at 5e-5 for all four sizes, a smaller model's JPEG 50 drop against
                     Base's, and in how many the smaller model's is the lower one
    RealShareEvalLaion, FpShareEvalLaionMin, FpShareEvalLaionMax
                     LAION's share of Eval's real photos, and of a model's false positives
                     on clean Eval (lowest and highest of the four models), in percent
    FprEvalLaionMin, ...Max, FprEvalImagenetMin, ...Max, FprEvalOtherMax
                     clean false-positive rate on one real source of Eval, lowest and
                     highest of the four models, in percent. Other is the highest over
                     RAISE, COCO and FFHQ. All from `docs/results/errors_by_group_open_images.csv`

    Retrain<Order>Cells, Retrain<Order>Inside, Retrain<Order>MissMax
                     the retrained Atto of task F3 (`docs/results/f3_<order>_order.csv`)
                     against the three seeds it repeats (`docs/results/50k_atto_<order>_order.csv`,
                     the `v2-atto-s*` rows of the release's `cv-proj-results-dec5`): its AUROC
                     cells, how many fall inside the three seeds' range widened by 0.01, and
                     the largest distance outside it

The confirmation sample (task L4) is OpenFake only, so its macros name no test
set. `Confirm` is the confirmation sample and `FirstShared` is the first sample
on the 15 generators the two share: `\\AurocConfirmOiInputBaseClean`,
`\\SizeEffectFirstSharedPlainAtto`. The macros that start with `Confirm` and
name no ladder count how far the two samples agree, over both ladders:

    ConfirmAurocCells, ConfirmAurocOverlap   AUROC cells, and those whose two intervals overlap
    ConfirmAurocGapMin, ConfirmAurocGapMax   smallest and largest gap between the two AUROCs
    ConfirmCleanComparisons                  smaller models against Base on clean, input order
    ConfirmCleanBaseAhead, FirstSharedCleanBaseAhead
                                             those that are a difference with Base ahead
    ConfirmDropComparisons, ConfirmDropSameSign, ConfirmDropSameOutcome
                                             damage drop minus Base's, input order
    ConfirmLimitCells, ConfirmLimitSame      rule 6 verdicts, input order
    ConfirmRedFlagsInput                     damaged conditions above clean, input order
"""

import argparse
from pathlib import Path

import pandas as pd

LADDERS = {"Oi": "open-images-500k", "Plain": "plain-500k"}
LADDER_TITLES = {"Oi": "500K with Open Images", "Plain": "500K"}
RUNS = {"Record": "distillation-record", "Repeat": "distillation"}
RUN_TITLES = {"Record": "record", "Repeat": "repeat"}
ORDERS = {"Input": "input", "Platform": "platform"}
TEST_SETS = {"Eval": "commfor_eval", "OpenFake": "openfake"}
MODELS = {"Atto": "atto", "Pico": "pico", "Nano": "nano", "Base": "base"}
STUDENTS = {"Atto": "atto", "Pico": "pico"}
CONDITIONS = {"Clean": "clean", "JpegFifty": "jpeg50", "Downscale": "downscale", "Social": "social"}
CONDITION_TITLES = {"Clean": "clean", "JpegFifty": "JPEG 50", "Downscale": "downscale", "Social": "social"}
DAMAGED = [c for c in CONDITIONS if c != "Clean"]
MARKS = {"difference": "$^{\\ast}$", "open": "$^{\\circ}$", "no meaningful difference": ""}
VERDICTS = {"inside": "in", "over": "over", "open": "open"}
SEEDS = ["Zero", "One", "Two"]
ARCHITECTURES = {"Commercial": "Commercial", "Gan": "GAN", "LatDiff": "LatDiff", "PixDiff": "PixDiff", "Other": "Other"}
ARCHITECTURE_TITLES = {"Commercial": "commercial", "Gan": "GAN", "LatDiff": "latent diffusion", "PixDiff": "pixel diffusion",
                       "Other": "other"}
OUTCOMES = {"NoDifference": "no meaningful difference", "Open": "open"}
SAMPLES = {"FirstShared": "l4-first-shared", "Confirm": "l4-confirmation"}  # both are OpenFake
NARROW = "\\setlength{\\tabcolsep}{4pt}\n"  # the three tables that fit one column of the report at \\small


def number(value: float, signed: bool = False) -> str:
    """Three decimals. A minus sign is set in math mode, and `signed` adds a plus."""
    text = f"{abs(value):.3f}"
    if round(value, 3) < 0:
        return f"\\ensuremath{{-}}{text}"
    return f"+{text}" if signed and round(value, 3) > 0 else text


def percent(share: float) -> str:
    """A share as a whole number of percent, without the percent sign."""
    text = f"{abs(100 * share):.0f}"
    return f"\\ensuremath{{-}}{text}" if round(100 * share) < 0 else text


def read(statistics: Path, run: str, table: str) -> pd.DataFrame:
    return pd.read_csv(statistics / run / f"{table}.csv")


def one(table: pd.DataFrame, **where) -> pd.Series:
    rows = table
    for column, value in where.items():
        rows = rows[rows[column] == value]
    if len(rows) != 1:
        raise ValueError(f"expected one row for {where}, found {len(rows)}")
    return rows.iloc[0]


def ladder_tables(statistics: Path) -> dict:
    """{(ladder, order): {table name: DataFrame}} for the tables of aigi.stats."""
    names = ["aurocs", "clean_size_effect", "damage_drop", "drop_difference", "how_small", "novelty", "error_rates",
             "by_architecture"]
    out = {(ladder, order): {name: read(statistics, f"{LADDERS[ladder]}-{ORDERS[order]}", name) for name in names}
           for ladder in LADDERS for order in ORDERS}
    for order in ORDERS:  # the Open Images ladder minus the plain one is kept with the Open Images ladder
        out[("Oi", order)]["ladder_difference"] = read(statistics, f"{LADDERS['Oi']}-{ORDERS[order]}", "ladder_difference")
    return out


def run_tables(statistics: Path) -> dict:
    """{(runs, order): {table name: DataFrame}} for the tables of aigi.distill_stats."""
    names = ["gain", "gain_damaged_minus_clean", "gain_atto_minus_pico", "gap_closed"]
    return {(runs, order): {name: read(statistics, f"{RUNS[runs]}-{ORDERS[order]}", name) for name in names}
            for runs in RUNS for order in ORDERS}


def macros(ladders: dict, runs: dict) -> dict:
    """{macro name: text}, in the order they are written."""
    out = {}
    for (ladder, order), t in ladders.items():
        for s, test_set in TEST_SETS.items():
            for m, model in MODELS.items():
                for c, condition in CONDITIONS.items():
                    key = dict(test_set=test_set, model=model, condition=condition)
                    out[f"Auroc{ladder}{order}{s}{m}{c}"] = number(one(t["aurocs"], **key).auroc)
                    novelty = one(t["novelty"], fakes="same_family", minus_fakes="absent", **key)
                    if novelty.outcome != "blank: the test set has no same_family generator":
                        out[f"Novelty{ladder}{order}{s}{m}{c}"] = number(novelty.estimate)
                        out[f"NoveltyGenerators{ladder}{order}{s}"] = str(int(novelty.n_generators))
                        out[f"NoveltyGeneratorsAbsent{ladder}{order}{s}"] = str(int(novelty.n_generators_minus))
                    if c == "Clean":
                        continue
                    out[f"Drop{ladder}{order}{s}{m}{c}"] = number(one(t["damage_drop"], **key).estimate)
                    if m != "Base":
                        row = one(t["drop_difference"], against="base", **key)
                        out[f"DropVsBase{ladder}{order}{s}{m}{c}"] = number(row.estimate)
                if m != "Base" and order == "Input":
                    row = one(t["clean_size_effect"], test_set=test_set, model=model, against="base")
                    out[f"SizeEffect{ladder}{s}{m}"] = number(row.estimate)
    for (name, order), t in runs.items():
        for s, test_set in TEST_SETS.items():
            for c, condition in CONDITIONS.items():
                for m, model in STUDENTS.items():
                    key = dict(test_set=test_set, model=model, condition=condition)
                    out[f"Gain{name}{order}{s}{m}{c}"] = number(one(t["gain"], **key).estimate)
                    if c != "Clean":
                        out[f"GainOverClean{name}{order}{s}{m}{c}"] = number(one(t["gain_damaged_minus_clean"], **key).estimate)
                    closed = one(t["gap_closed"], **key).gap_closed
                    out[f"GapClosed{name}{order}{s}{m}{c}"] = "n/a" if pd.isna(closed) else percent(closed)
                row = one(t["gain_atto_minus_pico"], test_set=test_set, condition=condition)
                out[f"GainAttoOverPico{name}{order}{s}{c}"] = number(row.estimate)
    return out


def outcome_counts(rows: pd.DataFrame, above: str, below: str) -> dict:
    """How many rows have each of rule 4's outcomes, a difference split by its sign."""
    differences = rows[rows["outcome"] == "difference"]
    counts = {"": len(rows), above: int((differences["estimate"] > 0).sum()), below: int((differences["estimate"] < 0).sum())}
    counts.update({name: int((rows["outcome"] == outcome).sum()) for name, outcome in OUTCOMES.items()})
    return {name: str(count) for name, count in counts.items()}


def further_macros(ladders: dict) -> dict:
    """The macros for single seeds, error rates, the two ladders against each other, and architecture groups."""
    out = {}
    for (ladder, order), t in ladders.items():
        for s, test_set in TEST_SETS.items():
            for m, model in MODELS.items():
                if order == "Input":
                    seeds = [float(v) for v in one(t["aurocs"], test_set=test_set, model=model, condition="clean").per_seed.split()]
                    out.update({f"AurocSeed{ladder}{s}{m}{name}": number(v) for name, v in zip(SEEDS, seeds, strict=True)})
                    out[f"AurocSeedSpread{ladder}{s}{m}"] = number(max(seeds) - min(seeds))
                for c, condition in CONDITIONS.items():
                    key = dict(test_set=test_set, model=model, condition=condition)
                    rates = one(t["error_rates"], **key)
                    out[f"Fpr{ladder}{order}{s}{m}{c}"] = percent(rates.fpr)
                    out[f"Fnr{ladder}{order}{s}{m}{c}"] = percent(rates.fnr)
                    if ladder == "Oi":
                        row = one(t["ladder_difference"], **key)
                        out[f"OiMinusPlain{order}{s}{m}{c}"] = number(row.estimate)
                        out[f"FprOiMinusPlain{order}{s}{m}{c}"] = percent(row.fpr_minus)
                        out[f"FnrOiMinusPlain{order}{s}{m}{c}"] = percent(row.fnr_minus)
        for a, architecture in ARCHITECTURES.items():
            for m, model in MODELS.items():
                for c, condition in CONDITIONS.items():
                    row = one(t["by_architecture"], architecture=architecture, model=model, condition=condition)
                    out[f"Architecture{ladder}{order}{a}{m}{c}"] = number(row.auroc)
    drops = {ladder: ladders[(ladder, "Input")]["drop_difference"] for ladder in LADDERS}
    drops = {ladder: rows[(rows["against"] == "base") & rows["test_set"].isin(TEST_SETS.values())] for ladder, rows in drops.items()}
    for name, rows in {"Both": pd.concat(drops.values()), **drops}.items():
        counts = outcome_counts(rows, "LosesMore", "LosesLess")  # the estimate is the smaller model's drop minus Base's
        out.update({f"DropVsBase{name}{count or 'Comparisons'}": text for count, text in counts.items()})
    for order in ORDERS:
        rows = ladders[("Oi", order)]["ladder_difference"]
        counts = outcome_counts(rows[rows["test_set"].isin(TEST_SETS.values())], "Higher", "Lower")
        out.update({f"OiMinusPlain{order}{count or 'Cells'}": text for count, text in counts.items()})
    groups = ladders[("Oi", "Input")]["by_architecture"].drop_duplicates("architecture").set_index("architecture")["n_generators"]
    out.update({f"ArchitectureGenerators{a}": str(int(groups[architecture])) for a, architecture in ARCHITECTURES.items()})
    return out


def sign_counts(rows: pd.DataFrame) -> dict:
    """How many estimates are below zero and how many above, how many of each are rule 4 differences, and the other two outcomes."""
    below, above, difference = rows["estimate"] < 0, rows["estimate"] > 0, rows["outcome"] == "difference"
    counts = {"Comparisons": len(rows), "Below": below.sum(), "Above": above.sum(),
              "LosesLess": (below & difference).sum(), "LosesMore": (above & difference).sum()}
    counts.update({name: (rows["outcome"] == outcome).sum() for name, outcome in OUTCOMES.items()})
    return {name: str(int(count)) for name, count in counts.items()}


def source_macros(errors: pd.DataFrame) -> dict:
    """Where the false positives on clean Eval come from, by real source, Open Images ladder."""
    rows = errors[(errors["test_set"] == TEST_SETS["Eval"]) & (errors["condition"] == "clean") & (errors["kind"] == "real_source")]
    rows = rows.assign(model=rows["run_id"].str.extract(r"-(atto|pico|nano|base)-")[0], called_fake=rows["fpr"] * rows["n"])
    by_model = rows.groupby(["model", "group"])[["fpr", "called_fake"]].mean()  # the mean over a model's seeds
    fpr = by_model["fpr"].unstack("group")
    share = by_model["called_fake"].unstack("group")
    share = share["LAION"] / share.sum(axis=1)
    photos = rows.drop_duplicates("group").set_index("group")["n"]
    out = {"RealShareEvalLaion": percent(photos["LAION"] / photos.sum()),
           "FpShareEvalLaionMin": percent(share.min()), "FpShareEvalLaionMax": percent(share.max()),
           "FprEvalOtherMax": percent(fpr[["RAISE", "coco", "ffhq"]].max().max())}
    for name, source in {"Laion": "LAION", "Imagenet": "imagenet"}.items():
        out[f"FprEval{name}Min"], out[f"FprEval{name}Max"] = percent(fpr[source].min()), percent(fpr[source].max())
    return out


def retrain_macros(results: Path, widen: float = 0.01) -> dict:
    """The retrained Atto (task F3) against the range of the three seeds it repeats, widened by `widen`."""
    out = {}
    for order, name in ORDERS.items():
        run = pd.read_csv(results / f"f3_{name}_order.csv").set_index(["test_set", "condition"])["auroc"]
        seeds = pd.read_csv(results / f"50k_atto_{name}_order.csv").groupby(["test_set", "condition"])["auroc"]
        low, high = seeds.min().loc[run.index] - widen, seeds.max().loc[run.index] + widen
        outside = pd.concat([low - run, run - high], axis=1).max(axis=1).clip(lower=0)
        out[f"Retrain{order}Cells"] = str(len(run))
        out[f"Retrain{order}Inside"] = str(int((outside == 0).sum()))
        out[f"Retrain{order}MissMax"] = f"{outside.max():.4f}"
    return out


def text_macros(ladders: dict, runs: dict, samples: dict, lr_check: pd.DataFrame) -> dict:
    """The counts and single numbers the text quotes that no other macro holds."""
    out = {}
    # the smaller model's damage drop minus Base's, one condition at a time
    drops = pd.concat(ladders[(ladder, "Input")]["drop_difference"] for ladder in LADDERS)
    drops = drops[(drops["against"] == "base") & drops["test_set"].isin(TEST_SETS.values())]
    confirm = pd.concat(samples[("Confirm", ladder, "Input")]["drop_difference"] for ladder in LADDERS)
    confirm = confirm[confirm["against"] == "base"]
    platform = pd.concat(ladders[(ladder, "Platform")]["drop_difference"] for ladder in LADDERS)
    platform = platform[(platform["against"] == "base") & platform["test_set"].isin(TEST_SETS.values())]
    for name, rows in {"DropVsBaseBoth": drops, "DropVsBasePlatformBoth": platform, "ConfirmDrop": confirm}.items():
        for c in DAMAGED:
            counts = sign_counts(rows[rows["condition"] == CONDITIONS[c]])
            out.update({f"{name}{c}{count}": text for count, text in counts.items()})

    # the same counts for one condition on one test set
    for c in DAMAGED:
        for s, test_set in TEST_SETS.items():
            rows = drops[(drops["condition"] == CONDITIONS[c]) & (drops["test_set"] == test_set)]
            out.update({f"DropVsBaseBoth{c}{s}{count}": text for count, text in sign_counts(rows).items()})

    # the JPEG 50 differences with the smaller model losing less: how many on each test set, and how large
    confirmed = drops[(drops["condition"] == "jpeg50") & (drops["outcome"] == "difference") & (drops["estimate"] < 0)]
    for s, test_set in TEST_SETS.items():
        sizes = -confirmed[confirmed["test_set"] == test_set]["estimate"]
        out[f"DropVsBaseBothJpegFiftyLosesLess{s}"] = str(len(sizes))
        out[f"DropVsBaseBothJpegFiftyLosesLess{s}Min"] = number(sizes.min())
        out[f"DropVsBaseBothJpegFiftyLosesLess{s}Max"] = number(sizes.max())

    # under damage, how often Base still has the higher seed-mean AUROC
    small = [model for model in MODELS.values() if model != "base"]
    for ladder in LADDERS:
        aurocs = ladders[(ladder, "Input")]["aurocs"]
        aurocs = aurocs[aurocs["test_set"].isin(TEST_SETS.values()) & (aurocs["condition"] != "clean")]
        wide = aurocs.pivot(index=["test_set", "condition"], columns="model", values="auroc")
        out[f"DamagedComparisons{ladder}"] = str(len(wide) * len(small))
        out[f"DamagedBaseAhead{ladder}"] = str(sum(int((wide["base"] > wide[model]).sum()) for model in small))

    # the JPEG 50 drop as a share of the clean AUROC above 0.5: in how many comparisons the smaller model's share is the lower one
    share_below = 0
    for ladder in LADDERS:
        mean = ladders[(ladder, "Input")]["aurocs"].set_index(["test_set", "model", "condition"])["auroc"]
        for test_set in TEST_SETS.values():
            share = {model: (mean[(test_set, model, "clean")] - mean[(test_set, model, "jpeg50")]) / (mean[(test_set, model, "clean")] - 0.5)
                     for model in MODELS.values()}
            share_below += sum(share[model] < share["base"] for model in small)
    out["DropShareVsBaseBothJpegFiftyComparisons"] = str(len(LADDERS) * len(TEST_SETS) * len(small))
    out["DropShareVsBaseBothJpegFiftyBelow"] = str(share_below)

    # social against JPEG 50 on the Open Images ladder: in how many model and test-set cells social leaves the lower AUROC
    mean = ladders[("Oi", "Input")]["aurocs"].set_index(["test_set", "model", "condition"])["auroc"]
    cells = [(test_set, model) for test_set in TEST_SETS.values() for model in MODELS.values()]
    out["SocialBelowJpegFiftyCellsOi"] = str(len(cells))
    out["SocialBelowJpegFiftyOi"] = str(sum(mean[(*cell, "social")] < mean[(*cell, "jpeg50")] for cell in cells))

    # platform order under JPEG 50, both ladders: in how many cells a size ends at or above its clean seed-mean AUROC
    kept = {"Small": [], "Base": []}
    for ladder in LADDERS:
        mean = ladders[(ladder, "Platform")]["aurocs"].set_index(["test_set", "model", "condition"])["auroc"]
        for test_set in TEST_SETS.values():
            for model in MODELS.values():
                kept["Base" if model == "base" else "Small"].append(mean[(test_set, model, "jpeg50")] >= mean[(test_set, model, "clean")])
    out["PlatformJpegFiftySmallCells"] = str(len(kept["Small"]))
    out["PlatformJpegFiftySmallKept"] = str(sum(kept["Small"]))
    out["PlatformJpegFiftyBaseCells"] = str(len(kept["Base"]))
    out["PlatformJpegFiftyBaseFell"] = str(len(kept["Base"]) - sum(kept["Base"]))

    t = ladders[("Oi", "Input")]
    practice = t["aurocs"][(t["aurocs"]["test_set"] == "practice") & (t["aurocs"]["condition"] == "clean")]
    out["PracticeAurocMinOi"] = number(practice["auroc"].min())
    out["PracticeAurocMaxOi"] = number(practice["auroc"].max())
    out["PracticeAurocSeedMinOi"] = number(min(float(v) for seeds in practice["per_seed"] for v in seeds.split()))

    rates = t["error_rates"][t["error_rates"]["condition"] == "clean"].set_index(["test_set", "model"])["fpr"]
    over_practice = [rates[(test_set, model)] / rates[("practice", model)] for test_set in TEST_SETS.values() for model in MODELS.values()]
    out["FprOverPracticeMinOi"] = f"{min(over_practice):.0f}"
    out["FprOverPracticeMaxOi"] = f"{max(over_practice):.0f}"

    novelty = t["novelty"][(t["novelty"]["fakes"] == "same_family") & (t["novelty"]["test_set"] == TEST_SETS["Eval"])]
    out["NoveltyCellsOiInputEval"] = str(len(novelty))
    out["NoveltyDifferencesOiInputEval"] = str(int((novelty["outcome"] == "difference").sum()))

    # the two sets of distillation runs against each other
    key = ["test_set", "model", "condition"]
    gains = runs[("Record", "Input")]["gain"].merge(runs[("Repeat", "Input")]["gain"], on=key, suffixes=("_record", "_repeat"))
    gains = gains[gains["test_set"].isin(TEST_SETS.values())]
    out["GainMoveMax"] = number((gains["estimate_record"] - gains["estimate_repeat"]).abs().max())
    # the same for the gain under damage minus the clean gain, which is the control's damage drop minus the student's
    over_clean = runs[("Record", "Input")]["gain_damaged_minus_clean"].merge(
        runs[("Repeat", "Input")]["gain_damaged_minus_clean"], on=key, suffixes=("_record", "_repeat"))
    for s, test_set in TEST_SETS.items():
        rows = over_clean[over_clean["test_set"] == test_set]
        out[f"GainOverCleanMoveMax{s}"] = number((rows["estimate_record"] - rows["estimate_repeat"]).abs().max())
    for m, model in STUDENTS.items():
        rows = gains[gains["model"] == model]
        out[f"GainCells{m}"] = str(len(rows))
        out[f"GainOutcomeChanges{m}"] = str(int((rows["outcome_record"] != rows["outcome_repeat"]).sum()))

    # the learning-rate check: every size at 5e-5 on the plain 500K set
    at_low_rate = lr_check[(lr_check["order"] == "input") & lr_check["test_set"].isin(TEST_SETS.values())]
    at_low_rate = at_low_rate.pivot(index=["test_set", "model"], columns="condition", values="auroc_5e5")
    below = 0
    for s, test_set in TEST_SETS.items():
        rows = at_low_rate.loc[test_set]
        out[f"LrCheck{s}Min"] = number(rows.loc[small, "clean"].min())
        out[f"LrCheck{s}Max"] = number(rows.loc[small, "clean"].max())
        out[f"LrCheck{s}Base"] = number(rows.loc["base", "clean"])
        out[f"LrCheck{s}LeadMin"] = number(rows.loc["base", "clean"] - rows.loc[small, "clean"].max())
        jpeg_drop = rows["clean"] - rows["jpeg50"]
        below += int((jpeg_drop[small] < jpeg_drop["base"]).sum())
    out["LrCheckJpegFiftyComparisons"] = str(len(TEST_SETS) * len(small))
    out["LrCheckJpegFiftyBelow"] = str(below)
    return out


def sample_tables(statistics: Path) -> dict:
    """{(sample, ladder, order): {table name: DataFrame}} for the two OpenFake samples of task L4."""
    names = ["aurocs", "clean_size_effect", "damage_drop", "drop_difference", "how_small"]
    return {(sample, ladder, order): {name: read(statistics, f"{SAMPLES[sample]}-{LADDERS[ladder]}-{ORDERS[order]}", name) for name in names}
            for sample in SAMPLES for ladder in LADDERS for order in ORDERS}


def side_by_side(samples: dict, name: str, keys: list[str], orders=tuple(ORDERS)) -> pd.DataFrame:
    """One table of both samples: the first sample's columns end in _first, the confirmation's in _confirm."""
    def stacked(sample):
        return pd.concat(samples[(sample, ladder, order)][name] for ladder in LADDERS for order in orders)
    return stacked("FirstShared").merge(stacked("Confirm"), on=["ladder", "order", "test_set"] + keys, suffixes=("_first", "_confirm"))


def confirmation_macros(samples: dict) -> dict:
    out = {}
    for (sample, ladder, order), t in samples.items():
        for m, model in MODELS.items():
            for c, condition in CONDITIONS.items():
                out[f"Auroc{sample}{ladder}{order}{m}{c}"] = number(one(t["aurocs"], model=model, condition=condition).auroc)
            if m != "Base" and order == "Input":
                out[f"SizeEffect{sample}{ladder}{m}"] = number(one(t["clean_size_effect"], model=model, against="base").estimate)

    aurocs = side_by_side(samples, "aurocs", ["model", "condition"])
    gap = (aurocs["auroc_confirm"] - aurocs["auroc_first"]).abs()
    overlap = (aurocs["low_confirm"] <= aurocs["high_first"]) & (aurocs["low_first"] <= aurocs["high_confirm"])
    out.update({"ConfirmAurocCells": str(len(aurocs)), "ConfirmAurocOverlap": str(int(overlap.sum())),
                "ConfirmAurocGapMin": number(gap.min()), "ConfirmAurocGapMax": number(gap.max())})

    clean = side_by_side(samples, "clean_size_effect", ["model", "against"], orders=["Input"])
    clean = clean[clean["against"] == "base"]
    for sample, suffix in [("Confirm", "confirm"), ("FirstShared", "first")]:
        ahead = (clean[f"outcome_{suffix}"] == "difference") & (clean[f"estimate_{suffix}"] < 0)
        out[f"{sample}CleanBaseAhead"] = str(int(ahead.sum()))
    out["ConfirmCleanComparisons"] = str(len(clean))

    drops = side_by_side(samples, "drop_difference", ["model", "against", "condition"], orders=["Input"])
    drops = drops[drops["against"] == "base"]
    out["ConfirmDropComparisons"] = str(len(drops))
    out["ConfirmDropSameSign"] = str(int(((drops["estimate_first"] > 0) == (drops["estimate_confirm"] > 0)).sum()))
    out["ConfirmDropSameOutcome"] = str(int((drops["outcome_first"] == drops["outcome_confirm"]).sum()))

    limit = side_by_side(samples, "how_small", ["condition"], orders=["Input"])
    same = sum(int((limit[f"{model}_drop_first"] == limit[f"{model}_drop_confirm"]).sum()) for model in MODELS.values())
    out["ConfirmLimitCells"] = str(len(limit) * len(MODELS))
    out["ConfirmLimitSame"] = str(same)
    flags = pd.concat(samples[("Confirm", ladder, "Input")]["damage_drop"] for ladder in LADDERS)
    out["ConfirmRedFlagsInput"] = str(int(flags["red_flag_damage_helps"].sum()))
    return out


def confirmation_tex(samples: dict) -> str:
    header = [" & \\multicolumn{2}{c}{clean AUROC} & \\multicolumn{2}{c}{minus Base's} \\\\",
              "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
              "Model & first & new & first & new \\\\"]
    body = []
    for ladder in LADDERS:
        if body:
            body.append("\\midrule")
        body.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{LADDER_TITLES[ladder]}}}}} \\\\")
        for m, model in MODELS.items():
            cells = []
            for sample in SAMPLES:
                cells.append(number(one(samples[(sample, ladder, "Input")]["aurocs"], model=model, condition="clean").auroc))
            for sample in SAMPLES:
                if m == "Base":
                    cells.append("")
                    continue
                row = one(samples[(sample, ladder, "Input")]["clean_size_effect"], model=model, against="base")
                cells.append(f"{number(row.estimate)}{MARKS[row.outcome]}")
            body.append(f"{m} & " + " & ".join(cells) + " \\\\")
    return NARROW + tabular("@{}lrrrr@{}", header, body)


def numbers_tex(values: dict) -> str:
    lines = ["% Written by scripts/report_numbers.py from docs/results/statistics. Do not edit by hand.",
             "% The script's docstring says how a macro name is built.",
             "\\newcommand{\\pending}{\\textcolor{red}{0.xxx}}"]
    lines += [f"\\newcommand{{\\{name}}}{{{text}}}" for name, text in values.items()]
    return "\n".join(lines) + "\n"


def tabular(columns: str, header: list[str], body: list[str]) -> str:
    return "\n".join([f"\\begin{{tabular}}{{{columns}}}", "\\toprule", *header, "\\midrule", *body, "\\bottomrule", "\\end{tabular}"]) + "\n"


def ladder_aurocs_tex(ladders: dict) -> str:
    n = len(CONDITIONS)
    header = [" & " + " & ".join(f"\\multicolumn{{{n}}}{{c}}{{{s}}}" for s in TEST_SETS) + " \\\\",
              "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
              "Model & " + " & ".join(CONDITION_TITLES[c] for _ in TEST_SETS for c in CONDITIONS) + " \\\\"]
    body = []
    for ladder in LADDERS:
        table = ladders[(ladder, "Input")]["aurocs"]
        if body:
            body.append("\\midrule")
        body.append(f"\\multicolumn{{{1 + 2 * n}}}{{@{{}}l}}{{\\emph{{{LADDER_TITLES[ladder]}}}}} \\\\")
        for m, model in MODELS.items():
            cells = [number(one(table, test_set=test_set, model=model, condition=condition).auroc)
                     for test_set in TEST_SETS.values() for condition in CONDITIONS.values()]
            body.append(f"{m} & " + " & ".join(cells) + " \\\\")
    return tabular("@{}l" + "r" * (2 * n) + "@{}", header, body)


def size_and_damage_tex(ladders: dict) -> str:
    header = [" & clean & \\multicolumn{3}{c}{damage drop} \\\\",
              "\\cmidrule(lr){3-5}",
              "Model & AUROC & " + " & ".join(CONDITION_TITLES[c] for c in DAMAGED) + " \\\\"]
    body = []
    for ladder in LADDERS:
        t = ladders[(ladder, "Input")]
        for s, test_set in TEST_SETS.items():
            if body:
                body.append("\\midrule")
            body.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{LADDER_TITLES[ladder]}, {s}}}}} \\\\")
            for m, model in MODELS.items():
                if m == "Base":
                    continue
                size = one(t["clean_size_effect"], test_set=test_set, model=model, against="base")
                cells = [f"{number(size.estimate)}{MARKS[size.outcome]}"]
                for c in DAMAGED:
                    row = one(t["drop_difference"], test_set=test_set, model=model, against="base", condition=CONDITIONS[c])
                    cells.append(f"{number(row.estimate)}{MARKS[row.outcome]}")
                body.append(f"{m} & " + " & ".join(cells) + " \\\\")
    return NARROW + tabular("@{}lrrrr@{}", header, body)


def how_small_tex(ladders: dict) -> str:
    header = ["Test set & Condition & " + " & ".join(MODELS) + " \\\\"]
    body = []
    for ladder in LADDERS:
        if body:
            body.append("\\midrule")
        body.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{LADDER_TITLES[ladder]}}}}} \\\\")
        for s, test_set in TEST_SETS.items():
            for c in DAMAGED:
                row = one(ladders[(ladder, "Input")]["how_small"], test_set=test_set, condition=CONDITIONS[c])
                cells = [VERDICTS[row[f"{model}_drop"]] for model in MODELS.values()]
                body.append(f"{s} & {CONDITION_TITLES[c]} & " + " & ".join(cells) + " \\\\")
    return NARROW + tabular("@{}ll" + "c" * len(MODELS) + "@{}", header, body)


def distillation_tex(runs: dict) -> str:
    header = ["Student & Runs & " + " & ".join(CONDITION_TITLES[c] for c in CONDITIONS) + " \\\\"]
    body = []
    for s, test_set in TEST_SETS.items():
        if body:
            body.append("\\midrule")
        body.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{s}}}}} \\\\")
        for m, model in STUDENTS.items():
            for name in RUNS:
                gain = runs[(name, "Input")]["gain"]
                cells = []
                for condition in CONDITIONS.values():
                    row = one(gain, test_set=test_set, model=model, condition=condition)
                    cells.append(f"{number(row.estimate)}{MARKS[row.outcome]}")
                body.append(f"{m} & {RUN_TITLES[name]} & " + " & ".join(cells) + " \\\\")
    return NARROW + tabular("@{}ll" + "r" * len(CONDITIONS) + "@{}", header, body)


def ladder_difference_tex(ladders: dict) -> str:
    table = ladders[("Oi", "Input")]["ladder_difference"]
    header = ["Model & " + " & ".join(CONDITION_TITLES[c] for c in CONDITIONS) + " \\\\"]
    body = []
    for s, test_set in TEST_SETS.items():
        if body:
            body.append("\\midrule")
        body.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{s}}}}} \\\\")
        for m, model in MODELS.items():
            rows = [one(table, test_set=test_set, model=model, condition=condition) for condition in CONDITIONS.values()]
            body.append(f"{m} & " + " & ".join(f"{number(row.estimate)}{MARKS[row.outcome]}" for row in rows) + " \\\\")
    return NARROW + tabular("@{}l" + "r" * len(CONDITIONS) + "@{}", header, body)


def by_architecture_tex(ladders: dict) -> str:
    header = ["Group & Gen. & " + " & ".join(MODELS) + " \\\\"]
    body = []
    for ladder in LADDERS:
        table = ladders[(ladder, "Input")]["by_architecture"]
        if body:
            body.append("\\midrule")
        body.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{LADDER_TITLES[ladder]}}}}} \\\\")
        for a, architecture in ARCHITECTURES.items():
            rows = [one(table, architecture=architecture, model=model, condition="clean") for model in MODELS.values()]
            body.append(f"{ARCHITECTURE_TITLES[a]} & {int(rows[0].n_generators)} & " + " & ".join(number(row.auroc) for row in rows) + " \\\\")
    return NARROW + tabular("@{}lr" + "r" * len(MODELS) + "@{}", header, body)


def same_family_tex(ladders: dict) -> str:
    """AUROC on same-family fakes minus AUROC on absent fakes, headline ladder, input order."""
    table = ladders[("Oi", "Input")]["novelty"]
    table = table[table["fakes"] == "same_family"]
    header = ["Model & " + " & ".join(CONDITION_TITLES[c] for c in CONDITIONS) + " \\\\"]
    body = []
    for s, test_set in TEST_SETS.items():
        if body:
            body.append("\\midrule")
        first = one(table, test_set=test_set, model="atto", condition="clean")
        groups = f"{int(first.n_generators)} same-family, {int(first.n_generators_minus)} absent"
        body.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{s}: {groups}}}}} \\\\")
        for m, model in MODELS.items():
            rows = [one(table, test_set=test_set, model=model, condition=condition) for condition in CONDITIONS.values()]
            body.append(f"{m} & " + " & ".join(f"{number(row.estimate)}{MARKS[row.outcome]}" for row in rows) + " \\\\")
    return NARROW + tabular("@{}l" + "r" * len(CONDITIONS) + "@{}", header, body)


def error_rate_change_tex(ladders: dict) -> str:
    """Points of false-positive and false-negative rate on clean images, Open Images ladder minus plain, input order."""
    table = ladders[("Oi", "Input")]["ladder_difference"]
    header = [" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{s}}}" for s in TEST_SETS) + " \\\\",
              "Model & " + " & ".join("FPR & FNR" for _ in TEST_SETS) + " \\\\"]
    body = []
    for m, model in MODELS.items():
        rows = [one(table, test_set=test_set, model=model, condition="clean") for test_set in TEST_SETS.values()]
        body.append(f"{m} & " + " & ".join(f"{percent(row.fpr_minus)} & {percent(row.fnr_minus)}" for row in rows) + " \\\\")
    return NARROW + tabular("@{}l" + "rr" * len(TEST_SETS) + "@{}", header, body)


def files(statistics: Path) -> dict:
    """{path under report/: text} for everything the script writes."""
    ladders, runs, samples = ladder_tables(statistics), run_tables(statistics), sample_tables(statistics)
    lr_check = pd.read_csv(statistics.parent / "learning-rate-check" / "lr_check.csv")
    errors = pd.read_csv(statistics.parent / "errors_by_group_open_images.csv")
    return {
        "numbers.tex": numbers_tex({**macros(ladders, runs), **confirmation_macros(samples), **further_macros(ladders),
                                    **text_macros(ladders, runs, samples, lr_check), **source_macros(errors),
                                    **retrain_macros(statistics.parent)}),
        "tables/ladder_aurocs.tex": ladder_aurocs_tex(ladders),
        "tables/size_and_damage.tex": size_and_damage_tex(ladders),
        "tables/how_small.tex": how_small_tex(ladders),
        "tables/distillation.tex": distillation_tex(runs),
        "tables/confirmation.tex": confirmation_tex(samples),
        "tables/ladder_difference.tex": ladder_difference_tex(ladders),
        "tables/by_architecture.tex": by_architecture_tex(ladders),
        "tables/same_family.tex": same_family_tex(ladders),
        "tables/error_rate_change.tex": error_rate_change_tex(ladders),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--statistics", default="docs/results/statistics")
    p.add_argument("--report", default="report")
    args = p.parse_args(argv)
    for name, text in files(Path(args.statistics)).items():
        path = Path(args.report) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
