"""Write the report's numbers and tables from the statistics tables.

    uv run python scripts/report_numbers.py

Reads the CSV files that `aigi.stats` and `aigi.distill_stats` wrote, in
`docs/results/statistics/<run>/`, and writes into `report/`:

    numbers.tex                 one macro per number, for use in the text
    tables/ladder_aurocs.tex    seed-mean AUROC of every model and condition, both ladders
    tables/size_and_damage.tex  hypothesis 1: each smaller model against Base, on clean
                                AUROC and on the damage drop
    tables/how_small.tex        rule 6: each model's damage drop against the 0.10 limit
    tables/distillation.tex     rule 7: the gain from distillation, both sets of runs

A table file holds a `tabular` only. The section that uses it supplies the float,
the caption and the label:

    \\begin{table}[t]\\centering\\small
      \\input{tables/size_and_damage}
      \\caption{...}\\label{tab:size}
    \\end{table}

`ladder_aurocs` spans both columns and goes in a `table*`. The other three fit one
column at \\small.

In `size_and_damage` every number is a smaller model's value minus Base's: its
clean AUROC, then its damage drop under each condition. In `distillation` every
number is taught minus control. Marks: an asterisk is rule 4's "difference", a
small circle is "open", and no mark is "no meaningful difference". In `how_small`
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

Ladders: `Oi` (500K with Open Images), `Plain` (500K). Runs: `Record` (the twelve
distillation runs of record), `Repeat` (the same twelve trained a second time).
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
    names = ["aurocs", "clean_size_effect", "damage_drop", "drop_difference", "how_small"]
    return {(ladder, order): {name: read(statistics, f"{LADDERS[ladder]}-{ORDERS[order]}", name) for name in names}
            for ladder in LADDERS for order in ORDERS}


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


def files(statistics: Path) -> dict:
    """{path under report/: text} for everything the script writes."""
    ladders, runs = ladder_tables(statistics), run_tables(statistics)
    return {
        "numbers.tex": numbers_tex(macros(ladders, runs)),
        "tables/ladder_aurocs.tex": ladder_aurocs_tex(ladders),
        "tables/size_and_damage.tex": size_and_damage_tex(ladders),
        "tables/how_small.tex": how_small_tex(ladders),
        "tables/distillation.tex": distillation_tex(runs),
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
