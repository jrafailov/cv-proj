"""scripts/report_numbers.py against the statistics tables in the repo."""

import re
from pathlib import Path

import pandas as pd
import pytest

import report_numbers

REPO = Path(__file__).resolve().parents[1]
STATISTICS = REPO / "docs" / "results" / "statistics"


def test_number_formats():
    assert report_numbers.number(0.80061) == "0.801"
    assert report_numbers.number(-0.0830) == "\\ensuremath{-}0.083"
    assert report_numbers.number(-0.0004) == "0.000"  # rounds to zero, so no minus sign
    assert report_numbers.number(0.0145, signed=True) == "+0.015"
    assert report_numbers.percent(0.1242) == "12" and report_numbers.percent(-0.330) == "\\ensuremath{-}33"


def test_one_needs_exactly_one_row():
    table = pd.DataFrame({"model": ["atto", "atto", "pico"], "value": [1, 2, 3]})
    assert report_numbers.one(table, model="pico").value == 3
    with pytest.raises(ValueError, match="found 2"):
        report_numbers.one(table, model="atto")
    with pytest.raises(ValueError, match="found 0"):
        report_numbers.one(table, model="nano")


def test_the_files_in_report_are_what_the_script_writes():
    for name, text in report_numbers.files(STATISTICS).items():
        assert (REPO / "report" / name).read_text() == text, f"report/{name} is stale: run scripts/report_numbers.py"


def test_macro_names_and_values():
    ladders, runs = report_numbers.ladder_tables(STATISTICS), report_numbers.run_tables(STATISTICS)
    values = report_numbers.macros(ladders, runs)
    assert all(re.fullmatch(r"[A-Za-z]+", name) for name in values)  # LaTeX allows no digit in a macro name
    # AUROC 2 ladders x 2 orders x 2 sets x 4 models x 4 conditions, and so on down the docstring's list
    assert len(values) == 128 + 96 + 72 + 12 + 64 + 48 + 32 + 64

    aurocs = pd.read_csv(STATISTICS / "open-images-500k-input" / "aurocs.csv")
    row = aurocs[(aurocs.test_set == "commfor_eval") & (aurocs.model == "base") & (aurocs.condition == "clean")].iloc[0]
    assert values["AurocOiInputEvalBaseClean"] == f"{row.auroc:.3f}"

    gain = pd.read_csv(STATISTICS / "distillation-record-platform" / "gain.csv")
    row = gain[(gain.test_set == "openfake") & (gain.model == "atto") & (gain.condition == "jpeg50")].iloc[0]
    assert row.estimate < 0 and values["GainRecordPlatformOpenFakeAttoJpegFifty"] == f"\\ensuremath{{-}}{-row.estimate:.3f}"

    gap = pd.read_csv(STATISTICS / "distillation-record-input" / "gap_closed.csv")
    blank = gap[(gap.test_set == "openfake") & (gap.model == "pico") & (gap.condition == "downscale")].iloc[0]
    assert pd.isna(blank.gap_closed) and values["GapClosedRecordInputOpenFakePicoDownscale"] == "n/a"


def test_tables_mark_the_outcomes():
    ladders = report_numbers.ladder_tables(STATISTICS)
    text = report_numbers.size_and_damage_tex(ladders)
    effect = ladders[("Oi", "Input")]["clean_size_effect"]
    row = report_numbers.one(effect, test_set="commfor_eval", model="atto", against="base")
    assert row.outcome == "difference"
    assert f"Atto & {report_numbers.number(row.estimate)}$^{{\\ast}}$" in text
    assert text.count("\\\\") == 2 + 4 * (1 + 3)  # two header rows, then four blocks of a title and three models
