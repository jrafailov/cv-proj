"""scripts/section6_numbers.py against the tables in the repo."""

from pathlib import Path

import pandas as pd

import make_figure6
import section6_numbers

REPO = Path(__file__).resolve().parents[1]
ERRORS = REPO / "docs" / "results" / "errors_by_group_open_images.csv"
DATES = REPO / "docs" / "generator_dates.csv"


def test_the_files_in_report_are_what_the_script_writes():
    macros, table = section6_numbers.macros_and_table()
    stale = "is stale: run scripts/section6_numbers.py"
    assert (REPO / "report" / "numbers_section6.tex").read_text() == section6_numbers.numbers_tex(macros), f"numbers_section6.tex {stale}"
    assert (REPO / "report" / "tables" / "cost.tex").read_text() == table, f"tables/cost.tex {stale}"


def test_the_resize_check_has_both_preprocessings():
    macros = section6_numbers.reference_macros(pd.read_csv(section6_numbers.ROOT / "docs/results/v2/reference_model.csv"))
    assert float(macros["RefMapNativeCrops"]) < float(macros["RefMapAuthors"]) < float(macros["RefPaperMap"])


def test_signed():
    assert section6_numbers.signed(-0.0304) == "\\ensuremath{-}0.030"
    assert section6_numbers.signed(0.0351) == "+0.035"
    assert section6_numbers.signed(-0.0004) == "+0.000"  # rounds to zero, so no minus sign


def test_trend_macros_are_what_make_figure6_prints(tmp_path, capsys):
    macros = section6_numbers.trend_macros(pd.read_csv(ERRORS), pd.read_csv(DATES))
    make_figure6.main(["--errors", str(ERRORS), "--dates", str(DATES), "--out", str(tmp_path / "figure.png")])
    slope, low, high = (macros[name].replace("\\ensuremath{-}", "-") for name in ["DatesSlope", "DatesSlopeLo", "DatesSlopeHi"])
    assert f"{slope} AUROC/year, 95% interval [{low}, {high}]" in capsys.readouterr().out


def test_base_is_higher_on_every_generator_but_one():
    errors = pd.read_csv(ERRORS)
    rows = errors[(errors.test_set == "openfake") & (errors.condition == "clean") & (errors.kind == "generator")]
    is_base = rows.run_id.str.contains("-base-")
    base, small = rows[is_base].groupby("group").auroc.mean(), rows[~is_base].groupby("group").auroc.mean()
    assert list(base.index[base <= small]) == ["flux.2-klein-9b"]
    macros = section6_numbers.trend_macros(errors, pd.read_csv(DATES))
    assert macros["DatesBaseHigher"] == str(len(base) - 1) == "19"


def test_the_latest_year_is_the_five_generators_of_2026():
    dates = pd.read_csv(DATES)
    macros = section6_numbers.trend_macros(pd.read_csv(ERRORS), dates)
    verified = dates[(dates.dataset == "openfake") & (dates.date_status == "verified")]
    assert macros["DatesLastYear"] == "2026"
    assert int(macros["DatesLastYearGenerators"]) == int(verified.release_date.str.startswith("2026").sum()) == 5
    assert float(macros["DatesLastYearAurocLo"]) < float(macros["DatesLastYearAurocHi"])
