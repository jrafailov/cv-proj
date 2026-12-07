"""Checks on docs/generator_dates.csv, the D4 date file that Figure 6 draws from.

The rule from the plan: a generator with no verifiable date is marked as such and
never given a guessed date. These tests hold the file to that rule.
"""

import csv
import datetime
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "docs" / "generator_dates.csv"
STATUSES = {"verified", "family_only", "variant_unclear", "conflict", "unverified"}
V8_STATUSES = {"pending", "in_training", "same_family", "absent"}
# Statuses with a date that may go on the Figure 6 trend line.
DATED = {"verified", "variant_unclear"}


@pytest.fixture(scope="module")
def rows():
    with PATH.open(newline="") as f:
        return list(csv.DictReader(f))


def test_one_row_per_generator(rows):
    keys = [(r["dataset"], r["generator"]) for r in rows]
    assert len(keys) == len(set(keys))


def test_openfake_has_twenty_generators(rows):
    assert sum(r["dataset"] == "openfake" for r in rows) == 20


def test_status_vocabulary(rows):
    for r in rows:
        assert r["date_status"] in STATUSES, r["generator"]
        assert r["v8_training_status"] in V8_STATUSES, r["generator"]


def test_dates_parse_and_match_precision(rows):
    for r in rows:
        if not r["release_date"]:
            continue
        fmt = {"day": "%Y-%m-%d", "month": "%Y-%m"}[r["date_precision"]]
        datetime.datetime.strptime(r["release_date"], fmt)


def test_no_date_without_evidence(rows):
    for r in rows:
        if r["date_status"] in {"unverified", "conflict"}:
            assert r["release_date"] == "", f"{r['generator']} has a date but no agreed source"
        else:
            assert r["release_date"], f"{r['generator']} is {r['date_status']} but has no date"
            assert r["source_url"].startswith("https://"), r["generator"]


def test_every_row_has_a_source(rows):
    for r in rows:
        assert r["source_url"].startswith("https://"), r["generator"]


def test_v8_rows_with_a_label_give_a_reason(rows):
    for r in rows:
        if r["v8_training_status"] in {"in_training", "same_family"}:
            assert r["v8_training_model_name"], r["generator"]
        if r["v8_training_status"] != "pending":
            assert r["v8_reason"], r["generator"]


def test_trend_line_set(rows):
    on_line = [r for r in rows if r["date_status"] in DATED]
    assert all(r["release_date"] for r in on_line)
