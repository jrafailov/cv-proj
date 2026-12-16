"""Draw Figure 6: AUROC against generator release date on OpenFake (task L5).

    uv run python scripts/make_figure6.py

Reads a per-generator AUROC table (--errors, default results_real/errors_by_group_open_images.csv:
the headline ladder's own errors-by-group output, clean condition, OpenFake, kind "generator")
and docs/generator_dates.csv, and plots each generator's mean AUROC (over every model and seed
in the errors table) against its release date.

A generator's date_status (docs/generator_dates.csv) decides how it is drawn:

    verified      on the timeline, filled, and the only points the trend line is fit on
    family_only   on the timeline (it does have a date), but hollow - drawn apart from the
                  trend line the same way the task asks for "no verified date" to be
    unverified,
    conflict      no usable date at all, so drawn in a separate strip to the right of the
                  timeline instead of at a fabricated x position, hollow, labelled plainly

Caveat, stated here since it belongs wherever this is cited: the errors-by-group table this
reads is the one V7 produced against the Dec 7 Drive drop, which docs/v7_findings.md already
discloses as preliminary (point-estimate means, not run through L3's paired bootstrap). This
script does not fix that; the headline ladder's final scores are not on this machine. The
figure itself is a point-estimate plot like figure1/figure2/figure5, not a statistical claim.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE = "#257de0"
NO_DATE_STATUSES = {"unverified", "conflict"}


def per_generator_auroc(errors: pd.DataFrame, test_set: str = "openfake", condition: str = "clean") -> pd.Series:
    """Mean AUROC per generator, over every run (model and seed) in the table."""
    rows = errors[(errors["test_set"] == test_set) & (errors["condition"] == condition) & (errors["kind"] == "generator")]
    return rows.groupby("group")["auroc"].mean()


def figure_6(auroc: pd.Series, dates: pd.DataFrame, path: Path):
    dates = dates.set_index("generator").loc[auroc.index]
    dated = dates[dates["release_date"].notna()].assign(auroc=lambda d: auroc.loc[d.index])
    dated = dated.assign(date=pd.to_datetime(dated["release_date"]))
    verified = dated[dated["date_status"] == "verified"]
    apart_dated = dated[dated["date_status"] != "verified"]  # has a date, but not verified (e.g. family_only)
    no_date = dates[dates["release_date"].isna()].assign(auroc=lambda d: auroc.loc[d.index])

    fig, (ax, side) = plt.subplots(1, 2, figsize=(13.5, 4.9), width_ratios=[5, 1], sharey=True)
    ax.scatter(verified["date"], verified["auroc"], s=46, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
    ax.scatter(apart_dated["date"], apart_dated["auroc"], s=46, facecolor="none", edgecolor=BLUE, linewidth=1.5, zorder=3)
    if len(verified) >= 2:
        x = mdates.date2num(verified["date"])
        slope, intercept = np.polyfit(x, verified["auroc"], 1)
        line_x = np.array([x.min(), x.max()])
        ax.plot(mdates.num2date(line_x), slope * line_x + intercept, color=MUTED, linewidth=1.5, zorder=2,
               label="trend, verified dates only")  # fmt: skip
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("AUROC (mean over models and seeds)", fontsize=11, color=MUTED)
    ax.set_title("By release date", fontsize=12, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=10, loc="lower left")

    side.scatter(np.zeros(len(no_date)), no_date["auroc"], s=46, facecolor="none", edgecolor=BLUE, linewidth=1.5, zorder=3)
    for y, name in zip(no_date["auroc"], no_date.index):
        side.annotate(name, (0, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    side.set_xlim(-0.5, 2.2)
    side.set_xticks([0], ["no verified\ndate"])
    side.set_title("Apart", fontsize=12, color=INK, loc="left")

    for a in (ax, side):
        a.set_ylim(0.45, 1.0)
        a.grid(axis="y", color=GRID, linewidth=1)
        a.set_axisbelow(True)
        a.tick_params(colors=MUTED, labelsize=10.5, length=0)
        for side_spine in ("top", "right", "left"):
            a.spines[side_spine].set_visible(False)
        a.spines["bottom"].set_color(GRID)
    side.tick_params(labelleft=False)

    fig.suptitle("Generator age against detection difficulty, OpenFake", x=0.012, y=0.98, ha="left", fontsize=15, color=INK)
    fig.text(0.012, 0.9, "Headline ladder, clean condition, mean over every model and seed.",
             fontsize=10.5, color=MUTED)  # fmt: skip
    fig.text(0.012, 0.865, "Hollow markers are not verified dates: family-only on the timeline, no date at all in "
             "the side strip - both drawn apart from the trend line.", fontsize=10.5, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--errors", default="results_real/errors_by_group_open_images.csv")
    p.add_argument("--dates", default="docs/generator_dates.csv")
    p.add_argument("--out", default="report/figures/figure6_release_date.png")
    args = p.parse_args(argv)

    errors = pd.read_csv(args.errors)
    auroc = per_generator_auroc(errors)
    dates = pd.read_csv(args.dates)
    dates = dates[dates["dataset"] == "openfake"]
    missing = set(auroc.index) - set(dates["generator"])
    if missing:
        raise SystemExit(f"{args.dates} has no row for {len(missing)} generators scored, the first being {sorted(missing)[0]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure_6(auroc, dates, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
