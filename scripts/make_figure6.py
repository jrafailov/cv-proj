"""Draw Figure 6: AUROC against generator release date on OpenFake (task L5).

    uv run python scripts/make_figure6.py

Reads a per-generator AUROC table (--errors, default results_real/errors_by_group_open_images.csv:
the headline ladder's own errors-by-group output, clean condition, OpenFake, kind "generator")
and docs/generator_dates.csv, and plots each generator's mean AUROC (over every model and seed
in the errors table) against its release date. Confirmed against the final scores: Will
rebuilt the per-generator table from them directly and redrew this figure pixel for pixel
identical, so the Dec 7 table this reads holds the same numbers.

A generator's date_status (docs/generator_dates.csv) decides how it is drawn:

    verified      on the timeline, filled, and the only points a trend line would be fit on
    family_only   on the timeline (it does have a date), but hollow - drawn apart the same
                  way the task asks for "no verified date" to be
    unverified,
    conflict      no usable date at all, so drawn past a break in the timeline instead of at
                  a fabricated x position, hollow, named directly

Drawn at one-column width. No trend line is drawn: fit on the 17 verified dates, the slope is
printed below along with its interval from resampling the generators 2,000 times, and it
includes zero - there is no confirmed trend here for a drawn line to assert. Whoever writes
the caption should use the printed numbers rather than read a slope off the figure.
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


def per_generator_auroc(errors: pd.DataFrame, test_set: str = "openfake", condition: str = "clean") -> pd.Series:
    """Mean AUROC per generator, over every run (model and seed) in the table."""
    rows = errors[(errors["test_set"] == test_set) & (errors["condition"] == condition) & (errors["kind"] == "generator")]
    return rows.groupby("group")["auroc"].mean()


def trend_slope(verified: pd.DataFrame, n_resamples: int = 2000, seed: int = 0):
    """AUROC-per-year slope on the verified dates, and its percentile interval resampling
    generators with replacement. Point estimate (not scipy) since this never claims a fit;
    it only reports whether the figure's missing line would have meant anything."""
    x = mdates.date2num(verified["date"]) / 365.25
    slope = float(np.polyfit(x, verified["auroc"], 1)[0])
    rng = np.random.default_rng(seed)
    n = len(verified)
    slopes = [np.polyfit(x[idx], verified["auroc"].to_numpy()[idx], 1)[0] for idx in
              (rng.integers(0, n, n) for _ in range(n_resamples))]
    low, high = np.percentile(slopes, [2.5, 97.5])
    return slope, float(low), float(high)


def figure_6(auroc: pd.Series, dates: pd.DataFrame, path: Path):
    dates = dates.set_index("generator").loc[auroc.index]
    dated = dates[dates["release_date"].notna()].assign(auroc=lambda d: auroc.loc[d.index])
    dated = dated.assign(date=pd.to_datetime(dated["release_date"]))
    verified = dated[dated["date_status"] == "verified"]
    apart_dated = dated[dated["date_status"] != "verified"]  # has a date, but not verified (e.g. family_only)
    no_date = dates[dates["release_date"].isna()].assign(auroc=lambda d: auroc.loc[d.index])

    fig, ax = plt.subplots(figsize=(3.3, 3.4))
    gap_x = dated["date"].max() + pd.Timedelta(days=45)  # where the "no date" points sit, past a visible break
    step = pd.Timedelta(days=40)

    ax.scatter(verified["date"], verified["auroc"], s=26, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    ax.scatter(apart_dated["date"], apart_dated["auroc"], s=26, facecolor="none", edgecolor=BLUE, linewidth=1.2, zorder=3)
    for i, (name, row) in enumerate(no_date.iterrows()):
        ax.scatter([gap_x + i * step], [row["auroc"]], s=26, facecolor="none", edgecolor=BLUE, linewidth=1.2, zorder=3)
    if "illustrious" in apart_dated.index:
        row = apart_dated.loc["illustrious"]
        ax.annotate("illustrious", (row["date"], row["auroc"]), xytext=(4, 4), textcoords="offset points",
                   fontsize=6.5, color=INK)  # fmt: skip
    ax.axvline(dated["date"].max() + pd.Timedelta(days=20), color=GRID, linewidth=1, linestyle=(0, (2, 2)))

    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    no_date_tick = mdates.date2num(gap_x + (len(no_date) - 1) * step / 2)
    ax.set_xticks(list(ax.get_xticks()) + [no_date_tick])
    labels = [l.get_text() for l in ax.get_xticklabels()[:-1]] + ["no\ndate"]
    ax.set_xticklabels(labels)
    ax.set_ylabel("AUROC", fontsize=8, color=MUTED)
    ax.set_ylim(0.45, 1.0)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=7.5, length=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(GRID)

    fig.suptitle("Generator age vs. AUROC", x=0.02, y=0.98, ha="left", fontsize=10.5, color=INK)
    fig.text(0.02, 0.89, "OpenFake, headline ladder, clean condition.", fontsize=7.5, color=MUTED)
    fig.text(0.02, 0.855, "Hollow: not a verified date.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.savefig(path, dpi=300, facecolor="white")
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

    dated = dates.set_index("generator").loc[auroc.index].assign(auroc=auroc)
    dated = dated[dated["release_date"].notna()].assign(date=lambda d: pd.to_datetime(d["release_date"]))
    verified = dated[dated["date_status"] == "verified"]
    if len(verified) < 2:
        print(f"only {len(verified)} verified date(s) - no trend to fit")
    else:
        slope, low, high = trend_slope(verified)
        print(f"trend on the {len(verified)} verified dates: {slope:+.3f} AUROC/year, 95% interval [{low:+.3f}, {high:+.3f}]"
              f"{' (includes zero - no confirmed trend)' if low < 0 < high else ''}")


if __name__ == "__main__":
    main()
