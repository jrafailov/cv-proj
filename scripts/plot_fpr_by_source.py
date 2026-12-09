"""Real-source false-positive rate, by model size, as a slide figure.

    uv run python scripts/plot_fpr_by_source.py \
        --scores results/scores.parquet \
        --manifest commfor_eval=data/v2/commfor_eval/manifest_clean.parquet \
        --manifest openfake=data/v2/openfake/manifest_clean.parquet \
        --out outputs/fpr_by_source.png

Reads the real per-image scores and manifests through aigi.errors_by_group (the
same V7 machinery, not a reimplementation), takes the clean-condition
real-source rows, and draws one grouped bar chart: one group per real source,
one bar per model size, labelled with the run ids actually used so the figure
always says which ladder it came from.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aigi.errors_by_group import build_report

# Validated categorical palette, fixed order (dataviz skill, references/palette.md slots 1-4)
COLORS = {"atto": "#2a78d6", "pico": "#eb6834", "nano": "#1baf7a", "base": "#eda100"}
MODEL_ORDER = ["atto", "pico", "nano", "base"]
INK, SECONDARY_INK, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"

MODEL_PATTERN = re.compile(r"(atto|pico|nano|base)", re.IGNORECASE)
TEST_SET_LABELS = {"commfor_eval": "Eval", "openfake": "OpenFake"}


def model_of(run_id: str) -> str:
    match = MODEL_PATTERN.search(run_id)
    if not match:
        raise ValueError(f"can't tell which model size {run_id!r} is")
    return match.group(1).lower()


def fpr_by_source_and_model(report: pd.DataFrame, condition: str = "clean") -> pd.DataFrame:
    """One row per (real source, test set) - a source name like 'imagenet' exists in both Eval
    and OpenFake, and they are different reals, so grouping by source name alone would silently
    average two unrelated numbers together."""
    real = report[(report["kind"] == "real_source") & (report["condition"] == condition)].copy()
    real["model"] = real["run_id"].map(model_of)
    pivot = (
        real.groupby(["test_set", "group", "model"])["fpr"]
        .mean()
        .unstack("model")
        .reindex(columns=MODEL_ORDER)
        .sort_index(level=["test_set", "group"])
    )
    pivot.index = [f"{group}\n({TEST_SET_LABELS.get(test_set, test_set)})" for test_set, group in pivot.index]
    return pivot


def plot(pivot: pd.DataFrame, run_ids: list, title: str) -> plt.Figure:
    plt.rcParams["font.family"] = ["Helvetica", "Arial", "DejaVu Sans"]
    groups = list(pivot.index)
    n_groups, n_models = len(groups), len(MODEL_ORDER)
    bar_w = 0.18
    x = np.arange(n_groups)

    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    for i, model in enumerate(MODEL_ORDER):
        offset = (i - (n_models - 1) / 2) * bar_w
        ax.bar(x + offset, pivot[model], width=bar_w * 0.92, color=COLORS[model], label=model.capitalize(),
               edgecolor="none", zorder=3)

    ax.axhline(0.05, color=MUTED, linestyle=(0, (3, 3)), linewidth=1.2, zorder=2)
    # place the label over whichever group has the shortest bars, so it never sits on top of one
    quietest = int(pivot.max(axis=1).to_numpy().argmin())
    ax.text(quietest, 0.065, "5% target rate", color=MUTED, fontsize=9.5, ha="center")

    ax.set_xticks(x)
    ax.set_xticklabels(groups, color=INK, fontsize=10.5)
    ax.set_ylabel("False-positive rate\n(real photos wrongly called fake)", color=SECONDARY_INK, fontsize=10.5)
    ax.set_ylim(0, max(0.78, float(pivot.max().max()) * 1.15))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1.0, decimals=0))
    ax.tick_params(axis="y", colors=MUTED, labelsize=9.5)
    ax.tick_params(axis="x", length=0)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    ax.set_title(title, color=INK, fontsize=13, fontweight="bold", pad=14, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=n_models, frameon=False,
              fontsize=10.5, labelcolor=INK, handlelength=1.2, handleheight=1.2, columnspacing=1.6)

    fig.text(0.01, 0.01, "Run ids: " + ", ".join(sorted(run_ids)), fontsize=7.5, color=MUTED)
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scores", default="results/scores.parquet")
    p.add_argument("--manifest", action="append", default=[], metavar="TEST_SET=PATH")
    p.add_argument("--condition", default="clean")
    p.add_argument("--title", default="Real-source false-positive rate isn't spread evenly, by model size")
    p.add_argument("--out", default="outputs/fpr_by_source.png")
    args = p.parse_args(argv)

    if not args.manifest:
        p.error("at least one --manifest TEST_SET=PATH is required")

    scores_df = pd.read_parquet(args.scores)
    manifests = {}
    for item in args.manifest:
        test_set, path = item.split("=", 1)
        manifests[test_set] = pd.read_parquet(path)

    report = build_report(scores_df, manifests, target_fpr=0.05)
    pivot = fpr_by_source_and_model(report, args.condition)

    fig = plot(pivot, list(scores_df["run_id"].unique()), args.title)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    print(out)
    print(pivot.round(3).to_string())
    return pivot


if __name__ == "__main__":
    main()
