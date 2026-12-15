"""Draw Figure 4: the distillation gain (taught minus control AUROC), per condition, Atto
and Pico, from aigi.distill_stats's gain.csv.

    uv run python scripts/make_figure4.py

Reads docs/results/statistics/distillation-record-input/gain.csv by default: the twelve
distillation runs of record, input order (the primary measure, D1). --gain points at a
different folder's gain.csv, for example the platform-order table or the repeat of the same
twelve runs on a second machine.

Rule 4 lets a gain be claimed only where the comparison's outcome is "difference"; everywhere
else the report says null. The figure marks that directly: a claimed bar is solid with a
small diamond above it, and an unclaimed one ("no meaningful difference" or "open", the plan's
other two outcomes) is drawn at a third of the opacity with no mark, so a reader cannot read a
gain off the figure that the text would not also claim.

Drawn for a one-column figure (about 3.2in at main.tex's margins), panels stacked rather than
side by side, since that is where 07_distillation.tex places it. A suggested caption, since
the figure itself no longer carries this in text:

    Gain from distillation (taught minus control AUROC), Atto and Pico, <order> order. A
    diamond marks a gain rule 4 calls a difference; a faint bar is not claimed as one. [Add,
    if citing a specific run: which two cells are a difference on the repeat of the same
    twelve runs as well (docs/results/statistics/distillation-<order>/gain.csv) and which are
    not, per Will's review of #49.]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TEST_SETS = {
    "commfor_eval": "CommunityForensics-Eval",
    "openfake": "OpenFake sample",
}
CONDITION_ORDER = ["clean", "downscale", "social", "jpeg50"]  # matches make_figures.py's CONDITIONS


def condition_labels(order: str) -> dict:
    """Condition labels, matching make_figures.py's own order-aware handling: in input order
    the 1080-pixel cap never applies to a 256 crop, so social is JPEG 80 only; in platform
    order it is the full social condition, cap included."""
    labels = {"clean": "clean", "downscale": "downscale", "social": "social", "jpeg50": "JPEG 50"}
    if order == "input":
        labels["social"] = "JPEG 80"
    return labels


MODELS = {  # the two students (plan scope: Base teaches Atto and Pico)
    "atto": ("Atto", "#257de0"),
    "pico": ("Pico", "#00b894"),
}
CLAIMED = "difference"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def figure_4(gain: pd.DataFrame, path: Path, order: str):
    """Drawn at one-column width (about 3.2in in main.tex), panels stacked. No prose is drawn
    into the image beyond the axis labels and the legend; the caption belongs in the report,
    not here, since it differs by which --gain table is used (see the module docstring)."""
    table = gain.set_index(["test_set", "condition", "model"])
    labels = condition_labels(order)
    width = 0.32
    fig, axes = plt.subplots(len(TEST_SETS), 1, figsize=(3.3, 4.6), sharex=True)
    for ax, (test_set, title) in zip(axes, TEST_SETS.items()):
        for i, (model, (label, color)) in enumerate(MODELS.items()):
            positions, heights, lows, highs, claimed = [], [], [], [], []
            for c, condition in enumerate(CONDITION_ORDER):
                row = table.loc[(test_set, condition, model)]
                positions.append(c + (i - (len(MODELS) - 1) / 2) * width)
                heights.append(row["estimate"])
                lows.append(row["estimate"] - row["low"])
                highs.append(row["high"] - row["estimate"])
                claimed.append(row["outcome"] == CLAIMED)
            bars = ax.bar(positions, heights, width=width, color=color, label=label)
            for bar, x, low, high, h, is_claimed in zip(bars, positions, lows, highs, heights, claimed):
                alpha = 1.0 if is_claimed else 0.35
                bar.set_alpha(alpha)
                ax.errorbar([x], [h], yerr=[[low], [high]], fmt="none", ecolor=INK,
                           elinewidth=0.9, capsize=2, alpha=alpha)  # fmt: skip
                if is_claimed:
                    offset = 7 if h >= 0 else -10
                    ax.annotate("◆", (x, h), xytext=(0, offset), textcoords="offset points",
                                ha="center", fontsize=6.5, color=INK)  # fmt: skip
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left", pad=3)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=7.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_ylabel("AUROC gain", fontsize=7.5, color=MUTED)
    axes[-1].set_xticks(range(len(CONDITION_ORDER)), [labels[c] for c in CONDITION_ORDER])
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncols=2, frameon=False, fontsize=7.5,
               columnspacing=1.2, handlelength=1.2)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=1.2)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gain", default="docs/results/statistics/distillation-record-input/gain.csv")
    p.add_argument("--order", default="input",
                   help="picks the social/JPEG 80 tick label; read from the table's own column if present")  # fmt: skip
    p.add_argument("--out", default="report/figures/figure4_distillation.png")
    args = p.parse_args(argv)

    gain = pd.read_csv(args.gain)
    needed = {(test_set, condition, model) for test_set in TEST_SETS for condition in CONDITION_ORDER for model in MODELS}
    have = set(zip(gain["test_set"], gain["condition"], gain["model"]))
    if missing := needed - have:
        raise SystemExit(f"{args.gain} is missing {len(missing)} cells, the first being {sorted(missing)[0]}")
    order = gain["order"].iloc[0] if "order" in gain.columns and gain["order"].notna().any() else args.order

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure_4(gain, out, order)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
