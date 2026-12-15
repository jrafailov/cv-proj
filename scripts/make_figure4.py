"""Draw Figure 4: the distillation gain (taught minus control AUROC), per condition, Atto
and Pico, from aigi.distill_stats's gain.csv.

    uv run python scripts/make_figure4.py

Reads docs/results/statistics/distillation-record-input/gain.csv by default: Johnathan's
twelve distillation runs, the runs of record, input order (the primary measure, D1).
--gain points at a different folder's gain.csv, for example the platform-order table or
Will's repeat of the same twelve runs on his own desktop.

Rule 4 lets a gain be claimed only where the comparison's outcome is "difference"; everywhere
else the report says null. The figure marks that directly: a claimed bar is solid with a
small diamond above it, and an unclaimed one ("no meaningful difference" or "open", the plan's
other two outcomes) is drawn at a third of the opacity with no mark, so a reader cannot read a
gain off the figure that the text would not also claim.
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
CONDITIONS = {  # order and labels match make_figures.py's CONDITIONS, for one house style
    "clean": "clean",
    "downscale": "downscale",
    "social": "JPEG 80",  # the 1080-pixel cap never applies to a 256 crop, in input order
    "jpeg50": "JPEG 50",
}
MODELS = {  # the two students (plan scope: Base teaches Atto and Pico)
    "atto": ("Atto", "#257de0"),
    "pico": ("Pico", "#00b894"),
}
CLAIMED = "difference"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def figure_4(gain: pd.DataFrame, path: Path, order: str):
    table = gain.set_index(["test_set", "condition", "model"])
    fig, axes = plt.subplots(1, len(TEST_SETS), figsize=(13.5, 4.9), sharey=True)
    width = 0.32
    for ax, (test_set, title) in zip(axes, TEST_SETS.items()):
        for i, (model, (label, color)) in enumerate(MODELS.items()):
            positions, heights, lows, highs, claimed = [], [], [], [], []
            for c, condition in enumerate(CONDITIONS):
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
                           elinewidth=1.1, capsize=3, alpha=alpha)  # fmt: skip
                if is_claimed:
                    offset = 10 if h >= 0 else -14
                    ax.annotate("◆", (x, h), xytext=(0, offset), textcoords="offset points",
                                ha="center", fontsize=8, color=INK)  # fmt: skip
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_xticks(range(len(CONDITIONS)), list(CONDITIONS.values()))
        ax.set_title(title, fontsize=12, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=10.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_ylabel("AUROC gain (taught − control)", fontsize=11, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.995, 0.99), ncols=2, frameon=False,
               fontsize=10.5, title="Student", title_fontsize=10.5, alignment="right")  # fmt: skip
    fig.suptitle("Gain from distillation", x=0.012, ha="left", fontsize=15, color=INK)
    fig.text(0.012, 0.895, f"{order.capitalize()} order, Johnathan's twelve runs of record. Bars show the 95% bootstrap interval.",
             fontsize=10.5, color=MUTED)  # fmt: skip
    fig.text(0.012, 0.855, "◆ marks a gain rule 4 calls a difference; faint bars are not claimed as one.",
             fontsize=10.5, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gain", default="docs/results/statistics/distillation-record-input/gain.csv")
    p.add_argument("--order", default="input", help="named in the caption only; read from the table's own column if present")
    p.add_argument("--out", default="report/figures/figure4_distillation.png")
    args = p.parse_args(argv)

    gain = pd.read_csv(args.gain)
    needed = {(test_set, condition, model) for test_set in TEST_SETS for condition in CONDITIONS for model in MODELS}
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
