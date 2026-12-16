"""Draw Figures 1, 2 and 5 as PNG files: AUROC against model size, the full grid, error rates.

    uv run python scripts/make_figures.py                 # the first version of the data
    uv run python scripts/make_figures.py --rebuilt       # the rebuilt data (results_v2/)

Any other ladder is drawn by naming its runs with --prefix. The 500K ladder with
Base at learning rate 5e-5, whose runs sit in two results tables:

    uv run python scripts/make_figures.py --rebuilt --out outputs/figures_500k \
        --results results/500k/results.parquet results/base_lr5e5/results.parquet \
        --prefix big500k-atto- big500k-pico- big500k-nano- fix-big500k-base-

The report's Figures 1, 2 and 5 are the headline ladder in input order, from the
table kept in the repo:

    uv run python scripts/make_figures.py --rebuilt --out report/figures \
        --results docs/results/ladders/open_images_500k_input.csv \
        --prefix big500koi-atto- big500koi-pico- big500koi-nano- big500koi-base-

All three read `results.parquet` and show the untaught ladder. Each value is the
mean over the seeds of that model. In Figure 1 the bars run from the lowest seed
to the highest. Model size is GMACs at 224x224, counted by `aigi.cost`. Figure 5
needs the `fpr` and `fnr` columns, which scripts/fill_thresholds.py fills.

Figure 1 has one panel per test set, not one average over the test sets as the
roadmap describes, because the test sets disagree and an average would hide it.

With --rebuilt and no --prefix it also draws `versions_clean.png`: clean-image
AUROC of the first version beside the rebuilt one, per test set.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from aigi.cost import gmacs
from aigi.models import LADDER, create_model

MODELS = list(LADDER)  # smallest to largest
TEST_SETS = {
    "practice": "Practice split\n(held out from training data)",
    "commfor_eval": "CommunityForensics-Eval\n(21 generators)",
    "openfake": "OpenFake sample\n(20 generators)",
}
# Condition: label, color, marker. Four colors that stay apart under color blindness,
# and a marker shape each so that color is never the only cue.
CONDITIONS = {
    "clean": ("clean", "#257de0", "o"),
    "downscale": ("downscale", "#00b894", "s"),
    # On 256-pixel crops the social condition's 1080-pixel cap never applies, so it is JPEG 80 only.
    "social": ("JPEG 80", "#f2a600", "D"),
    "jpeg50": ("JPEG 50", "#ec4647", "^"),
}
FAILURE_DROP = 0.10  # the roadmap's failure rule: this far below the model's own clean AUROC
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#519ced", "#0e3d7e"])


def ladder_means(results, column="auroc", prefix="ladder-"):
    """One row per (test set, condition, model): mean, lowest and highest over the seeds.

    `prefix` is one run-id prefix or several. Only untaught runs are kept.
    """
    prefixes = (prefix,) if isinstance(prefix, str) else tuple(prefix)
    ladder = results[results["run_id"].str.startswith(prefixes) & ~results["taught"].astype(bool)]
    grouped = ladder.groupby(["test_set", "condition", "model"])[column]
    return grouped.agg(["mean", "min", "max", "count"])


def read_results(paths):
    """The rows of one or several results tables, each a `results.parquet` or the same table
    saved as CSV (docs/results/ladders/). A run scored in two of them is a mistake."""
    tables = [pd.read_csv(path) if str(path).endswith(".csv") else pd.read_parquet(path) for path in paths]
    results = pd.concat(tables, ignore_index=True)
    repeated = results[results.duplicated(["run_id", "test_set", "condition"])]["run_id"].unique()
    if len(repeated):
        raise ValueError(f"these runs are in more than one results table: {sorted(repeated)}")
    return results


def missing_cells(means):
    """The (test set, condition, model) cells the figures need and `means` does not have."""
    wanted = [(test_set, condition, model) for test_set in TEST_SETS for condition in CONDITIONS for model in MODELS]
    return [cell for cell in wanted if cell not in means.index]


def seeds_text(means):
    """'3 seeds', or '1 to 3 seeds' while some models have fewer runs than others."""
    low, high = int(means["count"].min()), int(means["count"].max())
    return f"{high} seeds" if low == high else f"{low} to {high} seeds"


def spread_labels(values, gap, top):
    """Label heights for these line ends: no two closer than `gap`, none above `top`, same order."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = list(values)
    for below, above in zip(order, order[1:]):
        placed[above] = max(placed[above], placed[below] + gap)
    # Spreading only moves labels up. Shift them back so they stay centered on their lines.
    shift = sum(values) / len(values) - sum(placed) / len(placed)
    shift = min(shift, top - max(placed))
    return [height + shift for height in placed]


def figure_1(means, sizes, path):
    fig, axes = plt.subplots(1, len(TEST_SETS), figsize=(13.5, 4.9), sharey=True)
    x = [sizes[model] for model in MODELS]
    for ax, (test_set, title) in zip(axes, TEST_SETS.items()):
        ends = []
        for condition, (label, color, marker) in CONDITIONS.items():
            rows = means.loc[test_set, condition].loc[MODELS]
            ax.errorbar(
                x, rows["mean"], yerr=[rows["mean"] - rows["min"], rows["max"] - rows["mean"]],
                color=color, marker=marker, markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                linewidth=2, capsize=3, elinewidth=1.2, label=label,
            )  # fmt: skip
            ends.append(rows["mean"].iloc[-1])
        # Name each line at its right end, but only in a panel where the ends are far enough
        # apart for the names to sit beside their own lines. The legend covers the others.
        heights = spread_labels(ends, gap=0.03, top=0.995)
        if max(abs(height - end) for height, end in zip(heights, ends)) < 0.01:
            for (label, _, _), height in zip(CONDITIONS.values(), heights):
                ax.annotate(label, (x[-1], height), xytext=(11, 0), textcoords="offset points",
                            va="center", fontsize=10.5, color=INK, annotation_clip=False)  # fmt: skip
        ax.axhline(0.5, color=MUTED, linewidth=1)
        ax.set_xscale("log")
        ax.set_xlim(x[0] / 1.35, x[-1] * 3.6)  # room on the right for the line labels
        ax.set_xticks(x, [f"{model.capitalize()}\n{sizes[model]:.2g}" for model in MODELS])
        ax.minorticks_off()
        ax.set_ylim(0.48, 1.005)
        ax.set_title(title, fontsize=12, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=10.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_ylabel("AUROC", fontsize=11, color=MUTED)
    axes[0].annotate("chance", (x[0], 0.5), xytext=(0, 4), textcoords="offset points",
                     fontsize=9.5, color=MUTED)  # fmt: skip
    axes[1].set_xlabel("Model size in GMACs, log scale", fontsize=11, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=4, frameon=False, fontsize=10.5,
               title="Damage applied at test time", title_fontsize=10.5, alignment="right")  # fmt: skip
    fig.suptitle("Detector accuracy against model size", x=0.012, ha="left", fontsize=15, color=INK)
    fig.text(0.012, 0.895, f"Mean of {seeds_text(means)}. Bars run from the lowest seed to the highest.",
             fontsize=10.5, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def figure_2(means, path):
    columns = [(test_set, condition) for test_set in TEST_SETS for condition in CONDITIONS]
    grid = pd.DataFrame(
        [[means.loc[(test_set, condition, model), "mean"] for test_set, condition in columns] for model in MODELS],
        index=MODELS,
    )
    fig, ax = plt.subplots(figsize=(13.5, 3.9))
    ax.imshow(grid.to_numpy(), cmap=BLUES, vmin=0.5, vmax=1.0, aspect="auto")
    for row, model in enumerate(MODELS):
        for col, (test_set, _) in enumerate(columns):
            value = grid.iat[row, col]
            failed = means.loc[(test_set, "clean", model), "mean"] - value > FAILURE_DROP
            ax.text(col, row, f"{value:.3f}" + (" ▼" if failed else ""), ha="center", va="center",
                    fontsize=11.5, color="white" if value > 0.8 else INK)  # fmt: skip
    # White lines between cells, wider between test sets.
    for col in range(1, len(columns)):
        ax.axvline(col - 0.5, color="white", linewidth=10 if col % len(CONDITIONS) == 0 else 2)
    for row in range(1, len(MODELS)):
        ax.axhline(row - 0.5, color="white", linewidth=2)
    ax.set_xticks(range(len(columns)), [CONDITIONS[condition][0] for _, condition in columns])
    ax.set_yticks(range(len(MODELS)), [model.capitalize() for model in MODELS])
    ax.tick_params(length=0, labelsize=11, colors=INK)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, title in enumerate(TEST_SETS.values()):
        center = (i * len(CONDITIONS) + (len(CONDITIONS) - 1) / 2 + 0.5) / len(columns)
        ax.text(center, 1.16, title.replace("\n", " "), transform=ax.transAxes,
                ha="center", fontsize=11.5, color=INK)  # fmt: skip
    fig.suptitle("AUROC of every model on every test set and condition", x=0.012, ha="left",
                 fontsize=15, color=INK)  # fmt: skip
    fig.text(0.012, 0.03, f"Mean of {seeds_text(means)}. Darker is higher; the scale runs from 0.5 (chance) to 1.0. "
             f"▼ marks a score more than {FAILURE_DROP:.2f} below the same model's clean score on that test set.",
             fontsize=10.5, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def figure_5(results, path, prefix="ladder-"):
    rates = {
        "fpr": "Real images called fake",
        "fnr": "Fake images called real",
    }
    fig, axes = plt.subplots(len(rates), len(TEST_SETS), figsize=(13.5, 6.4), sharex=True, sharey=True)
    width = 0.19
    for row, (rate, rate_title) in enumerate(rates.items()):
        means = ladder_means(results, rate, prefix)
        for ax, (test_set, title) in zip(axes[row], TEST_SETS.items()):
            for i, (condition, (label, color, _)) in enumerate(CONDITIONS.items()):
                heights = means.loc[test_set, condition].loc[MODELS, "mean"]
                positions = [m + (i - (len(CONDITIONS) - 1) / 2) * width for m in range(len(MODELS))]
                # The white edge is the gap between neighboring bars.
                ax.bar(positions, heights, width=width, color=color, edgecolor="white", linewidth=1.5,
                       label=label)  # fmt: skip
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
            ax.set_xticks(range(len(MODELS)), [model.capitalize() for model in MODELS])
            ax.grid(axis="y", color=GRID, linewidth=1)
            ax.set_axisbelow(True)
            ax.tick_params(colors=MUTED, labelsize=10.5, length=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(MUTED)
            if row == 0:
                ax.set_title(title, fontsize=12, color=INK, loc="left")
        axes[row][0].set_ylabel(rate_title, fontsize=11, color=INK)
    axes[0][0].axhline(0.05, color=INK, linewidth=1)
    axes[0][0].annotate("5%: where the threshold was set", (len(MODELS) - 1.5, 0.05),
                        xytext=(len(MODELS) - 0.55, 0.24), ha="right", fontsize=9.5, color=INK,
                        arrowprops={"arrowstyle": "-", "color": INK, "linewidth": 0.8})  # fmt: skip
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=4, frameon=False, fontsize=10.5,
               title="Damage applied at test time", title_fontsize=10.5, alignment="right")  # fmt: skip
    fig.suptitle("Error rates at one fixed threshold per model", x=0.012, ha="left", fontsize=15, color=INK)
    fig.text(0.012, 0.915, "Each model's threshold calls 5% of the practice split's undamaged real images fake. "
             "Mean of the seeds.", fontsize=10.5, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def figure_versions(first, rebuilt, sizes, path):
    """Clean-image AUROC of the two versions of the data, one panel per test set."""
    versions = {  # label, means, color, marker: the rebuilt version is the subject, the first is context
        "first version": (first, "#8a8a8a", "s"),
        "rebuilt": (rebuilt, "#257de0", "o"),
    }
    fig, axes = plt.subplots(1, len(TEST_SETS), figsize=(13.5, 4.9), sharey=True)
    x = [sizes[model] for model in MODELS]
    for ax, (test_set, title) in zip(axes, TEST_SETS.items()):
        clean = {label: means.loc[test_set, "clean"].loc[MODELS] for label, (means, _, _) in versions.items()}
        for label, (_, color, marker) in versions.items():
            rows = clean[label]
            other = clean["rebuilt" if label == "first version" else "first version"]
            ax.errorbar(
                x, rows["mean"], yerr=[rows["mean"] - rows["min"], rows["max"] - rows["mean"]],
                color=color, marker=marker, markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                linewidth=2, capsize=3, elinewidth=1.2, label=label,
            )  # fmt: skip
            # Each value sits on the side away from the other version's point, so the two never collide.
            for size, value, other_value in zip(x, rows["mean"], other["mean"]):
                offset = 10 if value >= other_value else -17
                ax.annotate(f"{value:.2f}", (size, value), xytext=(0, offset), textcoords="offset points",
                            ha="center", fontsize=9.5, color=INK if label == "rebuilt" else MUTED)  # fmt: skip
        ax.axhline(0.5, color=MUTED, linewidth=1)
        ax.set_xscale("log")
        ax.set_xlim(x[0] / 1.4, x[-1] * 1.4)
        ax.set_xticks(x, [f"{model.capitalize()}\n{sizes[model]:.2g}" for model in MODELS])
        ax.minorticks_off()
        ax.set_ylim(0.48, 1.03)
        ax.set_title(title, fontsize=12, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=10.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_ylabel("AUROC, clean images", fontsize=11, color=MUTED)
    axes[1].set_xlabel("Model size in GMACs, log scale", fontsize=11, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=2, frameon=False, fontsize=10.5)
    fig.suptitle("The same images, preprocessed two ways", x=0.012, ha="left", fontsize=15, color=INK)
    fig.text(0.012, 0.895, "First version: crops at native resolution, mixed compression history. "
             "Rebuilt: one compression history, resize before crop. Mean of the seeds.",
             fontsize=10.5, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--rebuilt", action="store_true", help="draw from the rebuilt data's results")
    p.add_argument("--results", nargs="+",
                   help="one or several results tables. Default: results/results.parquet, or results_v2/ with --rebuilt")  # fmt: skip
    p.add_argument("--out", help="default: outputs/figures, or outputs/figures_v2 with --rebuilt")
    p.add_argument("--prefix", nargs="+",
                   help="draw the runs whose id starts with one of these. Default: ladder-, or v2- with --rebuilt")  # fmt: skip
    p.add_argument("--first-results", default="results/results.parquet", help="for the versions figure")
    args = p.parse_args(argv)

    prefix = tuple(args.prefix) if args.prefix else ("v2-" if args.rebuilt else "ladder-",)
    if args.rebuilt:
        # In the rebuilt data the social condition is applied to the full-size image, cap included.
        CONDITIONS["social"] = ("social", *CONDITIONS["social"][1:])
    out = Path(args.out or ("outputs/figures_v2" if args.rebuilt else "outputs/figures"))
    out.mkdir(parents=True, exist_ok=True)
    results = read_results(args.results or ["results_v2/results.parquet" if args.rebuilt else "results/results.parquet"])
    means = ladder_means(results, prefix=prefix)
    if missing := missing_cells(means):
        raise SystemExit(
            f"no untaught run with prefix {' or '.join(prefix)} for {len(missing)} of the figures' cells, "
            f"the first being {missing[0]}"
        )
    sizes = {model: gmacs(create_model(model, pretrained=False)) for model in MODELS}
    figure_1(means, sizes, out / "figure1_accuracy_per_cost.png")
    figure_2(means, out / "figure2_full_grid.png")
    if results["fpr"].notna().any():
        figure_5(results, out / "figure5_error_rates.png", prefix)
    if args.rebuilt and not args.prefix:  # the comparison is of the 50K ladder's two versions
        first = ladder_means(pd.read_parquet(args.first_results))
        figure_versions(first, means, sizes, out / "versions_clean.png")
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
