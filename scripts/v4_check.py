"""V4 check: is the JPEG 50 shift an effect of shrink factor, or of where the image came from?

    uv run python scripts/v4_check.py --platform <dec5>/results/500k --data <dec5>/manifests/data

V4 (docs/v4-jpeg50-anomaly.md, point 4) finds that in platform order the shift of Eval's
reals (JPEG 50 score minus clean score, in logits) shrinks toward zero as the original
was shrunk more, and names the open question: the shrink bins are nearly separate
sources (RAISE dominates the top bin, LAION the bottom one). This splits the reals by
source and by shrink bin at once. If the trend holds inside each source, it is a
shrink-factor effect. If it appears only between sources, it is a source effect.

It also fits shift ~ log(shrink factor) with and without one intercept per source, so
the two readings can be compared in one number: how much of the slope survives once
each source gets its own baseline.

Prints both tables and writes them to --out (default outputs/v4-check/).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jpeg50_shift import CROP, TEST_SETS, shifts, shrink_bins  # noqa: E402

MIN_N = 100  # a source-and-bin cell with fewer images is left out of the table


def slope(df: pd.DataFrame, by_source: bool) -> tuple[float, float]:
    """Least-squares slope of shift on log2(shrink), and its standard error."""
    x = np.log2(df["shrink"].to_numpy())
    cols = [x]
    if by_source:
        cols += [(df["source"] == s).to_numpy(float) for s in sorted(df["source"].unique())]
    else:
        cols.append(np.ones_like(x))
    X = np.column_stack(cols)
    y = df["shift"].to_numpy()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sigma2 = resid @ resid / (len(y) - X.shape[1])
    se = np.sqrt(sigma2 * np.linalg.inv(X.T @ X)[0, 0])
    return float(beta[0]), float(se)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--platform", required=True, help="a results folder in platform order, e.g. <dec5>/results/500k")
    p.add_argument("--data", required=True, help="the manifests' data folder")
    p.add_argument("--out", default="outputs/v4-check")
    args = p.parse_args(argv)

    manifest = pd.read_parquet(Path(args.data) / TEST_SETS["commfor_eval"])
    manifest = manifest.assign(shrink=manifest[["width", "height"]].min(axis=1) / CROP)
    per_image = shifts(args.platform, shrink_bins(args.data))
    reals = per_image[(per_image["test_set"] == "commfor_eval") & (per_image["label"] == 0)]
    # Mean over every run of the ladder: one shift per image, so each image counts once.
    reals = reals.groupby("id", as_index=False)["shift"].mean()
    reals = reals.merge(manifest[["id", "real_source", "shrink"]], on="id", validate="one_to_one")
    reals = reals.rename(columns={"real_source": "source"})
    reals["bin"] = pd.cut(reals["shrink"], [0, 1.5, 2, 3, 6, np.inf], right=False).astype(str)

    table = reals.groupby(["source", "bin"])["shift"].agg(["size", "mean"]).reset_index()
    table = table[table["size"] >= MIN_N]

    # Point 4 is stated from a shrink factor of 1.5 upward, so fit there as well as on every image.
    fits = []
    for lower in (0, 1.5):
        part = reals[reals["shrink"] >= lower]
        for name, df in [("all sources", part)] + [(s, g) for s, g in part.groupby("source")]:
            if df["shrink"].nunique() < 2 or len(df) < MIN_N:
                continue
            b, se = slope(df, by_source=False)
            fits.append({"shrink_from": lower, "fit": name, "n": len(df), "slope_per_doubling": b, "se": se})
        b, se = slope(part, by_source=True)
        fits.append({"shrink_from": lower, "fit": "all sources, one intercept per source", "n": len(part),
                     "slope_per_doubling": b, "se": se})
    fits = pd.DataFrame(fits)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "shift_by_source_and_bin.csv", index=False)
    fits.to_csv(out / "slopes.csv", index=False)
    pd.set_option("display.width", 120)
    print(table.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print()
    print(fits.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
