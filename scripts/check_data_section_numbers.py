"""Recompute every number in the report section "Data, the shortcut and the rebuild".

    uv run python scripts/check_data_section_numbers.py            (from the folder that holds data/)
    uv run python scripts/check_data_section_numbers.py --quick    (skip the reruns)

Each line prints the value the section uses beside the value recomputed here, and OK or DIFFERS.
A line marked "[behind the text]" is a number the section does not print but one of its statements
rests on. Then every \\newcommand in report/numbers_data.tex is compared with the number recomputed
here under the same name. A macro with no check, or a check with no macro, counts as a failure.
The last line counts them, and the exit status is 1 if any differs.

Four of the checks rerun tracked scripts as they are in this checkout's commit, from a temporary
export of it: scripts/metadata_classifier.py (twice, about a minute each),
scripts/shrink_factor_check.py, scripts/overlap_check.py and scripts/jpeg50_shift.py. Everything else
is read from the manifests and the saved results. Nothing is written outside a temporary folder.

It needs the data, so it runs only where the data is. The default paths are the ones on the desktop
that built the datasets and trained the runs: `data/`, `results/`, `experiment_results/` and the
three Drive folders, all under the folder it is run from.
"""
import argparse
import io
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parents[1]   # the checkout this script is in: its commit is the one rerun
REPO = Path.cwd()                            # the folder that holds data/, results/ and experiment_results/
DRIVE5 = REPO / "outputs/cv-proj-results-dec5"            # a download of the Drive folder cv-proj-results-dec5
DRIVE7 = REPO / "data/team_share/cv-proj-results-dec7"    # the folder that was uploaded as cv-proj-results-dec7
DRIVE8 = REPO / "data/team_share/cv-proj-results-dec8"    # the folder that was uploaded as cv-proj-results-dec8
ROWS = []
MACROS = {}   # macro name in report/numbers_data.tex -> the number recomputed here, as the report prints it


def check(what, used, got, places=None, macro=None):
    """Record one number: `used` is what the section says, `got` is what was just computed."""
    same = (round(float(got), places) == round(float(used), places)) if places is not None else (got == used)
    shown = f"{got:.{places}f}" if places is not None else f"{got}"
    ROWS.append(same)
    if macro:
        assert macro not in MACROS, macro
        MACROS[macro] = shown
    print(f"{'OK     ' if same else 'DIFFERS'}  {what}: section {used}, recomputed {shown}")


def compare_macros(path, quick):
    """Every macro in the report's number file against the number recomputed under the same name."""
    print(f"\n-- macros in {path}")
    in_file = dict(re.findall(r"^\\newcommand\{\\(\w+)\}\{([^}]*)\}", Path(path).read_text(), re.M))
    for name, value in in_file.items():
        if name not in MACROS:
            print(f"{'skipped' if quick else 'NO CHECK'}  \\{name} = {value}" + (" (rerun without --quick)" if quick else ""))
            if not quick:
                ROWS.append(False)
            continue
        same = value.replace(",", "") == MACROS[name]
        ROWS.append(same)
        print(f"{'OK     ' if same else 'DIFFERS'}  \\{name}: file {value}, recomputed {MACROS[name]}")
    for name in sorted(set(MACROS) - set(in_file)):
        ROWS.append(False)
        print(f"NO MACRO  a check is named {name} and the file has no such macro")


def run(tmp, script, *args):
    env = {"PYTHONPATH": f"{tmp}/src:{tmp}/scripts", "PATH": "/usr/bin:/bin", "MPLBACKEND": "Agg"}
    out = subprocess.run([sys.executable, f"{tmp}/scripts/{script}", *map(str, args)], cwd=REPO, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout


def git_show(path):
    return subprocess.run(["git", "show", f"HEAD:{path}"], cwd=CODE, capture_output=True, text=True, check=True).stdout


def training_data():
    print("\n-- training data")
    index = pd.read_parquet(REPO / "data/commfor_small/index.parquet")
    check("[behind the text] images in CommunityForensics-Small", 556541, len(index))
    check("  real", 278096, int((index.label == 0).sum()), macro="CfsReal")
    check("  fake", 278445, int((index.label == 1).sum()), macro="CfsFake")
    check("  generators", 4782, index[index.label == 1].model_name.nunique(), macro="CfsGenerators")
    check("  real sources", ["COCO", "FFHQ", "LandscapesHQ", "VISION"], sorted(index[index.label == 0].group.unique()))
    check("  architecture groups of the fakes", 4, index[index.label == 1].group.nunique())
    m50 = pd.read_parquet(REPO / "data/v2/commfor_small/manifest_clean.parquet")
    check("50K set: images", 50000, len(m50))
    check("  real", 25000, int((m50.label == 0).sum()), macro="SmallReal")
    check("  fake", 25000, int((m50.label == 1).sum()), macro="SmallFake")
    check("  [behind the text] train", 47498, int((m50.split == "train").sum()))
    check("  [behind the text] practice", 2502, int((m50.split == "practice").sum()))
    check("  generators", 4674, m50[m50.label == 1].generator.nunique(), macro="SmallGenerators")
    check("  real sources", ["COCO", "FFHQ", "LandscapesHQ", "VISION"], sorted(m50[m50.label == 0].generator.unique()))
    m500 = pd.read_parquet(REPO / "data/v2_500k/manifest_clean.parquet")
    check("500K set: train", 475000, int((m500.split == "train").sum()), macro="BigTrainImages")
    check("  practice", 2502, int((m500.split == "practice").sum()), macro="BigPracticeImages")
    check("  real, train and practice", 238751, int((m500.label == 0).sum()), macro="BigReal")
    check("  fake, train and practice", 238751, int((m500.label == 1).sum()), macro="BigFake")
    check("  generators", 4782, m500[m500.label == 1].generator.nunique(), macro="BigGenerators")
    # the second OpenFake sample (task L4), drawn after the first sample's ids were taken out of the index
    confirm = pd.read_parquet(REPO / "data/openfake_confirmation/data/v2/openfake/manifest_clean.parquet")
    first = pd.read_parquet(REPO / "data/v2/openfake/manifest_clean.parquet")
    check("second OpenFake sample: images", 6959, len(confirm), macro="ConfirmImages")
    check("  generators it shares with the first sample", 15,
          len(set(confirm[confirm.label == 1].generator) & set(first[first.label == 1].generator)), macro="ConfirmGenerators")
    check("  [behind the text] ids it shares with the first sample", 0, len(set(confirm.id) & set(first.id)))
    check("  real sources", ["COCO", "FFHQ", "LandscapesHQ", "VISION"], sorted(m500[m500.label == 0].generator.unique()))
    check("  every 50K image is in the 500K set, with its split", True,
          bool(m50.merge(m500, on=["id", "split"]).shape[0] == len(m50)))
    check("  [behind the text] practice share of the 50K set, percent", 5, round(100 * (m50.split == "practice").mean()))
    build = git_show("src/aigi/build.py")
    check("code: stored crop side", True, "CROP = 256" in build)
    check("code: every 20th row is practice", True, "PRACTICE_EVERY = 20" in build)
    oi = pd.read_parquet(REPO / "data/v2_500k_oi/manifest_clean.parquet")
    n_oi = int(oi.id.str.startswith("oi").sum())
    check("Open Images variant: Open Images photos", 41620, n_oi, macro="OiPhotos")
    check("  real train rows kept from the 500K set", 237500 - 41620, int(((oi.split == "train") & (oi.label == 0)).sum()) - n_oi)
    check("  size unchanged", len(m500), len(oi))
    check("  real, train and practice", 238751, int((oi.label == 0).sum()))
    check("  fake, train and practice", 238751, int((oi.label == 1).sum()))
    check("  generators", 4782, oi[oi.label == 1].generator.nunique())
    check("  real sources", ["COCO", "FFHQ", "LandscapesHQ", "OpenImages", "VISION"], sorted(oi[oi.label == 0].generator.unique()))
    check("  fakes are the 500K set's fakes", True, set(oi[oi.label == 1].id) == set(m500[m500.label == 1].id))
    check("  practice split is the 500K set's", True, set(oi[oi.split == "practice"].id) == set(m500[m500.split == "practice"].id))
    return m50


def test_sets():
    print("\n-- test sets")
    ev = pd.read_parquet(REPO / "data/v2/commfor_eval/manifest_clean.parquet")
    of = pd.read_parquet(REPO / "data/v2/openfake/manifest_clean.parquet")
    check("Eval: real", 25683, int((ev.label == 0).sum()), macro="EvalReal")
    check("  fake", 25918, int((ev.label == 1).sum()), macro="EvalFake")
    check("  generators", 21, ev[ev.label == 1].generator.nunique(), macro="EvalGenerators")
    check("  real sources", ["LAION", "RAISE", "coco", "ffhq", "imagenet"], sorted(ev[ev.label == 0].real_source.unique()))
    check("OpenFake: real", 5597, int((of.label == 0).sum()), macro="OpenFakeReal")
    check("  fake", 5786, int((of.label == 1).sum()), macro="OpenFakeFake")
    per = of[of.label == 1].generator.value_counts()
    check("  generators", 20, len(per), macro="OpenFakeGenerators")
    check("  most fakes from one generator", 300, int(per.max()))
    check("  real sources", ["docci", "imagenet"], sorted(of[of.label == 0].generator.unique()))
    check("Eval fakes that arrived as PNG, percent", 85, round(100 * (ev[ev.label == 1].orig_format == "PNG").mean()), macro="EvalFakePng")
    check("Eval reals that arrived as JPEG, percent", 61, round(100 * (ev[ev.label == 0].orig_format == "JPEG").mean()), macro="EvalRealJpeg")
    check("OpenFake reals that arrived as JPEG, percent", 100, round(100 * (of[of.label == 0].orig_format == "JPEG").mean()))
    check("  every one of them", True, bool((of[of.label == 0].orig_format == "JPEG").all()))
    check("OpenFake fakes that arrived as JPEG, percent", 52, round(100 * (of[of.label == 1].orig_format == "JPEG").mean()), macro="OpenFakeFakeJpeg")
    table = pd.read_csv(io.StringIO(git_show("docs/generator_dates.csv")))
    status = table.groupby(["dataset", "v8_training_status"]).size()
    check("V8: Eval generators absent from training", 17, int(status[("commfor_eval", "absent")]))
    check("  Eval generators of a family in training", 4, int(status[("commfor_eval", "same_family")]))
    check("  OpenFake generators absent from training", 19, int(status[("openfake", "absent")]))
    check("  OpenFake generators of a family in training", 1, int(status[("openfake", "same_family")]))
    check("  test generators in all", 41, len(table), macro="TestGenerators")
    check("  test generators marked as in the training set", 0, int((~table.v8_training_status.isin(["absent", "same_family"])).sum()))


def shortcut(m50, tmp, quick):
    print("\n-- the shortcut")
    first = pd.read_parquet(REPO / "data/commfor_small/manifest_50000.parquet")
    real, fake = first[first.label == 0], first[first.label == 1]
    check("reals that arrived as JPEG", 11205, int((real.orig_format == "JPEG").sum()), macro="RealsJpeg")
    check("  every JPEG in the set is at quality 75", True, bool((first[first.orig_format == "JPEG"].jpeg_quality == 75).all()))
    check("  the JPEG reals are the COCO and VISION photos", ["COCO", "VISION"], sorted(real[real.orig_format == "JPEG"].generator.unique()))
    check("fakes that arrived as PNG", 24446, int((fake.orig_format == "PNG").sum()), macro="FakesPng")
    check("  as a share, percent", 98, round(100 * (fake.orig_format == "PNG").mean()))
    jpegs = first[first.orig_format == "JPEG"]
    check("JPEG files that are real, percent", 95, round(100 * (jpegs.label == 0).mean()), macro="JpegRealShare")
    check("  the PNG reals are the FFHQ and LandscapesHQ photos", ["FFHQ", "LandscapesHQ"], sorted(real[real.orig_format == "PNG"].generator.unique()))
    check("  every real is a JPEG or a PNG", True, bool(real.orig_format.isin(["JPEG", "PNG"]).all()))
    check("short sides of the fakes", [256, 512, 1024], sorted(int(x) for x in fake[["width", "height"]].min(axis=1).unique()))
    if quick:
        print("skipped   metadata classifier (rerun without --quick): 0.998 [0.997, 0.999], width 0.968, bytes 0.912, orig_format 0.716, first crops 0.609, rebuilt crops 0.562 [0.541, 0.585]")
    else:
        def rows(manifest):
            out = run(tmp, "metadata_classifier.py", "--manifest", manifest)
            found = re.findall(r"^(originals|crops)\s+(.+?)\s+(\d\.\d{3})\s+\[(\d\.\d{3}), (\d\.\d{3})\]$", out, re.M)
            return {(version, name.strip()): (float(v), float(lo), float(hi)) for version, name, v, lo, hi in found}
        a = rows("data/commfor_small/manifest_50000.parquet")
        b = rows("data/v2/commfor_small/manifest_clean.parquet")
        check("metadata classifier, originals, all features", 0.998, a[("originals", "all features")][0], 3, macro="MetaOrig")
        check("  interval low", 0.997, a[("originals", "all features")][1], 3, macro="MetaOrigLo")
        check("  interval high", 0.999, a[("originals", "all features")][2], 3, macro="MetaOrigHi")
        check("  width alone", 0.968, a[("originals", "width")][0], 3, macro="MetaOrigWidth")
        check("  [behind the text] bytes alone", 0.912, a[("originals", "bytes")][0], 3)
        check("  format alone", 0.716, a[("originals", "orig_format")][0], 3, macro="MetaOrigFormat")
        check("metadata classifier, first-version crops", 0.609, a[("crops", "all features")][0], 3, macro="MetaFirst")
        check("  interval low", 0.588, a[("crops", "all features")][1], 3, macro="MetaFirstLo")
        check("  interval high", 0.631, a[("crops", "all features")][2], 3, macro="MetaFirstHi")
        check("  file size alone gives the same", 0.609, a[("crops", "bytes")][0], 3)
        check("metadata classifier, rebuilt crops", 0.562, b[("crops", "all features")][0], 3, macro="MetaRebuilt")
        check("  interval low", 0.541, b[("crops", "all features")][1], 3, macro="MetaRebuiltLo")
        check("  interval high", 0.585, b[("crops", "all features")][2], 3, macro="MetaRebuiltHi")
        check("  file size alone gives the same", 0.562, b[("crops", "bytes")][0], 3)
        check("  every other crop feature alone is at 0.500", True,
              all(v[0] == 0.5 for (version, name), v in b.items() if version == "crops" and name not in ("all features", "bytes")))
    # The JPEG history test on the first models, from its saved scores (scripts/jpeg_history_test.py).
    res = pd.read_parquet(REPO / "experiment_results/results_jpeg75/results.parquet")
    ev = res[res.test_set == "commfor_eval"].pivot(index="run_id", columns="condition", values="auroc")
    check("first models, runs in the JPEG history test", 4, len(ev))
    check("Eval AUROC as built, lowest", 0.79, ev["clean"].min(), 2, macro="HistEvalBeforeLo")
    check("  highest", 0.85, ev["clean"].max(), 2, macro="HistEvalBeforeHi")
    check("Eval AUROC after a quality 75 pass, lowest", 0.62, ev["jpeg75"].min(), 2, macro="HistEvalAfterLo")
    check("  highest", 0.76, ev["jpeg75"].max(), 2, macro="HistEvalAfterHi")
    op = res[res.test_set == "openfake"].pivot(index="run_id", columns="condition", values="auroc")
    check("OpenFake AUROC, largest move after the pass, either direction", 0.08, (op["jpeg75"] - op["clean"]).abs().max(), 2, macro="HistOpenFakeMove")
    check("  it moves both ways", True, bool(((op["jpeg75"] - op["clean"]) > 0).any() and ((op["jpeg75"] - op["clean"]) < 0).any()))
    scores = pd.read_parquet(REPO / "experiment_results/results_jpeg75/scores.parquet")
    fakes = scores[scores.label == 1].assign(called=lambda d: d.score > 0)
    share = fakes.groupby(["run_id", "test_set", "condition"]).called.mean().unstack("condition")
    check("[behind the text] cells (model, test set) where fewer fakes were called fake after the pass", 8, int((share["jpeg75"] < share["clean"]).sum()))
    check("  of cells", 8, len(share))
    reals = scores[scores.label == 0].assign(called=lambda d: d.score > 0)
    rshare = reals.groupby(["run_id", "test_set", "condition"]).called.mean().unstack("condition")
    check("[behind the text] cells where fewer reals were called fake after the pass", 5, int((rshare["jpeg75"] < rshare["clean"]).sum()))


def rebuild_and_limits(tmp, quick):
    print("\n-- the rebuild")
    build, rebuild = git_show("src/aigi/build.py"), git_show("scripts/rebuild_from_originals.py")
    check("code: shared JPEG quality", True, "SHARED_QUALITY = 75" in build)
    check("code: bilinear resize of the short side to the crop size", True, "Image.Resampling.BILINEAR" in build and "resized_size(*img.size, side)" in build)
    check("code: crops saved at JPEG quality 95", True, 'crop.save(out / "images" / condition / f"{image_id}.jpg", quality=95)' in rebuild)
    check("code: seeded position for train, center for the rest", True, 'if split == "train":' in build and "(new_width - side) // 2" in build)

    print("\n-- limits: the Eval drop (Atto, 50K, clean, three seeds each)")
    cells = {"native crop, mixed history": ("results", "ladder-atto", "commfor_eval", 0.787, "AttoFirst"),
             "native crop, shared history": ("experiment_results/results_q75eq", "q75eq-atto", "commfor_eval_q75", 0.651, "AttoPassOnly"),
             "resize, shared history (the rebuild)": ("experiment_results/results_v2", "v2-atto-s", "commfor_eval", 0.688, "AttoRebuilt"),
             "resize, mixed history": ("experiment_results/results_attribution_resize_mixed_history", "resize-mixedhistory-atto", "commfor_eval", 0.696, "AttoResizeOnly")}
    mean = {}
    for name, (folder, prefix, test_set, used, macro) in cells.items():
        r = pd.read_parquet(REPO / folder / "results.parquet")
        r = r[r.run_id.str.startswith(prefix) & (r.condition == "clean") & (r.test_set == test_set)]
        assert len(r) == 3, (name, len(r))
        mean[macro] = r.auroc.mean()
        check(name, used, mean[macro], 3, macro=macro)
    check("drop with both changes", 0.10, mean["AttoFirst"] - mean["AttoRebuilt"], 2, macro="AttribBothDrop")
    check("  drop with the quality 75 pass alone", 0.14, mean["AttoFirst"] - mean["AttoPassOnly"], 2, macro="AttribPassDrop")
    check("  drop with the resize alone", 0.09, mean["AttoFirst"] - mean["AttoResizeOnly"], 2, macro="AttribResizeDrop")

    print("\n-- limits: shrink factor (scripts/shrink_factor_check.py)")
    if quick:
        print("skipped   rerun without --quick: 0.852 [0.840, 0.864], raw 0.512, whole-number share 55% and 100%, 73% to 19%, LAION median spread 7.5 points over 24 runs")
    else:
        out = run(tmp, "shrink_factor_check.py", "--drive", DRIVE5, "--out", Path(tmp) / "v3")
        m = re.search(r"tree, practice rows: (\d\.\d{3}) \[(\d\.\d{3}), (\d\.\d{3})\]", out)
        check("label from shrink factor, tree", 0.852, float(m.group(1)), 3, macro="ShrinkAuroc")
        check("  interval low", 0.840, float(m.group(2)), 3, macro="ShrinkAurocLo")
        check("  interval high", 0.864, float(m.group(3)), 3, macro="ShrinkAurocHi")
        m = re.search(r"practice\s+raw AUROC (\d\.\d{3}).*whole-number share real (\d+)%, fake (\d+)%", out)
        check("[behind the text] label from shrink factor, raw score", 0.512, float(m.group(1)), 3)
        check("  reals with a whole-number factor, percent", 55, int(m.group(2)), macro="ShrinkWholeReals")
        check("  fakes with a whole-number factor, percent", 100, int(m.group(3)))
        bins = pd.read_csv(Path(tmp) / "v3/share_by_bin.csv")
        pooled = bins[(bins["view"] == "pooled") & (bins.test_set == "commfor_eval") & (bins.label == 0)].groupby("bin").share_fake.mean()
        check("Eval reals called fake below a factor of 1.5, percent", 73, round(100 * pooled["<1.5"]), macro="ShrinkCalledFakeSmall")
        check("  at 4.5 and above, percent", 19, round(100 * pooled[">=4.5"]), macro="ShrinkCalledFakeLarge")
        spread = pd.read_csv(Path(tmp) / "v3/spread.csv")
        laion = spread[(spread["view"] == "within source") & (spread.test_set == "commfor_eval") & (spread.label == 0) & (spread.source == "LAION")]
        check("runs in the shrink-factor check", 24, len(laion), macro="ShrinkRuns")
        check("LAION reals, median spread across bins, points", 7.5, 100 * laion.spread.median(), 1, macro="ShrinkLaionSpread")

        # The same measure for the 12 runs of the Open Images ladder, with the script's own functions.
        code = (
            "import sys, pandas as pd, shrink_factor_check as s\n"
            "drive, results = sys.argv[1], sys.argv[2]\n"
            "m = pd.read_parquet(f'{drive}/' + s.MANIFESTS['commfor_eval'])\n"
            "shrink = m[['id']].assign(shrink=s.shrink_factor(m), source=s.source_of('commfor_eval', m))\n"
            "scores = pd.read_parquet(f'{results}/scores.parquet')\n"
            "scores = scores[(scores.condition == 'clean') & (scores.test_set == 'commfor_eval')]\n"
            "res = pd.read_parquet(f'{results}/results.parquet')\n"
            "thr = res[res.condition == 'clean'].groupby('run_id').threshold.first()\n"
            "scored = scores.merge(shrink, on='id', validate='many_to_one')\n"
            "scored['called_fake'] = scored.score > scored.run_id.map(thr)\n"
            "for run_id, g in scored.groupby('run_id'):\n"
            "    t = s.share_by_bin(g, True)\n"
            "    t = t[(t.label == 0) & (t.source == 'LAION')]\n"
            "    print(run_id, t.share_fake.max() - t.share_fake.min())\n"
        )
        env = {"PYTHONPATH": f"{tmp}/src:{tmp}/scripts", "PATH": "/usr/bin:/bin"}
        got = subprocess.run([sys.executable, "-c", code, str(DRIVE5), str(REPO / "experiment_results/results_v2_oi")],
                             cwd=REPO, env=env, capture_output=True, text=True)
        assert got.returncode == 0, got.stderr[-2000:]
        spreads = pd.Series([float(line.split()[1]) for line in got.stdout.splitlines()])
        check("runs of the Open Images ladder", 12, len(spreads))
        check("  LAION reals, median spread across bins, points", 22, 100 * spreads.median(), 0, macro="ShrinkLaionSpreadOi")

    print("\n-- checks: JPEG 50 against clean (scripts/jpeg50_shift.py, Base at 5e-5)")
    if quick:
        print("skipped   rerun without --quick: 10 of 12 small-model cells at or above clean, 0 of 4 Base cells, highest rise 0.018; input order falls in 24 of 24 cells, by 0.007 to 0.143")
    else:
        run(tmp, "jpeg50_shift.py", "--platform", DRIVE5 / "results/50k", DRIVE5 / "results/500k", DRIVE7 / "results/base_lr5e5",
            "--input", DRIVE5 / "results/input_order", DRIVE7 / "results/base_lr5e5_input_order",
            "--data", DRIVE5 / "manifests/data", "--out", Path(tmp) / "v4")
        summary = pd.read_csv(Path(tmp) / "v4/summary.csv")
        row = summary[summary.base == "base-lr5e5"].set_index("quantity").value
        above, of_small = row["platform, test sets: small-model cells at or above clean"].split(" of ")
        check("platform order, test sets: small-model cells at or above clean", 10, int(above), macro="JfSmallAbove")
        check("  of small-model cells", 12, int(of_small), macro="JfSmallCells")
        base_above, of_base = row["platform, test sets: Base cells at or above clean"].split(" of ")
        check("  Base cells at or above clean", 0, int(base_above))
        check("  of Base cells", 4, int(of_base), macro="JfBaseCells")
        check("  highest AUROC change", 0.018, float(row["platform, test sets: highest AUROC change"]), 3, macro="JfRiseHi")
        cells = pd.read_csv(Path(tmp) / "v4/cells.csv")
        small = cells[(cells.order == "platform") & cells.model.isin(["atto", "pico", "nano"]) & (cells.test_set != "practice") & (cells.auroc_change >= 0)]
        check("  [behind the text] those cells counted from cells.csv", 10, len(small))
        check("  in each, reals move toward real", True, bool((small.real_shift < 0).all()))
        check("  in each, fakes move less than reals", True, bool((small.fake_shift.abs() < small.real_shift.abs()).all()))
        check("input order: cells (four sizes, two training sets, three sets scored)", 24, int(row["input: cells"]))
        check("  cells where AUROC falls", 24, int(row["input: cells where AUROC falls"]))
        check("  smallest fall", 0.007, float(row["input: smallest fall"]), 3, macro="JfFallLo")
        check("  largest fall", 0.143, float(row["input: largest fall"]), 3, macro="JfFallHi")

    print("\n-- limits: overlap (scripts/overlap_check.py)")
    if quick:
        print("skipped   rerun without --quick: 0 shared originals for each of four training sets against each test set, 233 of 51,601 and 58 of 11,383 repeats, largest change 0.0042")
    else:
        hashes = Path(tmp) / "hashes"
        hashes.mkdir()
        (hashes / "commfor_small_originals.parquet").symlink_to(DRIVE8 / "originals/commfor_small_originals.parquet")
        (hashes / "open_images_sha256.parquet").symlink_to(DRIVE8 / "open_images_training_set/open_images_sha256.parquet")
        out = run(tmp, "overlap_check.py", "--drive", DRIVE5, "--hashes", hashes, "--out", Path(tmp) / "v6")
        pairs = re.findall(r"(train50k|pilot_oi|train500k|train500k_oi) x (commfor_eval|openfake): (\d+) test images", out)
        check("training set and test set pairs checked", 8, len(pairs))
        check("  test images sharing an original with a training set, largest over the pairs", 0, max(int(n) for _, _, n in pairs))
        check("Eval and OpenFake share originals", 0, int(re.search(r"commfor_eval x openfake: (\d+) shared", out).group(1)))
        check("repeat copies inside Eval", 233, int(re.search(r"within commfor_eval: (\d+) repeat copies", out).group(1)), macro="OverlapEvalRepeats")
        check("repeat copies inside OpenFake", 58, int(re.search(r"within openfake: (\d+) repeat copies", out).group(1)), macro="OverlapOpenFakeRepeats")
        dedup = pd.read_csv(Path(tmp) / "v6/auroc_deduplicated.csv")
        check("[behind the text] Eval images scored", 51601, int(dedup[dedup.test_set == "commfor_eval"].n_before.iloc[0]))
        check("[behind the text] OpenFake images scored", 11383, int(dedup[dedup.test_set == "openfake"].n_before.iloc[0]))
        check("largest AUROC change with repeats removed", 0.0042, dedup.change.abs().max(), 4, macro="OverlapMaxChange")
        check("  cells compared", 384, len(dedup))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--quick", action="store_true", help="skip the reruns of the tracked scripts")
    p.add_argument("--macros", default=str(CODE / "report/numbers_data.tex"), help="the file of macros to compare")
    args = p.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(["git", "archive", "HEAD", "src", "scripts"], cwd=CODE, capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=archive, check=True)
        m50 = training_data()
        test_sets()
        shortcut(m50, tmp, args.quick)
        rebuild_and_limits(tmp, args.quick)
    compare_macros(args.macros, args.quick)
    print(f"\n{sum(ROWS)} of {len(ROWS)} numbers agree" + ("" if all(ROWS) else "  <-- some differ"))
    sys.exit(0 if all(ROWS) else 1)


if __name__ == "__main__":
    main()
