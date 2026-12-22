"""Write section 6's numbers and cost table (cost, the reference model, Figure 7).

    uv run python scripts/section6_numbers.py

Reads
    docs/results/cost/cost.csv, cost_env.json   written by `python -m aigi.cost --out docs/results/cost`
    docs/results/v2/reference_model.csv         task V2, input order, from docs/v2_findings.md
    docs/generator_dates.csv                    task D4, for the Figure 7 counts
    docs/results/errors_by_group_open_images.csv  AUROC per OpenFake generator, for Figure 7's trend

and writes
    report/numbers_section6.tex   one macro per number, named as in report_numbers.py
    report/tables/cost.tex        params, GMACs and latency per model (a tabular only)

The GPU columns appear in the table only once cost.csv has GPU latencies; until
then the table has params, GMACs and CPU latency only.

Macro names:
    Params<Model>, Gmacs<Model>          millions of parameters, GMACs at 1x3x224x224
    CpuMs<Model>                         CPU latency, batch 1, 4 threads, ms
    GpuMsOne<Model>, GpuMsSixtyFour<Model>  GPU fp16 latency at batch 1 and 64, ms
    CpuName, GpuName, TorchVersion       the machine and library the latencies came from
    GmacsRatioBaseAtto, CpuRatioBaseAtto Base over Atto
    RefAuroc<TestSet><Condition>, RefAurocLo..., RefAurocHi...  the released model's AUROC
    RefDrop<TestSet><Condition>          its clean AUROC minus AUROC under the condition
    RefMap<Condition>, RefAccuracy<Condition>  Eval only; the paper's two metrics
    RefPaperMap, RefPaperAccuracy        the paper's own clean Eval numbers
    RefMapAuthors, RefAuthorsImages      the released model's mAP under the authors' preprocessing,
    RefMapNativeCrops                    its mAP on our first, native-resolution crops of the same images
                                         and how many Eval originals that check scored
    DatesVerified, DatesFamilyOnly, DatesNoDate, DatesOpenFake  Figure 7 generator counts
    DatesBaseHigher                      OpenFake generators on which Base's clean AUROC is above
                                         the mean of the three smaller models'
    DatesSlope, DatesSlopeLo, DatesSlopeHi  AUROC per year on the verified dates and its interval,
                                         as scripts/make_figure6.py fits and prints them
    DatesLastYear, DatesLastYearGenerators, DatesLastYearAurocLo, DatesLastYearAurocHi
                                         the latest release year among the verified dates, how many
                                         generators it has, and their lowest and highest AUROC
"""

import json
from pathlib import Path

import pandas as pd

from make_figure6 import per_generator_auroc, trend_slope

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"atto": "Atto", "pico": "Pico", "nano": "Nano", "base": "Base"}
TEST_SETS = {"commfor_eval": "Eval", "openfake": "OpenFake"}
CONDITIONS = {"clean": "Clean", "jpeg50": "JpegFifty", "downscale": "Downscale", "social": "Social"}
PAPER = {"map": 0.971, "accuracy": 0.861}  # Park and Owens, Table 2, row "Ours", clean Eval
# The released model on Eval's originals under the authors' preprocessing: what
# `scripts/harness_check_resize.py --every 8` printed on Dec 5 (resize_check.parquet in results_harness).
# `scripts/harness_check_resize.py --every 8` on the first version of the Eval set: the released model's mAP under the
# authors' preprocessing and on our native-resolution crops of the same images (its file resize_check.parquet)
AUTHORS_PREPROCESSING = {"map": 0.965, "map_native_crops": 0.904, "images": 6497}


def fmt(value, digits):
    return "--" if pd.isna(value) else f"{value:.{digits}f}"


def cost_macros(cost: pd.DataFrame, env: dict) -> tuple[dict, str]:
    m = {}
    for _, r in cost.iterrows():
        name = MODELS[r["model"]]
        m[f"Params{name}"] = fmt(r["params_M"], 1)
        m[f"Gmacs{name}"] = fmt(r["GMACs"], 2)
        m[f"CpuMs{name}"] = fmt(r["cpu_ms_b1"], 0)
        m[f"GpuMsOne{name}"] = fmt(r["gpu_fp16_ms_b1"], 2)
        m[f"GpuMsSixtyFour{name}"] = fmt(r["gpu_fp16_ms_b64"], 1)
    by = cost.set_index("model")
    m["GmacsRatioBaseAtto"] = f"{by.loc['base', 'GMACs'] / by.loc['atto', 'GMACs']:.0f}"
    m["CpuRatioBaseAtto"] = f"{by.loc['base', 'cpu_ms_b1'] / by.loc['atto', 'cpu_ms_b1']:.1f}"
    m["CpuName"] = env.get("cpu_name") or env.get("cpu") or "unknown"
    m["GpuName"] = env.get("gpu") or "not measured yet"
    m["TorchVersion"] = env["torch"]

    has_gpu = cost["gpu_fp16_ms_b1"].notna().any()
    rows = []
    for _, r in cost.iterrows():
        row = f"{MODELS[r['model']]} & {fmt(r['params_M'], 1)} & {fmt(r['GMACs'], 2)} & {fmt(r['cpu_ms_b1'], 0)}"
        if has_gpu:
            row += f" & {fmt(r['gpu_fp16_ms_b1'], 2)} & {fmt(r['gpu_fp16_ms_b64'], 1)}"
        rows.append(row + " \\\\")
    if has_gpu:
        head = ["\\begin{tabular}{lrrrrr}", "\\toprule",
                " & Params & & CPU & \\multicolumn{2}{c}{GPU fp16} \\\\", "\\cmidrule(lr){5-6}",
                "Model & (M) & GMACs & b1 (ms) & b1 (ms) & b64 (ms) \\\\"]
    else:
        head = ["\\begin{tabular}{lrrr}", "\\toprule",
                " & Params & & CPU \\\\", "Model & (M) & GMACs & b1 (ms) \\\\"]
    table = "\n".join([*head, "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", ""])
    return m, table


def reference_macros(ref: pd.DataFrame) -> dict:
    m = {}
    for _, r in ref.iterrows():
        key = TEST_SETS[r["test_set"]] + CONDITIONS[r["condition"]]
        m[f"RefAuroc{key}"] = fmt(r["auroc"], 3)
        m[f"RefAurocLo{key}"] = fmt(r["auroc_lo"], 3)
        m[f"RefAurocHi{key}"] = fmt(r["auroc_hi"], 3)
        clean = ref[(ref["test_set"] == r["test_set"]) & (ref["condition"] == "clean")]["auroc"].iloc[0]
        if r["condition"] != "clean":
            m[f"RefDrop{key}"] = f"{clean - r['auroc']:.3f}"
        if r["test_set"] == "commfor_eval":
            m[f"RefMap{CONDITIONS[r['condition']]}"] = fmt(r["map"], 3)
            m[f"RefAccuracy{CONDITIONS[r['condition']]}"] = fmt(r["accuracy"], 3)
    m["RefPaperMap"] = f"{PAPER['map']:.3f}"
    m["RefPaperAccuracy"] = f"{PAPER['accuracy']:.3f}"
    m["RefMapAuthors"] = f"{AUTHORS_PREPROCESSING['map']:.3f}"
    m["RefMapNativeCrops"] = f"{AUTHORS_PREPROCESSING['map_native_crops']:.3f}"
    m["RefAuthorsImages"] = f"{AUTHORS_PREPROCESSING['images']:,}"
    return m


def dates_macros(dates: pd.DataFrame) -> dict:
    of = dates[dates["dataset"] == "openfake"]
    status = of["date_status"].value_counts()
    return {
        "DatesOpenFake": str(len(of)),
        "DatesVerified": str(status.get("verified", 0)),
        "DatesFamilyOnly": str(status.get("family_only", 0)),
        "DatesNoDate": str(status.get("unverified", 0) + status.get("conflict", 0)),
    }


def signed(value: float) -> str:
    """Three decimals with the sign shown, the minus set in math mode."""
    return f"\\ensuremath{{-}}{abs(value):.3f}" if round(value, 3) < 0 else f"+{abs(value):.3f}"


def trend_macros(errors: pd.DataFrame, dates: pd.DataFrame) -> dict:
    """Figure 7's numbers: Base against the smaller models on each generator, and AUROC against release date."""
    of = dates[dates["dataset"] == "openfake"]
    auroc = per_generator_auroc(errors)  # each generator's mean over every model and seed, as make_figure6.py draws it
    dated = of.set_index("generator").loc[auroc.index].assign(auroc=auroc)
    dated = dated[dated["release_date"].notna()].assign(date=lambda d: pd.to_datetime(d["release_date"]))
    verified = dated[dated["date_status"] == "verified"]
    slope, low, high = trend_slope(verified)

    rows = errors[(errors["test_set"] == "openfake") & (errors["condition"] == "clean") & (errors["kind"] == "generator")]
    is_base = rows["run_id"].str.contains("-base-")
    base, small = rows[is_base].groupby("group")["auroc"].mean(), rows[~is_base].groupby("group")["auroc"].mean()

    last_year = verified["date"].dt.year.max()
    newest = verified[verified["date"].dt.year == last_year]["auroc"]
    return {
        "DatesBaseHigher": str(int((base > small).sum())),
        "DatesSlope": signed(slope),
        "DatesSlopeLo": signed(low),
        "DatesSlopeHi": signed(high),
        "DatesLastYear": str(last_year),
        "DatesLastYearGenerators": str(len(newest)),
        "DatesLastYearAurocLo": f"{newest.min():.2f}",
        "DatesLastYearAurocHi": f"{newest.max():.2f}",
    }


def macros_and_table() -> tuple[dict, str]:
    """Every macro of report/numbers_section6.tex and the text of report/tables/cost.tex."""
    cost = pd.read_csv(ROOT / "docs/results/cost/cost.csv")
    env = json.loads((ROOT / "docs/results/cost/cost_env.json").read_text())
    ref = pd.read_csv(ROOT / "docs/results/v2/reference_model.csv")
    dates = pd.read_csv(ROOT / "docs/generator_dates.csv")
    errors = pd.read_csv(ROOT / "docs/results/errors_by_group_open_images.csv")

    macros, table = cost_macros(cost, env)
    macros |= reference_macros(ref)
    macros |= dates_macros(dates)
    macros |= trend_macros(errors, dates)
    return macros, table


def numbers_tex(macros: dict) -> str:
    lines = ["% Written by scripts/section6_numbers.py. Do not edit by hand.",
             "\\newcommand{\\GpuPending}{\\textit{(GPU run pending)}}"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    return "\n".join(lines) + "\n"


def main():
    macros, table = macros_and_table()
    (ROOT / "report/numbers_section6.tex").write_text(numbers_tex(macros))
    (ROOT / "report/tables/cost.tex").write_text(table)
    print(f"wrote {len(macros)} macros and report/tables/cost.tex")


if __name__ == "__main__":
    main()
