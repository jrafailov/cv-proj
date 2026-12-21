"""Write section 6's numbers and cost table (cost, the reference model, Figure 6).

    uv run python scripts/section6_numbers.py

Reads
    docs/results/cost/cost.csv, cost_env.json   written by `python -m aigi.cost --out docs/results/cost`
    docs/results/v2/reference_model.csv         task V2, input order, from docs/v2_findings.md
    docs/generator_dates.csv                    task D4, for the Figure 6 counts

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
    DatesVerified, DatesFamilyOnly, DatesNoDate, DatesOpenFake  Figure 6 generator counts
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"atto": "Atto", "pico": "Pico", "nano": "Nano", "base": "Base"}
TEST_SETS = {"commfor_eval": "Eval", "openfake": "OpenFake"}
CONDITIONS = {"clean": "Clean", "jpeg50": "JpegFifty", "downscale": "Downscale", "social": "Social"}
PAPER = {"map": 0.971, "accuracy": 0.861}  # Park and Owens, Table 2, row "Ours", clean Eval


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


def main():
    cost = pd.read_csv(ROOT / "docs/results/cost/cost.csv")
    env = json.loads((ROOT / "docs/results/cost/cost_env.json").read_text())
    ref = pd.read_csv(ROOT / "docs/results/v2/reference_model.csv")
    dates = pd.read_csv(ROOT / "docs/generator_dates.csv")

    macros, table = cost_macros(cost, env)
    macros |= reference_macros(ref)
    macros |= dates_macros(dates)

    lines = ["% Written by scripts/section6_numbers.py. Do not edit by hand.",
             "\\newcommand{\\GpuPending}{\\textit{(GPU run pending)}}"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    (ROOT / "report/numbers_section6.tex").write_text("\n".join(lines) + "\n")
    (ROOT / "report/tables/cost.tex").write_text(table)
    print(f"wrote {len(macros)} macros and report/tables/cost.tex")


if __name__ == "__main__":
    main()
