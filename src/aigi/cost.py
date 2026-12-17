"""Compute cost of each model on the ladder: params, GMACs, GPU and CPU latency.

    uv run python -m aigi.cost                # everything this machine can run
    uv run python -m aigi.cost --no-gpu       # skip GPU latency (laptop)

Prints one row per model and writes results/cost.csv plus results/cost_env.json
(hardware and library versions the numbers came from). Params and GMACs need no
GPU; GPU latency columns are left empty when CUDA is unavailable.
"""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import fvcore
import pandas as pd
import timm
import torch
from fvcore.nn import FlopCountAnalysis

from aigi.models import LADDER, create_model, param_count

INPUT_SHAPE = (3, 224, 224)
GPU_BATCHES = (1, 64)
GPU_WARMUP, GPU_ITERS = 50, 200
CPU_THREADS, CPU_WARMUP, CPU_ITERS = 4, 10, 100


def gmacs(model: torch.nn.Module) -> float:
    # fvcore counts one fused multiply-add as one "flop", i.e. it reports MACs.
    x = torch.randn(1, *INPUT_SHAPE)
    analysis = FlopCountAnalysis(model, x)
    analysis.unsupported_ops_warnings(False)
    analysis.uncalled_modules_warnings(False)
    return analysis.total() / 1e9


@torch.inference_mode()
def gpu_latency_ms(model: torch.nn.Module, batch: int) -> float:
    model = model.cuda().half()
    x = torch.randn(batch, *INPUT_SHAPE, device="cuda", dtype=torch.half)
    for _ in range(GPU_WARMUP):
        model(x)
    torch.cuda.synchronize()
    times = []
    for _ in range(GPU_ITERS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


@torch.inference_mode()
def cpu_latency_ms(model: torch.nn.Module) -> float:
    torch.set_num_threads(CPU_THREADS)
    model = model.cpu().float()
    x = torch.randn(1, *INPUT_SHAPE)
    for _ in range(CPU_WARMUP):
        model(x)
    times = []
    for _ in range(CPU_ITERS):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def cpu_name() -> str:
    """The CPU's marketing name, e.g. "Apple M2 Pro" or "AMD EPYC 9454"."""
    try:
        if platform.system() == "Darwin":
            import subprocess

            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
            return out.stdout.strip() or platform.machine()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def environment() -> dict:
    env = {
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_name": cpu_name(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "fvcore": getattr(fvcore, "__version__", "unknown"),
        "cpu_threads": CPU_THREADS,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    return env


def main(argv=None) -> pd.DataFrame:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--no-gpu", action="store_true", help="skip GPU latency")
    p.add_argument("--no-cpu", action="store_true", help="skip CPU latency")
    p.add_argument("--out", default="results", help="output directory")
    args = p.parse_args(argv)

    use_gpu = torch.cuda.is_available() and not args.no_gpu
    rows = []
    for name in LADDER:
        model = create_model(name, pretrained=False).eval()
        row = {
            "model": name,
            "params_M": param_count(model) / 1e6,
            "GMACs": gmacs(model),
        }
        row["cpu_ms_b1"] = None if args.no_cpu else cpu_latency_ms(model)
        for b in GPU_BATCHES:
            row[f"gpu_fp16_ms_b{b}"] = gpu_latency_ms(model, b) if use_gpu else None
        rows.append(row)
        print(f"done {name}", flush=True)

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "cost.csv", index=False)
    env = environment()
    (out / "cost_env.json").write_text(json.dumps(env, indent=2) + "\n")

    print(df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(json.dumps(env, indent=2))
    return df


if __name__ == "__main__":
    main()
