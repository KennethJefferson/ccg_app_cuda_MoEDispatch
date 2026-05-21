"""Triton dispatch kernel microbenchmark.

Sweeps (T, K, H, num_experts) and measures end-to-end dispatch latency:
phase 1 (count + slot) + phase 2 (host prefix) + phase 3 (permute).

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/40_Concepts/GPU benchmarks require warm-up iterations and CUDA synchronize.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to compute grid size for a 1D Triton kernel.md
"""
from __future__ import annotations
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str((_HERE.parent / "worker-kernels").resolve()))
from dispatch import dispatch  # noqa: E402


def bench_one(T: int, K: int, H: int, num_experts: int,
              warmup: int = 5, iters: int = 20,
              dtype: torch.dtype = torch.float16) -> dict:
    device = torch.device("cuda")
    x = torch.randn(T, H, dtype=dtype, device=device)
    # Random expert assignment uniform over num_experts.
    topk_idx = torch.randint(0, num_experts, (T, K), dtype=torch.int32, device=device)

    # Warmup
    for _ in range(warmup):
        _ = dispatch(x, topk_idx, num_experts=num_experts)
    torch.cuda.synchronize()

    samples_ms = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = dispatch(x, topk_idx, num_experts=num_experts)
        torch.cuda.synchronize()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)

    samples_ms.sort()
    median_ms = samples_ms[len(samples_ms) // 2]
    p95_ms    = samples_ms[int(0.95 * len(samples_ms))]

    bytes_touched = T * H * x.element_size() * 2 + T * K * 4  # rough lower bound
    gbps = bytes_touched / (median_ms * 1e6)

    return {
        "T": T, "K": K, "H": H, "num_experts": num_experts,
        "dtype": str(dtype).replace("torch.", ""),
        "median_ms": median_ms,
        "p95_ms":    p95_ms,
        "min_ms":    samples_ms[0],
        "mean_ms":   statistics.mean(samples_ms),
        "approx_bandwidth_GB_per_s": round(gbps, 2),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--T-values", default="512,2048,8192",
                   help="token counts to sweep (comma separated)")
    p.add_argument("--K-values", default="1,2", help="top-K values to sweep")
    p.add_argument("--H-values", default="768", help="hidden dims to sweep")
    p.add_argument("--num-experts", default="4,8", help="expert counts to sweep")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters",  type=int, default=20)
    p.add_argument("--dtype",  choices=["fp16", "fp32"], default="fp16")
    p.add_argument("--out", default="results.md", help="append results to this Markdown file")
    args = p.parse_args(argv)

    if not torch.cuda.is_available():
        print("error: CUDA not available", file=sys.stderr)
        return 1

    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    Ts  = [int(x) for x in args.T_values.split(",")]
    Ks  = [int(x) for x in args.K_values.split(",")]
    Hs  = [int(x) for x in args.H_values.split(",")]
    Es  = [int(x) for x in args.num_experts.split(",")]

    rows = []
    for E in Es:
        for H in Hs:
            for K in Ks:
                for T in Ts:
                    print(f"  benching T={T} K={K} H={H} E={E}...", end="", flush=True)
                    r = bench_one(T, K, H, E, args.warmup, args.iters, dtype)
                    print(f" median={r['median_ms']:.3f}ms p95={r['p95_ms']:.3f}ms")
                    rows.append(r)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.write(f"\n## bench_dispatch — dtype={args.dtype}, warmup={args.warmup}, iters={args.iters}\n\n")
        f.write("| T | K | H | E | median ms | p95 ms | min ms | ~GB/s |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['T']} | {r['K']} | {r['H']} | {r['num_experts']} "
                    f"| {r['median_ms']:.3f} | {r['p95_ms']:.3f} | {r['min_ms']:.3f} "
                    f"| {r['approx_bandwidth_GB_per_s']:.2f} |\n")
    print(f"\nWrote results to {out_path}")
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
