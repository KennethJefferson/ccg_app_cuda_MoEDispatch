"""Parity check: top-1 with 1 expert ≈ dense baseline (sanity).

This verifies that the MoE machinery degrades gracefully to a dense FFN when
`num_experts=1, top_k=1`. If this fails, there's a bug in the dispatch or
combine kernels — the MoE math should be identity-equivalent with a single
expert that always receives all tokens.

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to upcycle a dense model into an MoE.md
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str((_HERE.parent / "worker-host").resolve()))

from model   import DenseMLP, GPT2Config   # noqa: E402
from moe_layer import MoEFFN                # noqa: E402
from upcycle import upcycle_dense_mlp_to_moe  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--hidden",     type=int, default=768)
    p.add_argument("--ffn-hidden", type=int, default=3072)
    p.add_argument("--batch",      type=int, default=2)
    p.add_argument("--seq",        type=int, default=128)
    p.add_argument("--dtype",      choices=["fp32", "fp16"], default="fp32")
    p.add_argument("--rtol",       type=float, default=1e-2)
    p.add_argument("--atol",       type=float, default=1e-3)
    args = p.parse_args(argv)

    if not torch.cuda.is_available():
        print("error: CUDA not available", file=sys.stderr)
        return 1
    device = torch.device("cuda")
    dtype  = torch.float32 if args.dtype == "fp32" else torch.float16

    torch.manual_seed(0)
    cfg = GPT2Config(n_embd=args.hidden, ffn_hidden=args.ffn_hidden)
    dense = DenseMLP(cfg).to(device).to(dtype).eval()
    # Set dropout to 0 for deterministic check (DenseMLP has a Dropout layer).
    for m in dense.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0

    # Upcycle dense -> 1-expert MoE with top_k=1, no router noise.
    moe = upcycle_dense_mlp_to_moe(
        dense, num_experts=1, top_k=1,
        aux_loss_alpha=0.0, z_loss_beta=0.0, add_router_noise=0.0,
    ).to(device).to(dtype).eval()

    x = torch.randn(args.batch, args.seq, args.hidden, dtype=dtype, device=device)

    # Reference: plain dense forward.
    with torch.no_grad():
        dense_out = dense(x)
        moe_out, aux, z = moe(x)

    max_abs = (dense_out - moe_out).abs().max().item()
    max_rel = ((dense_out - moe_out).abs() / (dense_out.abs() + 1e-8)).max().item()
    print(f"shape:    dense={tuple(dense_out.shape)} moe={tuple(moe_out.shape)}")
    print(f"max abs:  {max_abs:.4e}   (tol {args.atol:.0e})")
    print(f"max rel:  {max_rel:.4e}   (tol {args.rtol:.0e})")
    print(f"aux loss: {aux.item():.6f}   (should be ~0)")
    print(f"z loss:   {z.item():.6f}   (should be ~0)")

    passed = max_abs <= args.atol or max_rel <= args.rtol
    print("RESULT:   PASS" if passed else "RESULT:   FAIL")
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
