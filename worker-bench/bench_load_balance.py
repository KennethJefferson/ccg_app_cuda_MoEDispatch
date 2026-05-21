"""Load-balance benchmark: train for N steps, log per-expert utilization.

Trains the MoE model on a small corpus and emits a CSV + summary statistics
of how balanced (or imbalanced) the routing decisions are. Utilization is
tokens_per_expert / (capacity_factor * routed_pairs / num_experts).

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to add a load balancing loss to MoE training.md
"""
from __future__ import annotations
import argparse
import csv
import statistics
import sys
from pathlib import Path

import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str((_HERE.parent / "worker-host").resolve()))

from model   import GPT2MoE, GPT2Config  # noqa: E402
from trainer import BinDataset            # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--num-experts", type=int, default=4)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--aux-loss-alpha", type=float, default=0.01)
    p.add_argument("--capacity-factor", type=float, default=1.25)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--csv-out", default="load_balance.csv")
    p.add_argument("--summary-out", default="results.md")
    args = p.parse_args(argv)

    if not torch.cuda.is_available():
        print("error: CUDA not available", file=sys.stderr)
        return 1

    cfg = GPT2Config(
        n_positions=args.seq_len,
        moe_layers=(11,),
        num_experts=args.num_experts,
        top_k=args.top_k,
        aux_loss_alpha=args.aux_loss_alpha,
        capacity_factor=args.capacity_factor,
    )
    model = GPT2MoE(cfg).cuda()
    ds = BinDataset(args.data, args.seq_len)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    rows = [["step", "lm_loss", "aux_loss", "z_loss", "dropped_tokens",
             *(f"expert_{i}_utilization" for i in range(args.num_experts))]]
    for step in range(1, args.steps + 1):
        x, y = ds.get_batch(args.batch, device="cuda")
        optim.zero_grad(set_to_none=True)
        logits, lm, aux, z = model(x, targets=y)
        loss = lm + aux + z
        loss.backward()
        optim.step()

        # Per-expert utilization from the (single) MoE block.
        utilization = [0.0] * args.num_experts
        dropped_tokens = 0
        for blk in model.blocks:
            if blk.is_moe and blk.mlp.stats is not None:
                cnt = blk.mlp.stats.expert_counts.float()
                capacity = max(1, blk.mlp.stats.expert_capacity)
                utilization = (cnt / float(capacity)).tolist()
                dropped_tokens = int(blk.mlp.stats.dropped_tokens.item())
                break
        rows.append([step, float(lm.item()), float(aux.item()), float(z.item()), dropped_tokens, *utilization])

    out_csv = Path(args.csv_out)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    print(f"wrote {out_csv} ({len(rows)-1} steps)")

    # Summary: final-100 mean utilization per expert + the spread between max and min.
    final_window = rows[max(1, len(rows) - 100):]
    by_expert = list(zip(*[r[5:] for r in final_window]))
    means = [statistics.mean(col) for col in by_expert]
    spread = max(means) - min(means)
    summary = {
        "steps_run":     args.steps,
        "num_experts":   args.num_experts,
        "top_k":         args.top_k,
        "aux_alpha":     args.aux_loss_alpha,
        "capacity_factor": args.capacity_factor,
        "final_window_utilization_means":  [round(m, 3) for m in means],
        "max_minus_min": round(spread, 3),
        "verdict":       "balanced" if spread < 0.10 else ("acceptable" if spread < 0.20 else "imbalanced"),
    }
    with Path(args.summary_out).open("a", encoding="utf-8") as f:
        f.write(f"\n## bench_load_balance — {args.steps} steps, alpha={args.aux_loss_alpha}, capacity_factor={args.capacity_factor}\n\n")
        f.write(f"final-window per-expert utilization means: {summary['final_window_utilization_means']}\n")
        f.write(f"max-min utilization spread:                {summary['max_minus_min']:.3f}\n")
        f.write(f"verdict:                                   **{summary['verdict']}**\n")
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
