"""moe-dispatch-kernels CLI: train, eval, route-trace, info.

Examples:
    python cli.py info
    python cli.py train --data wikitext-sample.bin --steps 100 --batch 4 --seq 1024
    python cli.py route-trace --data wikitext-sample.bin --steps 10
    python cli.py eval --ckpt out/ckpt_step_100.pt --data wikitext-sample.bin
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import torch

from model    import GPT2MoE, GPT2Config
from trainer  import train, BinDataset, TrainConfig


def cmd_info(args: argparse.Namespace) -> int:
    print(f"torch:           {torch.__version__}")
    print(f"cuda available:  {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"device:          {torch.cuda.get_device_name(0)}")
        print(f"compute cap:    {torch.cuda.get_device_capability(0)}")
    try:
        import triton
        print(f"triton:          {triton.__version__}")
    except ImportError:
        print("triton:          NOT INSTALLED (required)")
    try:
        import transformers
        print(f"transformers:    {transformers.__version__}")
    except ImportError:
        print("transformers:    NOT INSTALLED (required for tokenizer)")
    return 0


def _build_model(args: argparse.Namespace) -> GPT2MoE:
    moe_layers = tuple(int(x) for x in args.moe_layers.split(",")) if args.moe_layers else (11,)
    cfg = GPT2Config(
        n_positions=args.seq_len,
        moe_layers=moe_layers,
        num_experts=args.num_experts,
        top_k=args.top_k,
        aux_loss_alpha=args.aux_loss_alpha,
        z_loss_beta=args.z_loss_beta,
        capacity_factor=args.capacity_factor,
    )
    model = GPT2MoE(cfg)
    print(f"model: GPT-2 124M with MoE on layers {moe_layers} "
          f"({args.num_experts} experts, top-{args.top_k}); "
          f"{model.num_parameters()/1e6:.1f}M params (excluding embeddings)")
    return model


def _moe_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--moe-layers", default="11",
                   help="comma-separated layer indices to substitute with MoE (default: 11, last)")
    p.add_argument("--num-experts", type=int, default=4)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--aux-loss-alpha", type=float, default=0.01)
    p.add_argument("--z-loss-beta", type=float, default=0.001)
    p.add_argument("--capacity-factor", type=float, default=1.25)


def cmd_train(args: argparse.Namespace) -> int:
    model = _build_model(args)
    ds = BinDataset(args.data, args.seq_len)
    cfg = TrainConfig(
        data_path=args.data, out_dir=args.out_dir,
        batch_size=args.batch, seq_len=args.seq_len, steps=args.steps,
        lr=args.lr, log_interval=args.log_interval,
        ckpt_interval=args.ckpt_interval,
    )
    result = train(model, ds, cfg)
    print(json.dumps(result, indent=2))
    return 0


def cmd_route_trace(args: argparse.Namespace) -> int:
    """Run N forward passes and dump per-step expert assignment fractions to stdout."""
    model = _build_model(args).cuda().eval()
    ds = BinDataset(args.data, args.seq_len)
    print(f"step\tlm_loss\taux_loss\tz_loss\texpert_fractions")
    for step in range(1, args.steps + 1):
        x, y = ds.get_batch(args.batch, device="cuda")
        with torch.no_grad():
            logits, lm_loss, aux, z = model(x, targets=y)
        fractions = []
        for blk in model.blocks:
            if blk.is_moe and blk.mlp.stats is not None:
                cnt = blk.mlp.stats.expert_counts.float()
                total = cnt.sum().item()
                if total > 0:
                    fractions = (cnt / total).tolist()
                break
        print(f"{step}\t{lm_loss.item():.3f}\t{aux.item():.4f}\t{z.item():.4f}\t{fractions}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    model = _build_model(args).cuda().eval()
    ckpt = torch.load(args.ckpt, map_location="cuda")
    model.load_state_dict(ckpt["model_state"])
    ds = BinDataset(args.data, args.seq_len)
    n = 0
    total_loss = 0.0
    for step in range(args.eval_iters):
        x, y = ds.get_batch(args.batch, device="cuda")
        with torch.no_grad():
            _, lm_loss, _, _ = model(x, targets=y)
        total_loss += float(lm_loss.item()) * args.batch
        n += args.batch
    avg = total_loss / max(1, n)
    print(f"eval over {n} sequences: lm_loss={avg:.3f} ppl={torch.tensor(avg).exp().item():.1f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="moe-dispatch-kernels")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="print env info")

    p_train = sub.add_parser("train", help="train GPT-2 with MoE on a flat .bin corpus")
    p_train.add_argument("--data", required=True, help="path to .bin token file")
    p_train.add_argument("--out-dir", default="out")
    p_train.add_argument("--batch", type=int, default=4)
    p_train.add_argument("--seq-len", type=int, default=1024)
    p_train.add_argument("--steps", type=int, default=100)
    p_train.add_argument("--lr", type=float, default=3e-4)
    p_train.add_argument("--log-interval", type=int, default=10)
    p_train.add_argument("--ckpt-interval", type=int, default=200)
    _moe_args(p_train)

    p_trace = sub.add_parser("route-trace", help="forward N batches, dump routing fractions")
    p_trace.add_argument("--data", required=True)
    p_trace.add_argument("--batch", type=int, default=2)
    p_trace.add_argument("--seq-len", type=int, default=512)
    p_trace.add_argument("--steps", type=int, default=10)
    _moe_args(p_trace)

    p_eval = sub.add_parser("eval", help="LM loss + ppl on a held-out .bin")
    p_eval.add_argument("--ckpt", required=True)
    p_eval.add_argument("--data", required=True)
    p_eval.add_argument("--batch", type=int, default=4)
    p_eval.add_argument("--seq-len", type=int, default=1024)
    p_eval.add_argument("--eval-iters", type=int, default=50)
    _moe_args(p_eval)

    args = parser.parse_args(argv)
    cmds = {"info": cmd_info, "train": cmd_train, "route-trace": cmd_route_trace, "eval": cmd_eval}
    return cmds[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
