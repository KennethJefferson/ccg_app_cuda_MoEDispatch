"""Training loop for GPT2MoE on a tokenized .bin corpus.

Loss = LM cross-entropy + sum(aux_loss across MoE blocks) + sum(z_loss across MoE blocks).
AMP fp16 autocast with a GradScaler. Checkpoints every N steps.

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/30_Resources/Courses/Stanford-CS336-Language-Modeling-from-Scratch/04-cs336-lec-04-mixture-of-experts.md
"""
from __future__ import annotations
import json
import math
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler

from model import GPT2MoE, GPT2Config


@dataclass
class TrainConfig:
    data_path:           str
    out_dir:             str         = "out"
    batch_size:          int         = 4
    seq_len:             int         = 1024
    steps:               int         = 1000
    lr:                  float       = 3e-4
    weight_decay:        float       = 0.1
    warmup_steps:        int         = 50
    grad_clip:           float       = 1.0
    log_interval:        int         = 10
    ckpt_interval:       int         = 200
    seed:                int         = 42
    amp:                 bool        = True
    device:              str         = "cuda"


class BinDataset:
    """Memory-mapped flat .bin token stream.

    Expects a numpy .bin file of uint16 GPT-2 BPE token ids (HuggingFace tokenizer output).
    """
    def __init__(self, path: str, seq_len: int):
        self.path = path
        self.seq_len = seq_len
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        if len(self.tokens) < seq_len + 1:
            raise ValueError(f"corpus has only {len(self.tokens)} tokens, need >= {seq_len + 1}")

    def get_batch(self, batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        # Random sample of starting positions.
        ix = torch.randint(0, len(self.tokens) - self.seq_len - 1, (batch_size,))
        x = torch.stack([torch.from_numpy(self.tokens[i  :i+self.seq_len  ].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(self.tokens[i+1:i+self.seq_len+1].astype(np.int64)) for i in ix])
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def lr_schedule(step: int, cfg: TrainConfig) -> float:
    """Linear warmup -> cosine decay over the full training horizon."""
    if step < cfg.warmup_steps:
        return cfg.lr * float(step) / float(max(1, cfg.warmup_steps))
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    return 0.5 * cfg.lr * (1.0 + math.cos(math.pi * min(1.0, progress)))


def train(model: GPT2MoE, ds: BinDataset, cfg: TrainConfig) -> dict:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    model = model.to(device)

    # Parameter groups: no weight decay on bias / norm / embedding params.
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if p.ndim < 2 or "bias" in name or "ln" in name or "embed" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    optim = torch.optim.AdamW(
        [
            {"params": decay,    "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.lr, betas=(0.9, 0.95), eps=1e-8,
    )
    scaler = GradScaler(enabled=cfg.amp)

    log = []
    t0 = time.perf_counter()
    for step in range(1, cfg.steps + 1):
        # LR schedule.
        cur_lr = lr_schedule(step, cfg)
        for pg in optim.param_groups:
            pg["lr"] = cur_lr

        x, y = ds.get_batch(cfg.batch_size, device=cfg.device)

        optim.zero_grad(set_to_none=True)
        with autocast(enabled=cfg.amp, dtype=torch.float16):
            logits, lm_loss, aux_loss, z_loss = model(x, targets=y)
            total_loss = lm_loss + aux_loss + z_loss

        scaler.scale(total_loss).backward()
        if cfg.grad_clip > 0:
            scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optim)
        scaler.update()

        if step % cfg.log_interval == 0 or step == 1:
            entry = {
                "step":       step,
                "lr":         cur_lr,
                "lm_loss":    float(lm_loss.item()),
                "aux_loss":   float(aux_loss.item()),
                "z_loss":     float(z_loss.item()),
                "total_loss": float(total_loss.item()),
                "elapsed_s":  time.perf_counter() - t0,
            }
            # Record per-expert routing fractions for the first MoE block found.
            for blk in model.blocks:
                if blk.is_moe and blk.mlp.stats is not None:
                    counts = blk.mlp.stats.expert_counts.float()
                    total = counts.sum().item()
                    if total > 0:
                        entry["expert_fractions"] = (counts / total).tolist()
                        capacity = max(1, blk.mlp.stats.expert_capacity)
                        entry["expert_utilization"] = (counts / float(capacity)).tolist()
                        entry["dropped_tokens"] = int(blk.mlp.stats.dropped_tokens.item())
                    break
            log.append(entry)
            print(json.dumps(entry, separators=(",", ":")))

        if step % cfg.ckpt_interval == 0 or step == cfg.steps:
            torch.save({"model_state": model.state_dict(),
                        "config":      asdict(cfg),
                        "step":        step},
                       out_dir / f"ckpt_step_{step}.pt")

    # Persist the run log
    with open(out_dir / "train_log.jsonl", "w", encoding="utf-8") as f:
        for entry in log:
            f.write(json.dumps(entry) + "\n")

    return {"steps": cfg.steps, "log_path": str(out_dir / "train_log.jsonl")}
