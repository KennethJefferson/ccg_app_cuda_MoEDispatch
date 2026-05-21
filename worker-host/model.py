"""GPT-2 124M with configurable MoE-FFN layer substitution.

This is a minimal-but-correct GPT-2 implementation. The point of this project
isn't to re-implement transformers from scratch — we use HuggingFace's GPT-2
config and re-host the model so we can swap any chosen layer's MLP for our
MoEFFN module.

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/40_Concepts/Attention provides direct links between any output and any input position.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/30_Resources/Courses/Stanford-CS336-Language-Modeling-from-Scratch/04-cs336-lec-04-mixture-of-experts.md
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_layer import MoEFFN


@dataclass
class GPT2Config:
    vocab_size:    int   = 50257
    n_positions:   int   = 1024
    n_embd:        int   = 768
    n_layer:       int   = 12
    n_head:        int   = 12
    ffn_hidden:    int   = 3072
    dropout:       float = 0.1
    layer_norm_eps: float = 1e-5
    initializer_range: float = 0.02

    # Which transformer-block indices replace dense MLP with MoEFFN.
    # Default: only the LAST layer (memory-conservative on T1200).
    moe_layers: tuple[int, ...] = field(default_factory=lambda: (11,))
    num_experts:    int   = 4
    top_k:          int   = 2
    aux_loss_alpha: float = 0.01
    z_loss_beta:    float = 0.001
    capacity_factor: float = 1.25


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv  = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=True)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=True)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # Causal mask buffer
        mask = torch.tril(torch.ones(cfg.n_positions, cfg.n_positions, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, cfg.n_positions, cfg.n_positions), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)                                # [B, T, 3C]
        q, k, v = qkv.split(C, dim=2)
        # [B, n_head, T, head_dim]
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # Use PyTorch's built-in SDPA when available — falls back to the
        # explicit-softmax path otherwise. Either is correct here; SDPA is faster.
        if hasattr(F, "scaled_dot_product_attention"):
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                              dropout_p=self.attn_dropout.p if self.training else 0.0)
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
            att = (q @ k.transpose(-2, -1)) * scale
            att = att.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
            att = att.softmax(dim=-1)
            att = self.attn_dropout(att)
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y))


class DenseMLP(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()
        self.up   = nn.Linear(cfg.n_embd, cfg.ffn_hidden)
        self.down = nn.Linear(cfg.ffn_hidden, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.down(F.gelu(self.up(x), approximate="tanh")))


class Block(nn.Module):
    """One transformer block. `is_moe` switches the MLP for MoEFFN."""

    def __init__(self, cfg: GPT2Config, is_moe: bool):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_eps)
        self.is_moe = is_moe
        if is_moe:
            self.mlp = MoEFFN(
                hidden=cfg.n_embd, ffn_hidden=cfg.ffn_hidden,
                num_experts=cfg.num_experts, top_k=cfg.top_k,
                aux_loss_alpha=cfg.aux_loss_alpha, z_loss_beta=cfg.z_loss_beta,
                capacity_factor=cfg.capacity_factor,
                dropout=cfg.dropout,
            )
        else:
            self.mlp = DenseMLP(cfg)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (x, aux_loss, z_loss). aux/z are zero for dense blocks."""
        x = x + self.attn(self.ln1(x))
        if self.is_moe:
            mlp_out, aux, z = self.mlp(self.ln2(x))
            x = x + mlp_out
            return x, aux, z
        else:
            x = x + self.mlp(self.ln2(x))
            zero = torch.zeros((), dtype=x.dtype, device=x.device)
            return x, zero, zero


class GPT2MoE(nn.Module):
    """GPT-2 with selected layers replaced by MoEFFN."""

    def __init__(self, cfg: GPT2Config):
        super().__init__()
        self.cfg = cfg
        moe_set = set(cfg.moe_layers)
        for idx in moe_set:
            if not (0 <= idx < cfg.n_layer):
                raise ValueError(f"moe layer index {idx} out of range [0, {cfg.n_layer})")
        self.tok_embed = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_embed = nn.Embedding(cfg.n_positions, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg, is_moe=(i in moe_set)) for i in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_eps)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # Tie head weights to token embeddings (standard GPT-2 trick).
        self.head.weight = self.tok_embed.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.initializer_range)

    def forward(
        self,
        input_ids: torch.Tensor,        # [B, T] int64
        targets:   torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Returns (logits, loss, aux_loss, z_loss).

        If `targets` is provided, `loss` is the cross-entropy LM loss.
        aux_loss and z_loss are summed across all MoE blocks.
        """
        B, T = input_ids.shape
        if T > self.cfg.n_positions:
            raise ValueError(f"sequence length {T} exceeds n_positions {self.cfg.n_positions}")
        pos = torch.arange(0, T, dtype=torch.long, device=input_ids.device)
        x = self.tok_embed(input_ids) + self.pos_embed(pos)
        x = self.drop(x)

        aux_total = torch.zeros((), dtype=x.dtype, device=x.device)
        z_total   = torch.zeros((), dtype=x.dtype, device=x.device)
        for block in self.blocks:
            x, aux, z = block(x)
            aux_total = aux_total + aux
            z_total   = z_total + z

        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
        return logits, loss, aux_total, z_total

    def num_parameters(self, exclude_embeddings: bool = True) -> int:
        total = 0
        for name, p in self.named_parameters():
            if exclude_embeddings and "embed" in name and "head" not in name:
                continue
            total += p.numel()
        return total
