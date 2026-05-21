"""MoEFFN — the drop-in MoE replacement for a dense FFN block.

Wires router + dispatch + per-expert FFN + combine into a single nn.Module
that can substitute GPT-2's `mlp` block.

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/30_Resources/Courses/Stanford-CS336-Language-Modeling-from-Scratch/04-cs336-lec-04-mixture-of-experts.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/frameworks/DeepSpeed.md
"""
from __future__ import annotations
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
from pathlib import Path

# Allow importing the worker-kernels modules without a setup.py install.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str((_HERE.parent / "worker-kernels").resolve()))

from router   import route, RouterOutput          # noqa: E402
from dispatch import dispatch, DispatchOutput     # noqa: E402
from combine  import combine                      # noqa: E402


@dataclass
class MoEStats:
    """Per-step routing statistics emitted for logging / load-balance bench."""
    aux_loss:      torch.Tensor    # scalar (detached float)
    z_loss:        torch.Tensor    # scalar (detached float)
    expert_counts: torch.Tensor    # [num_experts] int — how many (token, k) pairs went to each
    routed_tokens: int             # total number of (token, k) pairs
    dropped_tokens: torch.Tensor    # scalar int — pairs dropped by expert capacity
    expert_capacity: int            # per-expert accepted pair cap


class MoEFFN(nn.Module):
    """MoE replacement for a dense FFN block.

    Each expert is a standard hidden -> ffn_hidden -> hidden GELU MLP.
    Per-step, every token gets routed to top_k experts; outputs are weighted
    by the router's softmax gates and summed.

    Args:
        hidden:           model hidden dim (e.g. 768 for GPT-2 124M)
        ffn_hidden:       expert hidden dim (e.g. 3072 for GPT-2)
        num_experts:      total expert count (default 4)
        top_k:            experts per token (1=Switch, 2=Mixtral default)
        aux_loss_alpha:   coefficient on load-balancing loss
        z_loss_beta:      coefficient on router z-loss
        activation:       activation function (default GELU; SwiGLU available via "swiglu")
        dropout:          per-expert dropout probability
        capacity_factor:  per-expert routing capacity multiplier
    """

    def __init__(
        self,
        hidden: int,
        ffn_hidden: int,
        num_experts: int = 4,
        top_k: int = 2,
        aux_loss_alpha: float = 0.01,
        z_loss_beta: float = 0.001,
        activation: str = "gelu",
        dropout: float = 0.0,
        capacity_factor: float = 1.25,
    ):
        super().__init__()
        if num_experts < 1: raise ValueError(f"num_experts must be >= 1, got {num_experts}")
        if top_k < 1 or top_k > num_experts:
            raise ValueError(f"top_k={top_k} out of range for num_experts={num_experts}")
        if activation not in ("gelu", "swiglu"):
            raise ValueError(f"unsupported activation {activation!r}")

        self.hidden          = hidden
        self.ffn_hidden      = ffn_hidden
        self.num_experts     = num_experts
        self.top_k           = top_k
        self.aux_loss_alpha  = aux_loss_alpha
        self.z_loss_beta     = z_loss_beta
        self.activation      = activation
        self.dropout         = dropout
        self.capacity_factor = capacity_factor

        # Router projection: [hidden, num_experts]. No bias (Switch convention).
        self.router_weight = nn.Parameter(torch.empty(hidden, num_experts))

        # Per-expert FFN weights packed as batched tensors.
        # up:   [num_experts, hidden,     ffn_hidden]
        # down: [num_experts, ffn_hidden, hidden]
        # For SwiGLU we also need a gate projection at the same shape as `up`.
        self.expert_up   = nn.Parameter(torch.empty(num_experts, hidden,     ffn_hidden))
        self.expert_down = nn.Parameter(torch.empty(num_experts, ffn_hidden, hidden))
        self.expert_up_bias = nn.Parameter(torch.empty(num_experts, ffn_hidden))
        self.expert_down_bias = nn.Parameter(torch.empty(num_experts, hidden))
        if activation == "swiglu":
            self.expert_gate = nn.Parameter(torch.empty(num_experts, hidden, ffn_hidden))
            self.expert_gate_bias = nn.Parameter(torch.empty(num_experts, ffn_hidden))
        else:
            self.register_parameter("expert_gate", None)
            self.register_parameter("expert_gate_bias", None)

        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.reset_parameters()

        # State for diagnostics (not used in forward — set by `stats` property).
        self._last_stats: MoEStats | None = None

    def reset_parameters(self) -> None:
        nn.init.normal_(self.router_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.expert_up,     mean=0.0, std=0.02)
        nn.init.normal_(self.expert_down,   mean=0.0, std=0.02)
        nn.init.zeros_(self.expert_up_bias)
        nn.init.zeros_(self.expert_down_bias)
        if self.expert_gate is not None:
            nn.init.normal_(self.expert_gate, mean=0.0, std=0.02)
            nn.init.zeros_(self.expert_gate_bias)

    @property
    def stats(self) -> MoEStats | None:
        """Last forward's stats, for benchmark logging."""
        return self._last_stats

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Args:
            x: [B, T, H] activations.

        Returns:
            (output, aux_loss, z_loss).
            output has the same shape as x.
            aux_loss + z_loss are scalar tensors to be added to the model loss.
        """
        if x.dim() != 3:
            raise ValueError(f"expected 3-D x [B, T, H], got {x.shape}")
        B, T, H = x.shape
        assert H == self.hidden, f"hidden mismatch: x has {H}, layer expects {self.hidden}"
        x_flat = x.reshape(B * T, H)

        # 1. Route
        ro: RouterOutput = route(
            self.router_weight, x_flat, self.top_k,
            aux_loss_alpha=self.aux_loss_alpha,
            z_loss_beta=self.z_loss_beta,
        )

        # 2. Dispatch — permute tokens so all rows going to expert e are contiguous.
        do: DispatchOutput = dispatch(
            x_flat,
            ro.topk_idx,
            num_experts=self.num_experts,
            capacity_factor=self.capacity_factor,
        )

        # 3. Per-expert FFN — block-diagonal matmul.
        #    permuted [T*K, H] is split into chunks per expert; each chunk is processed
        #    by that expert's up + activation + down + dropout.
        expert_out = self._expert_forward(do.permuted, do.expert_count, do.expert_offset)

        # 4. Combine — inverse-permute and weighted-sum back to [T, H].
        out_flat = combine(expert_out, do.inv_idx, ro.topk_gates)

        out = out_flat.reshape(B, T, H)

        # Stash stats for the bench harness.
        self._last_stats = MoEStats(
            aux_loss      = ro.aux_loss.detach(),
            z_loss        = ro.z_loss.detach(),
            expert_counts = do.expert_count.detach(),
            routed_tokens = B * T * self.top_k,
            dropped_tokens = do.dropped_count.detach(),
            expert_capacity = do.capacity,
        )

        return out, ro.aux_loss, ro.z_loss

    def _expert_forward(
        self,
        permuted:      torch.Tensor,   # [T*K, H]
        expert_count:  torch.Tensor,   # [E] int32
        expert_offset: torch.Tensor,   # [E] int32
    ) -> torch.Tensor:
        """Run each expert's FFN on its contiguous chunk of `permuted`.

        Implementation: simple per-expert loop with slicing. For small num_experts
        (4) this is faster than batched matmul because the per-expert shapes vary.
        For larger N a batched bmm with padding would be the right call.
        """
        T_K, H = permuted.shape
        out = torch.empty_like(permuted)
        for e in range(self.num_experts):
            cnt = int(expert_count[e].item())
            if cnt == 0:
                continue
            ofs = int(expert_offset[e].item())
            chunk = permuted[ofs:ofs+cnt]                                    # [cnt, H]
            up = (chunk @ self.expert_up[e]) + self.expert_up_bias[e]        # [cnt, ffn_hidden]
            if self.activation == "swiglu":
                gate = (chunk @ self.expert_gate[e]) + self.expert_gate_bias[e]  # [cnt, ffn_hidden]
                act = F.silu(gate) * up
            else:
                act = F.gelu(up, approximate="tanh")
            down = (act @ self.expert_down[e]) + self.expert_down_bias[e]    # [cnt, H]
            out[ofs:ofs+cnt] = self.drop(down)
        return out
