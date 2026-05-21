"""Top-K softmax router for MoE.

Computes per-token expert routing decisions, gates, top-K selection, and the two
auxiliary losses (load-balancing and z-loss).

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to implement top-K MoE routing.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to add a load balancing loss to MoE training.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/30_Resources/Courses/Stanford-CS336-Language-Modeling-from-Scratch/04-cs336-lec-04-mixture-of-experts.md
"""
from __future__ import annotations
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class RouterOutput:
    """All tensors returned from a routing step.

    Shape conventions: T = total tokens, E = num_experts, K = top_k.
    """
    gates:       torch.Tensor  # [T, E]   full fp32 softmax probabilities
    topk_gates:  torch.Tensor  # [T, K]   selected and renormalized fp32 gate values
    topk_idx:    torch.Tensor  # [T, K]   selected expert indices (int32)
    aux_loss:    torch.Tensor  # scalar   load-balancing auxiliary loss
    z_loss:      torch.Tensor  # scalar   router z-loss


def route(
    router_weight: torch.Tensor,   # [hidden, num_experts]
    x_flat:        torch.Tensor,   # [T, hidden]
    top_k:         int,
    aux_loss_alpha: float = 0.01,
    z_loss_beta:    float = 0.001,
    renormalize_topk: bool = True,
) -> RouterOutput:
    """Compute the routing decision and auxiliary losses.

    Args:
        router_weight: learnable router projection, shape [hidden, num_experts].
        x_flat:        flattened token batch, shape [T, hidden].
        top_k:         number of experts each token gets routed to (1 = Switch, 2 = Mixtral).
        aux_loss_alpha: coefficient on the load-balancing loss.
        z_loss_beta:    coefficient on the router z-loss (numerical stability).
        renormalize_topk: if True, divide topk_gates by their sum so each token's K
                          accepted gates sum to 1. Standard Mixtral behavior.

    Returns:
        RouterOutput with the routing tensors and two scalar losses.
    """
    assert x_flat.dim() == 2, f"expected 2-D x_flat, got {x_flat.shape}"
    T, hidden = x_flat.shape
    num_experts = router_weight.shape[1]
    assert 1 <= top_k <= num_experts, f"top_k={top_k} not in [1, {num_experts}]"

    # Logits are computed in fp32 for numerical stability regardless of input dtype.
    # The router projection is small (hidden × num_experts) so the cost is negligible.
    logits = x_flat.float() @ router_weight.float()    # [T, E]

    # Router z-loss: penalize the logsumexp magnitude to keep logits stable.
    # See DeepSeek-MoE paper, also used in ST-MoE.
    z = torch.logsumexp(logits, dim=-1)                # [T]
    z_loss = z_loss_beta * (z ** 2).mean()

    # Softmax probabilities (kept in fp32 for the aux loss computation).
    gates_fp32 = logits.softmax(dim=-1)                # [T, E]

    # Top-K selection.
    topk_gates_fp32, topk_idx = gates_fp32.topk(top_k, dim=-1)  # both [T, K]
    if renormalize_topk:
        topk_gates_fp32 = topk_gates_fp32 / topk_gates_fp32.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # Load-balancing auxiliary loss (Switch / GShard formulation).
    # P_e = mean over tokens of softmax probability for expert e.
    # f_e = fraction of tokens routed to expert e (using top-1 selection).
    # aux_loss = alpha * num_experts * sum_e(P_e * f_e)
    # Ideal: P_e = f_e = 1/E → aux_loss = alpha.
    P = gates_fp32.mean(dim=0)                                     # [E]
    top1_idx = topk_idx[:, 0]                                      # [T]
    f = torch.zeros(num_experts, dtype=torch.float32, device=x_flat.device)
    f.scatter_add_(0, top1_idx, torch.ones_like(top1_idx, dtype=torch.float32))
    f = f / float(T)
    aux_loss = aux_loss_alpha * float(num_experts) * (P * f).sum()

    return RouterOutput(
        gates       = gates_fp32,
        topk_gates  = topk_gates_fp32,
        topk_idx    = topk_idx.to(torch.int32),
        aux_loss    = aux_loss,
        z_loss      = z_loss,
    )
