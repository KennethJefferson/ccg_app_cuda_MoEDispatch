"""Triton dispatch kernel for MoE token-to-expert permutation.

Given a [T, H] token batch and [T, K] top-K expert indices, produces a
[T*K, H] permuted view where rows for expert `e` are contiguous, plus an
inverse-index array used by the combine kernel.

Two-phase implementation:
  Phase 1 (Triton kernel):   per-(token, k) atomic increment on expert_count;
                              writes `local_slot[token, k]` for each pair.
  Phase 2 (Python host):      cumulative sum on expert_count -> expert_offset.
                              Cheap: O(num_experts) which is 4.
  Phase 3 (Triton kernel):   each (token, k) computes
                              `dst = expert_offset[expert] + local_slot[token, k]`
                              and writes the H-dim token vector to permuted[dst, :].

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to write a Triton elementwise kernel.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to compute grid size for a 1D Triton kernel.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/40_Concepts/CUDA enables heterogeneous computing by offloading parallel work to GPUs.md
"""
from __future__ import annotations
from dataclasses import dataclass
import math

import torch
import triton
import triton.language as tl


@dataclass
class DispatchOutput:
    permuted:       torch.Tensor  # [accepted_pairs, H] permuted tokens
    inv_idx:        torch.Tensor  # [T, K]    inverse permutation: row in `permuted` for (token, k)
    expert_count:   torch.Tensor  # [E]       number of (token, k) pairs landing on each expert
    expert_offset:  torch.Tensor  # [E]       starting row in `permuted` for each expert
    dropped_count:  torch.Tensor  # scalar    number of pairs dropped by capacity
    capacity:       int           # per-expert accepted pair cap


# ---------------------------------------------------------------------------
# Phase 1: count + assign local slots
# ---------------------------------------------------------------------------

@triton.jit
def _count_and_slot_kernel(
    topk_idx_ptr,        # [T, K] int32
    expert_count_ptr,    # [E]    int32, output (atomic-incremented)
    local_slot_ptr,      # [T, K] int32, output (each thread writes its slot)
    T, K, capacity,
    BLOCK_PAIRS: tl.constexpr,
):
    """One Triton program processes BLOCK_PAIRS (token, k) pairs.

    For each (token, k) pair:
      slot = atomic_add(expert_count[expert_id], 1)
      local_slot[token, k] = slot
    """
    pid = tl.program_id(0)
    pair_offs = pid * BLOCK_PAIRS + tl.arange(0, BLOCK_PAIRS)
    mask = pair_offs < (T * K)

    # Load the expert id for each (token, k) pair.
    expert_id = tl.load(topk_idx_ptr + pair_offs, mask=mask, other=0)
    # Atomically claim a slot within that expert's contiguous region.
    # Note: `tl.atomic_add` returns the OLD value, which is exactly our slot.
    slots = tl.atomic_add(expert_count_ptr + expert_id, 1, mask=mask)
    local_slot = tl.where(slots < capacity, slots, -1)
    tl.store(local_slot_ptr + pair_offs, local_slot, mask=mask)


# ---------------------------------------------------------------------------
# Phase 3: permute tokens into their expert-grouped row
# ---------------------------------------------------------------------------

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_HIDDEN":  64}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_HIDDEN": 128}, num_warps=4, num_stages=2),
    ],
    key=["H"],
)
@triton.jit
def _permute_kernel(
    x_ptr,               # [T, H]  source tokens
    topk_idx_ptr,        # [T, K] int32
    local_slot_ptr,      # [T, K] int32
    expert_offset_ptr,   # [E]    int32
    permuted_ptr,        # [T*K, H] dest
    inv_idx_ptr,         # [T, K]  int32, output
    T, K, H,
    BLOCK_HIDDEN: tl.constexpr,
):
    """One Triton program per ((token, k), hidden tile)."""
    pair_pid = tl.program_id(0)
    h_pid = tl.program_id(1)
    token_id = pair_pid // K
    k_id     = pair_pid %  K
    if token_id >= T:
        return

    pair_offs = token_id * K + k_id
    expert_id = tl.load(topk_idx_ptr + pair_offs)
    slot      = tl.load(local_slot_ptr + pair_offs)
    accepted  = slot >= 0
    offset    = tl.load(expert_offset_ptr + expert_id)
    dst_row   = offset + slot
    safe_dst_row = tl.where(accepted, dst_row, 0)
    tl.store(inv_idx_ptr + pair_offs, tl.where(accepted, dst_row, -1))

    h = h_pid * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
    mask = (h < H) & accepted
    vals = tl.load(x_ptr + token_id * H + h, mask=mask, other=0.0)
    tl.store(permuted_ptr + safe_dst_row * H + h, vals, mask=mask)


def _capacity_for(total_pairs: int, num_experts: int, capacity_factor: float) -> int:
    if capacity_factor <= 0:
        raise ValueError(f"capacity_factor must be > 0, got {capacity_factor}")
    return max(1, math.ceil(capacity_factor * total_pairs / num_experts))


def dispatch(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    num_experts: int | None = None,
    capacity_factor: float = 1.25,
) -> DispatchOutput:
    """Permute tokens so all rows for a given expert are contiguous.

    Args:
        x_flat:   [T, H] flattened token batch (any floating dtype)
        topk_idx: [T, K] int32 expert indices per (token, k_position)
        num_experts: total expert count. Pass explicitly when some experts may receive 0 tokens.
        capacity_factor: Switch-style per-expert capacity multiplier.

    Returns:
        DispatchOutput with permuted tokens + inverse index + counts + offsets.
    """
    assert x_flat.dim() == 2, f"expected 2-D x_flat, got {x_flat.shape}"
    assert topk_idx.dim() == 2, f"expected 2-D topk_idx, got {topk_idx.shape}"
    T, H = x_flat.shape
    T2, K = topk_idx.shape
    assert T == T2, f"token count mismatch: x has {T}, topk_idx has {T2}"
    assert topk_idx.dtype == torch.int32, f"topk_idx must be int32, got {topk_idx.dtype}"

    if num_experts is None:
        num_experts = int(topk_idx.max().item()) + 1
    if num_experts < 1:
        raise ValueError(f"num_experts must be >= 1, got {num_experts}")
    if topk_idx.numel() > 0:
        min_idx = int(topk_idx.min().item())
        max_idx = int(topk_idx.max().item())
        if min_idx < 0 or max_idx >= num_experts:
            raise ValueError(f"topk_idx values must be in [0, {num_experts}), got [{min_idx}, {max_idx}]")

    device = x_flat.device
    raw_expert_count = torch.zeros(num_experts, dtype=torch.int32, device=device)
    local_slot    = torch.empty(T * K,        dtype=torch.int32, device=device)
    capacity = _capacity_for(T * K, num_experts, capacity_factor)

    # Phase 1: count and slot assignment.
    BLOCK_PAIRS = 256
    grid_count = ((T * K + BLOCK_PAIRS - 1) // BLOCK_PAIRS,)
    _count_and_slot_kernel[grid_count](
        topk_idx, raw_expert_count, local_slot,
        T, K, capacity, BLOCK_PAIRS=BLOCK_PAIRS,
    )

    # Phase 2: prefix sum on the host (num_experts is tiny — 4).
    expert_count = torch.minimum(raw_expert_count, torch.full_like(raw_expert_count, capacity))
    dropped_count = (raw_expert_count - expert_count).sum()
    expert_offset = torch.zeros_like(expert_count)
    expert_offset[1:] = torch.cumsum(expert_count[:-1], dim=0)

    # Phase 3: permute.
    accepted_pairs = int(expert_count.sum().item())
    permuted = torch.empty(accepted_pairs, H, dtype=x_flat.dtype, device=device)
    inv_idx  = torch.empty(T, K,       dtype=torch.int32, device=device)
    grid_perm = (T * K, triton.cdiv(H, 64))
    _permute_kernel[grid_perm](
        x_flat, topk_idx, local_slot, expert_offset,
        permuted, inv_idx,
        T, K, H,
    )

    return DispatchOutput(
        permuted=permuted,
        inv_idx=inv_idx,
        expert_count=expert_count,
        expert_offset=expert_offset,
        dropped_count=dropped_count,
        capacity=capacity,
    )
