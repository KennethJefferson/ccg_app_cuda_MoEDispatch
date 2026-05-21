"""Triton combine kernel for MoE — inverse permute + weighted sum.

After the per-expert FFN computes outputs on the permuted tokens, this kernel
gathers each token's K expert outputs back together using the inverse index,
weighted by the router's top-K gates.

Algorithm:
    for each token t:
        out[t, :] = sum_k topk_gates[t, k] * permuted_out[inv_idx[t, k], :]

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to write a Triton elementwise kernel.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to compute grid size for a 1D Triton kernel.md
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_HIDDEN":  64}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_HIDDEN": 128}, num_warps=4, num_stages=2),
    ],
    key=["H", "K"],
)
@triton.jit
def _combine_kernel(
    permuted_out_ptr,    # [T*K, H]  per-expert FFN outputs in permuted order
    inv_idx_ptr,         # [T, K]    int32, row in permuted_out for (token, k)
    topk_gates_ptr,      # [T, K]    gate weights, fp32 from router
    out_ptr,             # [T, H]    output
    T, K: tl.constexpr, H,
    BLOCK_HIDDEN: tl.constexpr,
):
    """One Triton program per (token, hidden tile). Loops over K."""
    token_id = tl.program_id(0)
    h_pid = tl.program_id(1)
    if token_id >= T:
        return

    h_offs = h_pid * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
    mask_h = h_offs < H
    # Accumulator in fp32 even if inputs are fp16.
    acc = tl.zeros((BLOCK_HIDDEN,), dtype=tl.float32)
    for k in range(K):
        pair_idx = token_id * K + k
        src_row = tl.load(inv_idx_ptr + pair_idx)
        active = src_row >= 0
        safe_src_row = tl.where(active, src_row, 0)
        gate    = tl.load(topk_gates_ptr + pair_idx).to(tl.float32)
        vals    = tl.load(permuted_out_ptr + safe_src_row * H + h_offs, mask=mask_h & active, other=0.0).to(tl.float32)
        acc    += gate * vals
    tl.store(out_ptr + token_id * H + h_offs, acc, mask=mask_h)


def combine(
    permuted_out: torch.Tensor,   # [T*K, H]
    inv_idx:      torch.Tensor,   # [T, K] int32
    topk_gates:   torch.Tensor,   # [T, K]
) -> torch.Tensor:
    """Inverse-permute and weighted-sum the per-expert outputs back to per-token outputs.

    Returns: [T, H] tensor with the same dtype as `permuted_out`.
    """
    assert permuted_out.dim() == 2, f"expected 2-D permuted_out, got {permuted_out.shape}"
    assert inv_idx.dim() == 2 and inv_idx.dtype == torch.int32, "inv_idx must be 2-D int32"
    assert topk_gates.dim() == 2, f"expected 2-D topk_gates, got {topk_gates.shape}"
    T, K = inv_idx.shape
    H = permuted_out.shape[1]
    assert permuted_out.shape[0] <= T * K, \
        f"permuted_out rows ({permuted_out.shape[0]}) must be <= T*K ({T*K})"
    assert topk_gates.shape == (T, K), f"topk_gates shape mismatch {topk_gates.shape} vs ({T},{K})"

    out = torch.empty(T, H, dtype=permuted_out.dtype, device=permuted_out.device)
    grid = (T, triton.cdiv(H, 64))
    _combine_kernel[grid](
        permuted_out, inv_idx, topk_gates, out,
        T, K, H,
    )
    return out
