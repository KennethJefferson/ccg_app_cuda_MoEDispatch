"""Dense-to-MoE upcycling utilities.

Given a trained dense GPT-2 model (or just a freshly-initialized one), this
clones the dense FFN weights into every expert of the matching MoEFFN module.
At init time all experts produce identical outputs; routing variance + gradient
updates break the symmetry over training.

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to upcycle a dense model into an MoE.md
"""
from __future__ import annotations

import torch
import torch.nn as nn

from moe_layer import MoEFFN
from model     import DenseMLP, GPT2MoE, GPT2Config


def upcycle_dense_mlp_to_moe(
    dense_mlp: DenseMLP,
    num_experts: int,
    top_k: int = 2,
    aux_loss_alpha: float = 0.01,
    z_loss_beta: float = 0.001,
    add_router_noise: float = 0.02,
    capacity_factor: float = 1.25,
) -> MoEFFN:
    """Clone a DenseMLP block's weights into all N experts of a fresh MoEFFN.

    Args:
        dense_mlp:         the source DenseMLP module to clone.
        num_experts:       number of experts in the target MoEFFN.
        top_k:             top-K routing setting for the new module.
        aux_loss_alpha:    load-balancing loss coefficient.
        z_loss_beta:       router z-loss coefficient.
        add_router_noise:  std-dev of normal noise added to the router projection
                           on top of its random init (extra symmetry breaker).
        capacity_factor:   per-expert routing capacity multiplier.

    Returns:
        A new MoEFFN with all experts initialized to the dense block's weights.
    """
    hidden     = dense_mlp.up.in_features
    ffn_hidden = dense_mlp.up.out_features

    moe = MoEFFN(
        hidden=hidden, ffn_hidden=ffn_hidden,
        num_experts=num_experts, top_k=top_k,
        aux_loss_alpha=aux_loss_alpha, z_loss_beta=z_loss_beta,
        capacity_factor=capacity_factor,
        dropout=getattr(dense_mlp.drop, "p", 0.0),
    )

    # nn.Linear stores W as [out_features, in_features], so for `up`
    # the matmul is `x @ W^T`. Our expert_up is stored transposed
    # ([hidden, ffn_hidden]) so that `chunk @ expert_up[e]` works directly.
    with torch.no_grad():
        for e in range(num_experts):
            moe.expert_up.data[e].copy_(dense_mlp.up.weight.t())            # [H, ffn_hidden]
            moe.expert_down.data[e].copy_(dense_mlp.down.weight.t())        # [ffn_hidden, H]
            moe.expert_up_bias.data[e].copy_(dense_mlp.up.bias)
            moe.expert_down_bias.data[e].copy_(dense_mlp.down.bias)
        # Add a small jolt of noise to the router (already random-init at this point).
        if add_router_noise > 0:
            moe.router_weight.data.add_(torch.randn_like(moe.router_weight.data) * add_router_noise)

    return moe


def upcycle_model_to_moe(
    dense_model: GPT2MoE,
    new_cfg: GPT2Config,
) -> GPT2MoE:
    """Take a trained dense GPT2MoE (with `moe_layers=()`) and produce a new model
    with the layers listed in `new_cfg.moe_layers` upcycled to MoE.

    Layers not in `new_cfg.moe_layers` are deep-copied as-is.

    Use this when you have a checkpoint from dense training and want to warm-start
    the MoE phase. The router gets a small random init; experts start as clones.
    """
    if dense_model.cfg.n_embd != new_cfg.n_embd or dense_model.cfg.ffn_hidden != new_cfg.ffn_hidden:
        raise ValueError("dense_model and new_cfg must agree on n_embd and ffn_hidden")

    new_model = GPT2MoE(new_cfg)
    # Copy non-block params: embeddings + final LN + tied head.
    new_model.tok_embed.weight.data.copy_(dense_model.tok_embed.weight.data)
    new_model.pos_embed.weight.data.copy_(dense_model.pos_embed.weight.data)
    new_model.ln_f.load_state_dict(dense_model.ln_f.state_dict())
    # Block-by-block.
    moe_set = set(new_cfg.moe_layers)
    for i, (src_blk, dst_blk) in enumerate(zip(dense_model.blocks, new_model.blocks)):
        # Always copy attention + layernorms.
        dst_blk.ln1.load_state_dict(src_blk.ln1.state_dict())
        dst_blk.ln2.load_state_dict(src_blk.ln2.state_dict())
        dst_blk.attn.load_state_dict(src_blk.attn.state_dict())
        if i in moe_set:
            # Upcycle the source's dense MLP into the dst's MoEFFN.
            if not isinstance(src_blk.mlp, DenseMLP):
                raise ValueError(f"layer {i}: source block is already MoE — can't upcycle")
            new_moe = upcycle_dense_mlp_to_moe(
                src_blk.mlp,
                num_experts=new_cfg.num_experts,
                top_k=new_cfg.top_k,
                aux_loss_alpha=new_cfg.aux_loss_alpha,
                z_loss_beta=new_cfg.z_loss_beta,
                capacity_factor=new_cfg.capacity_factor,
            )
            dst_blk.mlp = new_moe
        else:
            dst_blk.mlp.load_state_dict(src_blk.mlp.state_dict())
    return new_model
