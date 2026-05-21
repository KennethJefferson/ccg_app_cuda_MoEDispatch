# Architecture — moe-dispatch-kernels

A 4-expert Mixture-of-Experts substitution for GPT-2 124M's FFN block, with two custom Triton kernels at the heart: **dispatch** (token-to-expert permute) and **combine** (inverse permute + weighted sum). Plus a softmax router, load-balancing aux loss, router z-loss, and dense→MoE upcycling.

Targets the NVIDIA T1200 (Turing TU117, sm_75, 4 GB) — single GPU, no expert parallelism, no Tensor Cores.

## 1. The 5 subsystems

```
              ┌─────────────────────────────────────────────────────┐
              │                  GPT-2 124M Model                   │
              │  (Embedding → 12× transformer Block → LN → LM head) │
              └───────────────────────┬─────────────────────────────┘
                                      │ (for selected layers)
                  ┌───────────────────┴──────────────────┐
                  │             MoEFFN module             │
                  │  ┌─────────────────────────────────┐  │
                  │  │  1. Router (softmax + top-K)    │  │
                  │  └────────────┬────────────────────┘  │
                  │               │ topk_idx, topk_gates  │
                  │  ┌────────────┴────────────────────┐  │
                  │  │  2. Dispatch (Triton kernel)    │  │
                  │  │     permute by expert id        │  │
                  │  └────────────┬────────────────────┘  │
                  │               │ permuted [T*K, H]     │
                  │  ┌────────────┴────────────────────┐  │
                  │  │  3. Per-expert FFN (batched)    │  │
                  │  │     up → GELU → down per expert │  │
                  │  └────────────┬────────────────────┘  │
                  │               │ expert_out [T*K, H]   │
                  │  ┌────────────┴────────────────────┐  │
                  │  │  4. Combine (Triton kernel)     │  │
                  │  │     inverse permute + gate sum  │  │
                  │  └────────────┬────────────────────┘  │
                  │               │ out [B, T, H]         │
                  │  ┌────────────┴────────────────────┐  │
                  │  │  5. Aux + z-loss accumulation   │  │
                  │  │     fed back to model.loss      │  │
                  │  └─────────────────────────────────┘  │
                  └───────────────────────────────────────┘
```

## 2. The Triton dispatch kernel — three phases

Phase 1 — **count + slot assignment** (Triton):

```
@triton.jit _count_and_slot_kernel:
  for each (token, k) in block:
    expert = topk_idx[token, k]
    slot   = atomic_add(expert_count[expert], 1)
    local_slot[token, k] = slot
```

Phase 2 — **prefix sum on host** (4 elements, trivial):

```python
expert_offset = torch.zeros_like(expert_count)
expert_offset[1:] = torch.cumsum(expert_count[:-1], dim=0)
```

Phase 3 — **vectorized permute** (Triton, autotuned `BLOCK_HIDDEN`):

```
@triton.jit _permute_kernel:
  for each (token, k) in block:
    dst = expert_offset[expert_id] + local_slot[token, k]
    permuted[dst, :H] = x[token, :H]    # vectorized BLOCK_HIDDEN-wide store
    inv_idx[token, k] = dst
```

The host-side prefix sum is the only synchronization point — Triton's lack of cross-block barriers makes this the cleanest layout. The 4-element scan is cheap; we'd have a different architecture (segmented scan kernel) at 64+ experts.

## 3. The combine kernel

One Triton program per token. Loops over K and over H tiles of size BLOCK_HIDDEN. Accumulates in fp32, casts back to the dtype of `permuted` for the final store.

```
@triton.jit _combine_kernel:
  for each token in grid:
    for h_start in range(0, H, BLOCK_HIDDEN):
      acc = zeros([BLOCK_HIDDEN], fp32)
      for k in range(K):
        src_row = inv_idx[token, k]
        gate    = topk_gates[token, k]
        vals    = permuted_out[src_row, h_start:h_start+BLOCK_HIDDEN]
        acc    += gate * vals.fp32()
      out[token, h_start:h_start+BLOCK_HIDDEN] = acc.cast(out_dtype)
```

## 4. Router math

The router projects each token into expert-logit space:

```
logits = x @ W_router          # [T, E]   computed in fp32
z      = logsumexp(logits)     # [T]      for z-loss
gates  = softmax(logits)       # [T, E]
topk_gates, topk_idx = gates.topk(K)
topk_gates ← topk_gates / topk_gates.sum(-1, keepdim=True)
```

Two auxiliary losses are added to the model loss:

```
P_e = mean over tokens of gates[:, e]     # router probability per expert
f_e = fraction of tokens with top1 == e   # actual routed fraction per expert
aux_loss = alpha * num_experts * sum_e(P_e * f_e)     # Switch / GShard
z_loss   = beta  * mean_t(z_t ** 2)                   # DeepSeek-MoE stability
```

With ideal balance `P_e = f_e = 1/E`, `aux_loss = alpha`. Larger values indicate routing imbalance.

## 5. Dense → MoE upcycling

```python
def upcycle_dense_mlp_to_moe(dense, num_experts, top_k):
    moe = MoEFFN(hidden, ffn_hidden, num_experts, top_k)
    for e in range(num_experts):
        moe.expert_up.data[e]   = dense.up.weight.t()       # clone
        moe.expert_down.data[e] = dense.down.weight.t()     # clone
    # Add small noise to router for symmetry breaking
    moe.router_weight.data += torch.randn_like(moe.router_weight.data) * 0.02
    return moe
```

At init, all experts are clones of the dense block — outputs are identical, only the router projection differs. Training breaks the symmetry: routing variance leads to slightly different gradient updates per expert, which compound over steps.

## 6. Hardware budget walk-through (T1200, 4 GB)

| Component | fp16 size | Cumulative |
|---|---|---|
| GPT-2 124M weights (12 layers, dense) | 248 MB | 248 MB |
| 1 MoE layer × 4 experts (last only) | +21 MB (3× the dense MLP at 7 MB) | 269 MB |
| AdamW fp32 master + 2 moments | 3× params = 744 MB | 1013 MB |
| Activations (B=4, T=1024, fp16) | ~800 MB | 1813 MB |
| Triton compile cache + Torch arena | ~300 MB | 2113 MB |
| **Headroom**                                | ~1900 MB | (well within 4 GB) |

Substituting all 12 layers with MoE pushes the activation footprint over the budget. Default config only substitutes the last layer.

## 7. File map

```
moe-dispatch-kernels/
├── README.md                               (synth)
├── ARCHITECTURE.md                         (this file)
├── ROUTING_MATH.md                         router math + aux loss derivation
├── index.html                              interactive routing visualizer
├── expert_load.html                        live load-balancing chart (replay of CSV)
├── lead/
│   ├── DESIGN.md                           17 KB design spec
│   └── file-plan.md                        worker file map
├── worker-kernels/
│   ├── router.py                           top-K softmax router
│   ├── dispatch.py                         Triton dispatch (count + permute)
│   └── combine.py                          Triton combine (inverse permute + weighted sum)
├── worker-host/
│   ├── moe_layer.py                        MoEFFN nn.Module
│   ├── model.py                            GPT-2 124M + MoE substitution
│   ├── upcycle.py                          dense → MoEFFN cloner
│   ├── trainer.py                          AMP training loop
│   ├── data_prep.py                        WikiText-103 → flat .bin
│   ├── cli.py                              argparse: train / eval / route-trace / info
│   ├── setup.py                            setuptools (Python-only; Triton JIT)
│   └── requirements.txt                    torch + triton + transformers + datasets
├── worker-bench/
│   ├── bench_dispatch.py                   Triton kernel microbench
│   ├── bench_load_balance.py               training-time load-balance logger
│   ├── parity_dense_vs_moe.py              MoE↔dense sanity (1 expert, top_k=1)
│   └── results.md                          measurement ledger
├── validator/
│   ├── scorecard.json
│   └── critique.md
└── synth/
    └── decision.json
```

## 8. Vault citations

- `Karpathy.Dev.MachineLearning/knowledge/skills/How to implement top-K MoE routing.md`
- `Karpathy.Dev.MachineLearning/knowledge/skills/How to add a load balancing loss to MoE training.md`
- `Karpathy.Dev.MachineLearning/knowledge/skills/How to upcycle a dense model into an MoE.md`
- `Karpathy.Dev.MachineLearning/knowledge/skills/How to write a Triton elementwise kernel.md`
- `Karpathy.Dev.MachineLearning/knowledge/skills/How to compute grid size for a 1D Triton kernel.md`
- `Karpathy.Dev.MachineLearning/knowledge/frameworks/DeepSpeed.md`
- `Karpathy.Dev.MachineLearning/30_Resources/Courses/Stanford-CS336-Language-Modeling-from-Scratch/04-cs336-lec-04-mixture-of-experts.md`
