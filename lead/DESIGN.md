# moe-dispatch-kernels — Lead Design

Project: `moe-dispatch-kernels`
Solutions root: `C:/New Folder/CODE/__solutions/moe-dispatch-kernels/`
Target hardware: NVIDIA T1200 Laptop GPU, 4 GB, Turing TU117, compute capability sm_75.
Test posture: `manual_validation_only`.

## 1. Scope and Non-Negotiables

This project implements a Mixture-of-Experts (MoE) training stack on top of a GPT-2 124M dense baseline. The core technical work lives in two Triton kernels — **dispatch** (token-to-expert routing + permute) and **combine** (inverse permute + weighted sum) — plus the supporting Python infrastructure (router, MoE-FFN layer, dense→MoE upcycling, training loop, benchmark harness).

**In scope:**
- 4-expert MoE substituting the dense FFN block of GPT-2 124M (1 of the 12 layers — config-driven so the user can opt all layers)
- Top-1 (Switch Transformer) and top-2 (Mixtral-style) routing
- Triton fused dispatch + combine kernels with autotune over `BLOCK_TOKENS` / `BLOCK_HIDDEN` / `num_warps`
- Load-balancing auxiliary loss (Switch + GShard formulation)
- Router z-loss (DeepSeek-MoE numerical stability regulariser)
- Expert upcycling: clone the dense FFN's weights into N experts at init time
- WikiText-103 sample (100 K tokens) tokenized to flat `.bin` for the training loop
- fp16 autocast + AMP training; fp32 accumulators inside Triton kernels

**Out of scope:**
- Expert parallelism across multiple GPUs (no all-to-all on a single device)
- Switch transformer scale (64+ experts)
- DeepSpeed-MoE integration
- ZeRO sharding (the project is single-device)
- Bigger base models (GPT-2 medium/large won't fit 4 GB with MoE)

## 2. Vault Sources Used

Primary derivation and implementation guidance comes from these exact vault concept files:

- `E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to implement top-K MoE routing.md`
- `E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to add a load balancing loss to MoE training.md`
- `E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to upcycle a dense model into an MoE.md`
- `E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to write a Triton elementwise kernel.md`
- `E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/skills/How to compute grid size for a 1D Triton kernel.md`
- `E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/frameworks/DeepSpeed.md`
- `E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/30_Resources/Courses/Stanford-CS336-Language-Modeling-from-Scratch/04-cs336-lec-04-mixture-of-experts.md`

## 3. Hardware Constraint Analysis (T1200 sm_75)

| Resource | Budget | Implications |
|---|---|---|
| VRAM | 4 GB | GPT-2 124M fp16 weights = 248 MB. 4 experts × FFN (4 × 768 × 3072 × 2 B) = 73 MB. Activations + optimizer state must fit in the remaining ~3.5 GB. AdamW fp32 master = 496 MB. Headroom for activations: ~3 GB → ample for batch=4 seq=1024 fp16. |
| Registers | 64 KB / SM | Triton autotune must keep register pressure under control. `BLOCK_TOKENS=64`, `BLOCK_HIDDEN=128` is the default; larger blocks spill registers on sm_75. |
| Shared memory | 64 KB / SM | Dispatch kernel uses ~24 KB smem for the token-expert assignment cache + per-expert offset array. Stays well under budget. |
| Tensor Cores | None (TU117) | All Triton kernels stay on the SIMT path; no `tl.dot` for the routing math (routing is `[hidden] @ [hidden, num_experts]` which is small enough to fit in registers without TC). |
| `cp.async` | Not available (sm_80+) | Dispatch kernel uses plain `tl.load`. No multi-stage prefetch. |

## 4. Algorithm — Routing

Each token gets routed to top-K experts via a softmax over a router projection.

```
# router.py — pseudocode
logits = x @ W_router    # [tokens, num_experts]
gates  = softmax(logits, dim=-1)
topk_gates, topk_indices = gates.topk(k, dim=-1)
# Optional: renormalize so sum of accepted gates == 1
topk_gates = topk_gates / topk_gates.sum(-1, keepdim=True)
```

The router weights `W_router ∈ R^{hidden × num_experts}` are trained jointly with the experts. The total parameter overhead is tiny (`768 × 4 = 3072` params).

## 5. Algorithm — Dispatch (Triton Kernel)

Given `tokens [T, H]` and `topk_indices [T, K]`, the dispatch kernel:

1. Computes per-expert token counts (atomic add to a counter array)
2. Computes per-expert offsets (running sum / prefix scan)
3. Permutes tokens so all tokens routed to expert `e` are contiguous: `tokens_permuted[offset[e]:offset[e]+count[e], :] = tokens[selected_for_expert_e, :]`
4. Stores `inverse_index [T*K]` so the combine kernel can undo the permute

Pseudocode:

```python
@triton.jit
def dispatch_kernel(
    x_ptr, topk_idx_ptr, topk_gates_ptr,
    out_ptr, inv_idx_ptr, expert_count_ptr, expert_offset_ptr,
    T, K, H, num_experts,
    BLOCK_HIDDEN: tl.constexpr,
):
    # One Triton program = one (token_idx, k_idx) pair
    pid = tl.program_id(0)
    token_id = pid // K
    k_id     = pid %  K
    if token_id >= T: return

    expert_id = tl.load(topk_idx_ptr + token_id * K + k_id)
    # Atomic increment: get my slot within this expert's contiguous region
    my_slot = tl.atomic_add(expert_count_ptr + expert_id, 1)

    # Phase 2 (after a global barrier): compute prefix sums to get expert_offset
    # ... (done on host side in a small Python helper)
    # Phase 3: write the token
    dst_row = expert_offset[expert_id] + my_slot
    # Vectorized hidden-dim copy
    h_offs = tl.arange(0, BLOCK_HIDDEN)
    for h_start in range(0, H, BLOCK_HIDDEN):
        h = h_start + h_offs
        mask = h < H
        x_vals = tl.load(x_ptr + token_id * H + h, mask=mask)
        tl.store(out_ptr + dst_row * H + h, x_vals, mask=mask)
    tl.store(inv_idx_ptr + token_id * K + k_id, dst_row)
```

In practice we split this into TWO kernel launches (count → host prefix sum → permute) because Triton lacks a clean cross-block barrier primitive. The host-side prefix scan is O(num_experts) which is tiny (4 experts).

## 6. Algorithm — Combine (Triton Kernel)

Inverse permute + weighted sum:

```python
@triton.jit
def combine_kernel(
    expert_out_ptr, inv_idx_ptr, topk_gates_ptr,
    out_ptr,
    T, K, H,
    BLOCK_HIDDEN: tl.constexpr,
):
    pid = tl.program_id(0)
    token_id = pid
    if token_id >= T: return

    # Accumulator in fp32 even though inputs/outputs are fp16
    acc = tl.zeros([BLOCK_HIDDEN], dtype=tl.float32)
    for h_start in range(0, H, BLOCK_HIDDEN):
        h_offs = h_start + tl.arange(0, BLOCK_HIDDEN)
        mask = h_offs < H
        acc *= 0.0
        for k in range(K):
            src_row = tl.load(inv_idx_ptr + token_id * K + k)
            gate    = tl.load(topk_gates_ptr + token_id * K + k)
            vals    = tl.load(expert_out_ptr + src_row * H + h_offs, mask=mask).to(tl.float32)
            acc    += gate * vals
        tl.store(out_ptr + token_id * H + h_offs, acc.to(tl.float16), mask=mask)
```

## 7. MoE-FFN Module (Python)

```python
# moe_layer.py
class MoEFFN(nn.Module):
    def __init__(self, hidden, ffn_hidden, num_experts, top_k):
        super().__init__()
        self.router = nn.Linear(hidden, num_experts, bias=False)
        # Each expert is a standard FFN: hidden -> ffn_hidden -> hidden (GELU)
        self.expert_up   = nn.Parameter(torch.empty(num_experts, hidden, ffn_hidden))
        self.expert_down = nn.Parameter(torch.empty(num_experts, ffn_hidden, hidden))
        self.top_k = top_k
        self.num_experts = num_experts

    def forward(self, x):                              # x: [B, T, H]
        B, T, H = x.shape
        x_flat = x.reshape(B*T, H)
        gates, topk_gates, topk_idx, aux_loss, z_loss = route(self.router, x_flat, self.top_k)
        permuted, inv_idx, ex_count, ex_offset = dispatch(x_flat, topk_idx)
        # Per-expert FFN: expert_up + GELU + expert_down (using batched matmul)
        expert_out = expert_forward(permuted, ex_count, ex_offset,
                                    self.expert_up, self.expert_down)
        out = combine(expert_out, inv_idx, topk_gates)
        out = out.reshape(B, T, H)
        return out, aux_loss, z_loss
```

## 8. Load-Balancing Loss

Switch / GShard formulation:

```
P_i = mean over tokens of softmax(logits)_i   # fraction of router probability mass on expert i
f_i = fraction of tokens routed to expert i   # one-hot of top-1 averaged
aux_loss = alpha * num_experts * sum_i(P_i * f_i)
```

With ideal balance `P_i = f_i = 1/N` so `aux_loss = alpha * N * N * (1/N²) = alpha`. Larger values indicate imbalance.

Router z-loss (DeepSeek-MoE):
```
z_loss = beta * mean over tokens of (log sum exp logits)²
```

Default `alpha=0.01`, `beta=0.001`.

## 9. Expert Upcycling

```python
def upcycle_dense_to_moe(dense_block: GPT2MLP, num_experts: int) -> MoEFFN:
    moe = MoEFFN(hidden=dense_block.in_features,
                 ffn_hidden=dense_block.hidden_features,
                 num_experts=num_experts, top_k=2)
    # Clone dense FFN weights into every expert
    for i in range(num_experts):
        moe.expert_up.data[i].copy_(dense_block.up_proj.weight.T)
        moe.expert_down.data[i].copy_(dense_block.down_proj.weight.T)
    # Initialize router with small random projection
    nn.init.normal_(moe.router.weight, std=0.02)
    return moe
```

At init, all experts produce identical outputs (since they're clones). Routing variance and gradient updates break the symmetry over training.

## 10. File-By-File Project Tree

```
moe-dispatch-kernels/
├── lead/
│   ├── DESIGN.md              this file
│   └── file-plan.md           worker file map
├── worker-kernels/
│   ├── router.py              top-K + softmax router (Triton elementwise)
│   ├── dispatch.py            Triton dispatch (count + permute) kernels
│   └── combine.py             Triton combine kernel (inverse permute + weighted sum)
├── worker-host/
│   ├── moe_layer.py           MoEFFN nn.Module orchestrating router + dispatch + experts + combine
│   ├── model.py               GPT-2 124M with configurable MoE layer substitution
│   ├── upcycle.py             dense_block -> MoEFFN cloner
│   ├── trainer.py             training loop with AMP + aux/z-loss accumulation
│   ├── data_prep.py           WikiText-103 tokenizer to flat .bin
│   ├── cli.py                 argparse: train / eval / route-trace / info
│   ├── setup.py               python-only setuptools (no CUDA extension; Triton JIT)
│   └── requirements.txt       pinned-ish torch + triton + transformers
├── worker-bench/
│   ├── bench_dispatch.py      Triton dispatch kernel microbench (varying T, K, H, num_experts)
│   ├── bench_load_balance.py  per-expert token counts over training steps
│   ├── parity_dense_vs_moe.py top-1 with 1 expert ≈ dense baseline (sanity check)
│   └── results.md             measurement ledger
├── validator/
│   ├── scorecard.json
│   └── critique.md
└── synth/
    └── decision.json
```

## 11. Public API Signatures

```python
# moe_layer.py
class MoEFFN(nn.Module):
    def __init__(self, hidden: int, ffn_hidden: int,
                 num_experts: int = 4, top_k: int = 2,
                 aux_loss_alpha: float = 0.01, z_loss_beta: float = 0.001): ...
    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]: ...
    # Returns: (output, aux_loss, z_loss)

# router.py
def route(router_weight: Tensor, x_flat: Tensor, top_k: int) -> tuple[...]: ...
    # Returns: (gates [T, E], topk_gates [T, K], topk_idx [T, K], aux_loss, z_loss)

# dispatch.py
def dispatch(x_flat: Tensor, topk_idx: Tensor) -> tuple[...]: ...
    # Returns: (permuted [T*K, H], inv_idx [T*K], expert_count [E], expert_offset [E])

# combine.py
def combine(expert_out: Tensor, inv_idx: Tensor, topk_gates: Tensor) -> Tensor: ...
    # Returns: combined [T, H]
```

## 12. Build + Run Commands

```bash
pip install -r worker-host/requirements.txt
python worker-host/data_prep.py --out wikitext-sample.bin --tokens 100000
python -m worker_host.cli train --data wikitext-sample.bin --steps 100 --batch 4 --seq 1024
python -m worker_host.cli route-trace --data wikitext-sample.bin --steps 10
python worker-bench/parity_dense_vs_moe.py
python worker-bench/bench_dispatch.py
```

## 13. Numerical Correctness Criteria

- `parity_dense_vs_moe.py`: with `num_experts=1, top_k=1`, MoE output must match dense GPT-2 within `rtol=1e-2, atol=1e-3` (fp16)
- After upcycling (clone dense → 4 experts, top_k=1, no training): logits must match dense within `atol=1e-3` for at least the first step
- `bench_load_balance.py`: after 100 training steps with aux_loss alpha=0.01, per-expert token fraction must be in `[0.15, 0.35]` (vs ideal 0.25)

## 14. Risk Register (sm_75 / 4 GB)

| Risk | Likelihood | Mitigation |
|---|---|---|
| Dispatch kernel atomic conflicts on `expert_count` slow down at high token counts | Medium | Use shared-memory atomics for the count phase if perf drops below 10 GFLOPS |
| Triton compile cache misses pile up across batch sizes | Low | Pin `BLOCK_HIDDEN=128` via `@triton.heuristics` and skip autotune on first run |
| VRAM exhaustion when all 12 GPT-2 layers go MoE | Medium | Default config substitutes only the LAST layer; user opts in for more |
| Load-balancing loss saturates router gradients (all tokens go to expert 0) | Medium | Initial random routing + z-loss regularization breaks symmetry; aux loss alpha=0.01 enough |
| Top-1 has no fallback if expert pool overflows budget | Low | Add `capacity_factor=1.25` and drop overflowing tokens (Switch behavior); document the drop count |

## 15. Manual Validation Criteria

User on T1200:
1. `python -m worker_host.cli info` — confirms torch + triton + cuda visible
2. `python -m worker_host.cli train --steps 5 --batch 2 --seq 512` — smoke test, loss should decrease
3. `python worker-bench/parity_dense_vs_moe.py` — must pass within tolerance
4. `python worker-bench/bench_load_balance.py` — visual inspection of per-expert load over steps
