# Routing Math — moe-dispatch-kernels

This document derives the routing + auxiliary-loss math from first principles, with citations to the Karpathy LLM Wiki vault.

## 1. Router projection

The router is a single linear projection from the hidden dimension to the expert count:

$$
\text{logits} = x \cdot W_{\text{router}} \quad \text{where} \quad W_{\text{router}} \in \mathbb{R}^{H \times E}
$$

For numerical stability we compute the projection in fp32 even when `x` is fp16:

```python
logits = x_flat.float() @ router_weight.float()    # [T, E]
```

The router projection has `H * E` parameters — `768 * 4 = 3072` for our default config — i.e. essentially free.

## 2. Softmax + top-K

Standard softmax over the expert axis, then pick the top-K experts per token:

$$
g_e = \frac{\exp(\text{logits}_e)}{\sum_{e'} \exp(\text{logits}_{e'})}
$$

```python
gates = logits.softmax(dim=-1)               # [T, E]
topk_gates, topk_idx = gates.topk(K, dim=-1) # both [T, K]
```

Two K values matter:

| K | Name | Comment |
|---|---|---|
| 1 | **Switch Transformer** | Each token goes to exactly one expert. Simpler, fewer atomics, no top-K renormalization. |
| 2 | **Mixtral-style** | Each token gets 2 experts; their gates are renormalized to sum to 1 so the weighted sum behaves like a convex combination. Standard for trained MoE LLMs. |

Optional renormalization (active by default):

$$
\tilde{g}_k = \frac{g_k}{\sum_{k'=1}^{K} g_{k'}}
$$

## 3. Load-balancing auxiliary loss

The load-balancing loss penalizes routing imbalance to prevent expert collapse (all tokens routed to one expert). We use the **Switch / GShard formulation** (per *Switch Transformer*, Fedus et al. 2021):

$$
\mathcal{L}_{\text{aux}} = \alpha \cdot E \cdot \sum_{e=1}^{E} P_e \cdot f_e
$$

where:

$$
P_e = \frac{1}{T} \sum_{t=1}^{T} g_e^{(t)} \quad \text{(mean router probability for expert } e\text{)}
$$

$$
f_e = \frac{1}{T} \sum_{t=1}^{T} \mathbb{1}\!\left[\text{argmax}_e\, g_e^{(t)} = e\right] \quad \text{(fraction of tokens with top-1 = } e\text{)}
$$

At ideal balance $P_e = f_e = 1/E$ so $\mathcal{L}_{\text{aux}} = \alpha$. Higher values signal imbalance.

Why the product $P_e \cdot f_e$ and not just $f_e^2$? Because $P_e$ is differentiable w.r.t. the router weights (smooth softmax output) while $f_e$ is not (argmax). The Switch paper's clever insight: multiplying by $P_e$ creates a differentiable surrogate that pushes the router toward balance.

**Default coefficient:** $\alpha = 0.01$. Larger values over-penalize and degrade LM quality; smaller values allow imbalance to persist.

## 4. Router z-loss (numerical stability)

The z-loss, introduced in DeepSeek-MoE, prevents the router logits from drifting to extreme magnitudes:

$$
\mathcal{L}_z = \beta \cdot \frac{1}{T} \sum_{t=1}^{T} \left(\log \sum_{e} \exp(\text{logits}_e^{(t)})\right)^2
$$

This regularizer penalizes large logsumexp magnitudes, keeping the softmax in a numerically well-behaved range.

**Default coefficient:** $\beta = 0.001$.

## 5. Total loss

The MoE-augmented LM loss is:

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LM}} + \sum_{l \in \text{MoE layers}} \left( \mathcal{L}_{\text{aux}}^{(l)} + \mathcal{L}_z^{(l)} \right)
$$

For the default config (1 MoE layer), there's exactly one $\mathcal{L}_{\text{aux}}$ and one $\mathcal{L}_z$ added to the per-token cross-entropy.

## 6. Top-1 with N=1 collapses to dense (sanity check)

When `num_experts = 1, top_k = 1`:
- `gates` is always `[1.0]` regardless of input.
- `topk_idx` is always `[0]`.
- `aux_loss = α * 1 * (1.0 * 1.0) = α` (constant — irrelevant gradient).
- The dispatch kernel routes every token to expert 0; combine multiplies by gate `1.0`.

If `parity_dense_vs_moe.py` shows the MoE output drifts from the dense reference by more than `atol=1e-3`, there's a bug in dispatch or combine.

## 7. Capacity factor (out of scope, but documented)

Production MoE systems (Switch, Mixtral) add a **capacity factor**: a per-expert token-count cap that drops overflowing tokens (sets their MoE output to zero). With `capacity_factor=1.25, num_experts=4, top_k=1`:

```
capacity = ceil(1.25 * T * top_k / num_experts)
```

Tokens routed to an expert beyond its capacity are dropped. This is left out of this project (single-GPU, small batch — no real risk of overflow) but the dispatch kernel could be extended with a capacity check on the `tl.atomic_add` result.

## 8. Vault citations

- `Karpathy.Dev.MachineLearning/knowledge/skills/How to implement top-K MoE routing.md`
- `Karpathy.Dev.MachineLearning/knowledge/skills/How to add a load balancing loss to MoE training.md`
- `Karpathy.Dev.MachineLearning/30_Resources/Courses/Stanford-CS336-Language-Modeling-from-Scratch/04-cs336-lec-04-mixture-of-experts.md`
