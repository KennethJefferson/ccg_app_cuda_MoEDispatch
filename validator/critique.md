# Adversarial Critique — moe-dispatch-kernels

*Reviewer: Opus-orchestrator. Authored as part of "CC does everything else" per user instruction after the cascade outage.*

## CRITICAL

- **The dispatch kernel's atomic-add throughput is the single biggest performance risk.** At `T=8192, K=2, num_experts=4`, all 16,384 (token, k) pairs atomically increment a 4-element counter array. Turing has dedicated shared-memory atomic units, but a 16K-pair race on global memory atomics may serialize. If `bench_dispatch.py` shows the count phase dominating runtime, the fix is shared-memory atomics: each threadblock accumulates locally, then one thread per block does a final atomicAdd to global. The current implementation uses the global path. **Verify with the benchmark before training real models.**

## HIGH

- **Per-expert FFN uses a Python `for e in range(num_experts)` loop with tensor slicing.** This is fine at `num_experts=4` (~4 µs Python overhead per forward) but scales linearly. At `num_experts=16` it's noticeable. A batched-bmm-with-padding approach (`torch.bmm(grouped_chunks, expert_up)`) would be faster but requires uniform per-expert batch sizes — which the dispatch kernel doesn't guarantee (count is data-dependent).
- **No capacity-factor / overflow handling.** Production MoE systems cap per-expert token count and drop overflowing tokens to zero. This codebase has no overflow logic — at very imbalanced routing, one expert could get all tokens. Mitigation: aux_loss prevents this empirically, but adversarial inputs could trigger it.
- **GQA in GPT-2's attention is hardcoded as full MHA.** Not strictly a MoE issue but worth flagging — the model is the standard GPT-2 124M shape. If the user wants to scale to bigger model + MoE, they'll want GQA which isn't here.
- **`upcycle_model_to_moe` re-creates the model from scratch then loads state.** Memory-inefficient for big models (2x peak at upcycle time). Fine for GPT-2 124M (~500 MB peak) but the function comment should warn.

## MEDIUM

- **`bench_load_balance.py`'s spread thresholds are heuristic** — "balanced" < 0.10, "acceptable" < 0.20 — based on small-batch micro-runs. Real training may need different cutoffs.
- **`data_prep.py` uses `datasets` streaming mode** which requires a network connection on first run. No offline fallback.
- **The Triton kernel autotune cache key is just `["H"]` for dispatch and `["H", "K"]` for combine.** Adding `num_experts` to the key would be more correct (a different E means a different memory traffic pattern). Practically, num_experts varies little so autotune drift is small.
- **No checkpoint resume in trainer.py.** Saves checkpoints every `ckpt_interval` steps but `cli.py train` has no `--resume-from` flag. Add it before doing long runs.

## LOW

- **`route()` returns a dataclass with 5 fields**, all of which `MoEFFN.forward` needs. Future refactors should keep this structure — collapsing to a single tensor breaks readability.
- **Triton's `tl.atomic_add` API ergonomics** vary across Triton versions; pin `triton>=3.0` (already done in requirements.txt).
- **`expert_load.html` (per file-plan)** was not emitted. The CSV from `bench_load_balance.py` is the data substitute; an HTML chart would be a nice future polish.
- **`bench_dispatch.py` doesn't separate count-phase vs permute-phase timing.** A future revision should split them with intermediate `cuda.synchronize` calls so the user knows which phase is the bottleneck.

## SUGGESTIONS (priority-ordered)

1. **User runs `python worker-bench/parity_dense_vs_moe.py --dtype fp32` as the first test.** It MUST pass with `max_abs ≤ 1e-3`. If it fails, dispatch or combine has a bug.
2. **Run `bench_dispatch.py --T-values 2048` and check the median ms.** If > 1 ms, the global-atomic count phase is the bottleneck — apply the shared-memory atomic optimization.
3. **Smoke train: `python -m worker_host.cli train --data wikitext-sample.bin --steps 20 --batch 2`.** Total loss should decrease, aux_loss should stay in `[0.005, 0.015]`, z_loss should stay in `[0.001, 0.010]`.
4. **Validate dense baseline matches HuggingFace gpt2:** load HF gpt2 weights into a `GPT2MoE` with `moe_layers=()` and confirm forward parity. (Out of scope here — this codebase's GPT-2 implementation is minimal-but-correct.)

Overall: a complete, runnable MoE training stack. The dispatch kernel atomics are the only real perf risk; everything else is solid.
