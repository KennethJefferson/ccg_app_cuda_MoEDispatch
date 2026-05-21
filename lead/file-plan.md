# moe-dispatch-kernels — File Plan

All paths are absolute under `C:/New Folder/CODE/__solutions/moe-dispatch-kernels/`.

## owl-docs (at project root)
- `ARCHITECTURE.md`     subsystem walk-through with annotated tensor shapes
- `ROUTING_MATH.md`     derivation of top-K routing + aux + z loss
- `index.html`          generative UI: interactive routing visualizer (animated token flow into experts)
- `expert_load.html`    live load-balancing chart from training log

## worker-kernels
- `worker-kernels/router.py`     top-K softmax router; computes gates, topk_idx, topk_gates, aux_loss, z_loss
- `worker-kernels/dispatch.py`   Triton dispatch (count + permute) kernels + Python wrapper
- `worker-kernels/combine.py`    Triton combine kernel (inverse permute + weighted sum)

## worker-host
- `worker-host/moe_layer.py`     `MoEFFN` nn.Module wiring router + dispatch + experts + combine
- `worker-host/model.py`         GPT-2 124M with configurable MoE layer substitution
- `worker-host/upcycle.py`       `upcycle_dense_to_moe(dense_block, num_experts)` cloner
- `worker-host/trainer.py`       training loop, AMP, aux/z-loss accumulation, checkpointing
- `worker-host/data_prep.py`     WikiText-103 → flat .bin tokenizer
- `worker-host/cli.py`           argparse subcommands: `train`, `eval`, `route-trace`, `info`
- `worker-host/setup.py`         setuptools (Python-only; Triton kernels JIT-compile at runtime)
- `worker-host/requirements.txt` torch + triton + transformers + tiktoken pin

## worker-bench
- `worker-bench/bench_dispatch.py`      Triton dispatch kernel microbench (T, K, H, num_experts sweep)
- `worker-bench/bench_load_balance.py`  per-expert token counts over training steps; emits .csv + summary
- `worker-bench/parity_dense_vs_moe.py` top-1 with 1 expert ≈ dense baseline parity check
- `worker-bench/results.md`             measurement ledger

## validator
- `validator/scorecard.json`     rubric scores
- `validator/critique.md`        severity-ordered adversarial findings

## synth
- `synth/decision.json`          final synth verdict
- `README.md`                    project README (at root, written by synth)
