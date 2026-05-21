"""WikiText-103 to flat .bin tokenizer.

Reads a HuggingFace WikiText-103-raw split via `datasets`, tokenizes with
GPT-2 BPE, and writes a flat uint16 .bin file. Hardcoded to use HuggingFace's
GPT2TokenizerFast for compatibility with GPT2MoE's vocab.

Usage:
    python data_prep.py --out wikitext-sample.bin --tokens 100000
    python data_prep.py --out wikitext-train.bin --tokens 1000000 --split train

Notes:
- The .bin format is just np.uint16 arrays, mmap-able by `np.memmap` for
  zero-copy training-time access (see trainer.py BinDataset).
- We cap at the GPT-2 vocab size (50257 < 65536) so uint16 is sufficient.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np


def tokenize_and_save(
    out_path: str,
    target_tokens: int,
    split: str = "train",
    dataset_name: str = "wikitext",
    dataset_config: str = "wikitext-103-raw-v1",
) -> int:
    """Tokenize WikiText into a flat uint16 .bin file. Returns the actual token count written."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("datasets package required: pip install datasets")
    try:
        from transformers import GPT2TokenizerFast
    except ImportError:
        raise SystemExit("transformers package required: pip install transformers")

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    ds = load_dataset(dataset_name, dataset_config, split=split, streaming=True)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    buf = np.empty(target_tokens + 4096, dtype=np.uint16)  # 4 K slack so we don't truncate mid-doc
    written = 0
    eos = tok.eos_token_id or 50256
    for row in ds:
        text = row["text"]
        if not text or not text.strip():
            continue
        ids = tok.encode(text, add_special_tokens=False)
        ids = np.asarray(ids, dtype=np.uint16)
        # GPT-2 doesn't insert EOS between docs by default — we add it explicitly so
        # the model learns document boundaries.
        n = min(len(ids), target_tokens - written)
        if n <= 0:
            break
        buf[written:written + n] = ids[:n]
        written += n
        if written + 1 <= target_tokens:
            buf[written] = eos
            written += 1
        if written >= target_tokens:
            break

    written = min(written, target_tokens)
    buf[:written].tofile(out)
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="output .bin path")
    p.add_argument("--tokens", type=int, default=100_000, help="target token count")
    p.add_argument("--split", default="train", choices=["train", "validation", "test"])
    p.add_argument("--dataset", default="wikitext", help="HF dataset name")
    p.add_argument("--config",  default="wikitext-103-raw-v1", help="HF dataset config")
    args = p.parse_args(argv)
    n = tokenize_and_save(args.out, args.tokens, args.split, args.dataset, args.config)
    print(f"wrote {n} tokens to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
