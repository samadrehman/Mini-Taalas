"""T1: quantization accuracy. fp32 vs RTN-4bit vs GPTQ-4bit on GPT-2 small.

    python bench/t1_accuracy.py --model gpt2 --tokens 4096
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from minitaalas.gptq import gptq, rtn  # noqa: E402
from minitaalas.hf import (  # noqa: E402
    calibrate,
    get_W,
    perplexity,
    quantizable_layers,
    load_model,
    set_W,
)


_CACHE = os.path.join(ROOT, "bench", "data")
_URLS = {
    "test": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt",
    "train": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt",
}


def _fetch(split: str) -> str:
    os.makedirs(_CACHE, exist_ok=True)
    path = os.path.join(_CACHE, f"wikitext2_{split}.txt")
    if not os.path.exists(path):
        import urllib.request
        urllib.request.urlretrieve(_URLS[split], path)
    with open(path, encoding="utf-8") as f:
        return f.read()


def wikitext_ids(tokenizer, split: str, n_tokens: int) -> torch.Tensor:
    tokenizer.model_max_length = 10**9  # silence the long-sequence warning
    ids = tokenizer(_fetch(split), return_tensors="pt").input_ids[0]
    return ids[:n_tokens]


def quantize_all(model, hs, mode: str, bits: int, groupsize: int):
    for name, mod in quantizable_layers(model):
        W = get_W(mod)
        if mode == "rtn":
            Q = rtn(W, bits, groupsize)
        elif mode == "gptq":
            Q = gptq(W, hs[name], bits, groupsize)
        else:
            raise ValueError(mode)
        set_W(mod, Q)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--calib-samples", type=int, default=16)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--groupsize", type=int, default=128)
    args = ap.parse_args()

    t0 = time.time()
    model, tok = load_model(args.model)
    print(f"loaded {args.model} in {time.time() - t0:.1f}s")

    eval_ids = wikitext_ids(tok, "test", args.tokens)
    calib_ids = wikitext_ids(tok, "train", args.calib_samples * args.seq_len)

    # fp32 baseline
    t0 = time.time()
    ppl_fp32 = perplexity(model, eval_ids, args.seq_len)
    print(f"fp32      ppl={ppl_fp32:8.3f}   ({time.time() - t0:.1f}s)")

    results = {"model": args.model, "bits": args.bits, "tokens": args.tokens,
               "fp32": ppl_fp32}

    # RTN
    t0 = time.time()
    quantize_all(model, None, "rtn", args.bits, args.groupsize)
    ppl_rtn = perplexity(model, eval_ids, args.seq_len)
    print(f"RTN-{args.bits}     ppl={ppl_rtn:8.3f}   ({time.time() - t0:.1f}s)")
    results["rtn"] = ppl_rtn

    # reload fp32, then GPTQ
    model, tok = load_model(args.model)
    t0 = time.time()
    hs = calibrate(model, calib_ids, args.seq_len, args.calib_samples)
    print(f"calibrated in {time.time() - t0:.1f}s")

    t0 = time.time()
    quantize_all(model, hs, "gptq", args.bits, args.groupsize)
    print(f"GPTQ done in {time.time() - t0:.1f}s")

    ppl_gptq = perplexity(model, eval_ids, args.seq_len)
    print(f"GPTQ-{args.bits}    ppl={ppl_gptq:8.3f}")
    results["gptq"] = ppl_gptq

    results["rtn_delta_pct"] = 100 * (ppl_rtn - ppl_fp32) / ppl_fp32
    results["gptq_delta_pct"] = 100 * (ppl_gptq - ppl_fp32) / ppl_fp32
    results["t1_pass"] = results["gptq_delta_pct"] < 2.0

    print()
    print(f"RTN  delta: {results['rtn_delta_pct']:+.2f}%")
    print(f"GPTQ delta: {results['gptq_delta_pct']:+.2f}%")
    print(f"T1 (GPTQ < 2%): {'PASS' if results['t1_pass'] else 'FAIL'}")

    out = os.path.join(ROOT, "bench", "t1_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
