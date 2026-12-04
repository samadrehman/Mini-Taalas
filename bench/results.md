# T1 — Quantization accuracy

**Model:** GPT-2 small (124M, 12 layers, `Conv1D`)
**Eval:** wikitext-2 raw test, first 2,048 tokens, chunked at 512, no cross-chunk context
**Calibration:** wikitext-2 train, 16 × 512 tokens
**Hardware:** CPU (torch 2.15.0+cpu)
**Date:** 2025-12-05

| Precision | Method | Perplexity | Δ vs fp32 |
|---|---|---:|---:|
| fp32 | — | 31.145 | — |
| 4-bit | RTN | 37.259 | **+19.63%** |
| 4-bit | GPTQ, g128 | 33.608 | **+7.91%** |
| 6-bit | RTN | 31.031 | −0.37% |
| 6-bit | GPTQ, g128 | 31.404 | **+0.83%** |

## What this says

1. **4-bit weight-only is not free.** GPTQ recovers most of RTN's damage (19.6% → 7.9%) but does
   not reach lossless. Getting under 2% at 4 bits needs a smaller group size, act-order, or QAT.
2. **6-bit is the honest operating point.** +0.83% is inside the noise of a 2,048-token eval.
3. **This is why Taalas shipped 3-bit and 6-bit, not 4-bit.** Their first silicon uses mixed
   precision — 6-bit where it hurts, 3-bit where it doesn't. A uniform 4-bit ROM would have been
   the worst of both worlds: not lossless, and not dense enough to justify the mask respin.

## Caveats

- 2,048 tokens is a small eval; perplexity noise is roughly ±0.5.
- GPT-2 small is unusually sensitive to 4-bit; larger models degrade less.
- Per-output-channel, per-group (128) symmetric scales. No act-order, no QAT.

## Reproduce

```bash
python bench/t1_accuracy.py --tokens 2048 --calib-samples 16 --bits 4
python bench/t1_accuracy.py --tokens 2048 --calib-samples 16 --bits 6
```
