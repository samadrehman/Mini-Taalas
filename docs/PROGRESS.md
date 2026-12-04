# Progress Report — Mini-Taalas

**Date:** 2025-12-05
**Phase:** Week 1 of 4 (build) — code complete
**Status:** Artifact done. Distribution not started.

---

## Scoreboard

| ID | Claim | Status |
|---|---|---|
| T1 | Quantization characterized | ✅ 4-bit +7.91%, 6-bit +0.83% |
| T2 | Map is sufficient | ✅ ROM path == dequantized matmul, < 1e-4 |
| T2a | Vectorized path == per-cell loop | ✅ |
| T3 | **Checkpoint unnecessary** | ✅ delete weights, run from `.viamap` |
| T4 | Packing lossless | ✅ random + 3 adversarial maps |
| T5 | Density explained | ✅ model, chart, context ceiling |
| T6 | SRAM limit visible | ✅ overflow raises, window evicts, LoRA applies |

**Tests:** 30/30 passing (`python run_tests.py`)
**Code:** ~1,450 lines across 14 modules

---

## Artifacts produced

| File | What it is |
|---|---|
| `bench/out/via_grid.gds` | Real GDSII, 3 layers: cell pad, via, upper-metal stub |
| `bench/out/via_grid.png` | 8×8 block + one cell zoomed to its 16 positions |
| `bench/out/density.png` | T/weight vs context, stacked, with the 6.6 line |
| `bench/results.md` | T1 perplexity table |
| `bench/t1_results.json` | Raw numbers |

**Verified, not assumed:** the `.gds` is read back with `gdstk` in the test suite — 192
polygons, 64 per layer, bbox 7.82 mm. It is a valid GDSII file, not bytes on disk.

Regenerate:

```bash
python bench/gds_render.py
python bench/density_chart.py
```

---

## Numbers

**Perplexity (GPT-2 small, wikitext-2, 2,048 tokens):**

| Precision | Method | PPL | Δ |
|---|---|---:|---:|
| fp32 | — | 31.145 | — |
| 4-bit | RTN | 37.259 | +19.63% |
| 4-bit | GPTQ | 33.608 | +7.91% |
| 6-bit | RTN | 31.031 | −0.37% |
| 6-bit | GPTQ | 31.404 | +0.83% |

**Density (Llama-3.1-8B shape):**

| Context | Total T/w | ROM | SRAM |
|---:|---:|---:|---:|
| 512 | 1.94 | 1.00 | 0.40 |
| 2,048 | 3.14 | 1.00 | 1.60 |
| 8,192 | **7.95** | 1.00 | 6.42 |

**Format efficiency:** 8,192 weights → 4,382-byte map = **4.28 bits/weight** (7% overhead).

---

## Findings

1. **4-bit is not free; 6-bit is the honest point.** GPTQ: 19.6% → 7.9%. Never lossless at 4 bits.
   Matches Taalas shipping 3-bit/6-bit.

2. **KV SRAM outgrows the ROM array at ~1,276 tokens.** At 2K context the cache is 1.6 T/weight
   against 1.0 for the weights.

3. **The 6.6 T/weight figure implies ~2.1× overhead** beyond the naive 3.14 — ECC, spare rows,
   compute fabric.

4. **New, and falsifiable:** the 6.6 budget is exhausted at **~6,470 tokens**. At 8K context the
   naive model already needs 7.95 T/weight. So either HC1's usable context is ≤ ~6.5K, or the KV
   cache is not on-die. That is a prediction someone can check against the hardware.

---

## Not done

| Item | Blocker | Est. |
|---|---|---|
| Blog post | none | 2 days |
| Remote-first target list | none | 0.5 day |
| First 5 outreach messages | none | 0.5 day |

Everything technical is finished. What remains is distribution.

---

## Risks

1. **The 2.1× explanation is a hypothesis.** Present it as a question, not an answer.
2. **The context-ceiling prediction could be wrong** — which is fine, if stated as a prediction.
3. **No audience.** The artifact is done; nobody has seen it. This is now the whole problem.

---

## Next 7 days

1. Draft the blog post around findings 1–4.
2. Build the remote-first target list (10 companies).
3. Send 5 messages.
4. Post the repo + PNG on X/LinkedIn.

---

## Honest assessment

The build is done a week early. The remaining work is not engineering — it is writing and
outreach, which is the part most engineers skip and therefore the part that decides the outcome.
