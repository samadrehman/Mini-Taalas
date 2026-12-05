# Mini-Taalas

[![tests](https://github.com/samadrehman/Mini-Taalas/actions/workflows/tests.yml/badge.svg)](https://github.com/samadrehman/Mini-Taalas/actions/workflows/tests.yml)

A model → via-map compiler and ROM-only inference simulator.

**The claim this repo tests:** a model's weights can be stored as via positions in a mask-ROM
fabric, and inference can run from that map alone — no weight tensor, no HBM, no checkpoint.

See [`SPEC.md`](SPEC.md) for the full design and the success criteria.

## Quickstart

```bash
python run_tests.py     # 30 tests: quantization, packing, ROM path, GDS, SRAM
python demo.py          # compile -> save -> delete weights -> run from the map alone
```

No install required. `numpy` only; `torch` for the GPT-2 benchmark, `gdstk` + `matplotlib` for
the layout render.

## Docs

| File | What it is |
|---|---|
| [`SPEC.md`](SPEC.md) | Design, formats, success criteria, limitations |
| [`bench/results.md`](bench/results.md) | The perplexity table, with the fp32 baseline |

## What exists today (Week 1)

| Module | Status |
|---|---|
| `quantize.py` | 4-bit offset-binary, per-channel — done |
| `gptq.py` | GPTQ + RTN, group-wise — done |
| `bench/t1_accuracy.py` | GPT-2 perplexity: 4-bit +7.9%, 6-bit +0.8% — **T1 done** |
| `bench/kv_bandwidth.py` | KV read bandwidth vs context — the off-die wall |
| `viamap.py` | build / pack / unpack / save / load — done |
| `viamap.py` | `rom_linear` LUT dataflow — done |
| `account.py` | transistor / area model — done |
| `layout.py` | 4×4 via sub-grid geometry — done |
| `gds.py` | GDSII emission + PNG render — **done** |
| `bench/out/` | `via_grid.gds`, `via_grid.png`, `density.png` |
| `sim/sram.py` | KV cache, `ContextOverflow`, sliding window, LoRA — **T6 done** |
| `sim/attention.py` | transformer block, all projections on the ROM path — **T6 done** |

## The dataflow

```
products[k, c] = x[c] * (k - 8)          # 16 product lines, k = 0..15
picked[r, c]   = products[codes[r, c], c] # via selects the line
y[r]           = scale[r] * sum_c picked[r, c] + bias[r]
```

The sum over `c` is the column bus. There is no weight tensor anywhere in `rom_linear`.

## Findings

**1. 4-bit is not free. 6-bit is the honest operating point.** GPT-2 small on wikitext-2,
2,048 tokens:

| Precision | Method | Perplexity | Δ vs fp32 |
|---|---|---:|---:|
| fp32 | — | 31.145 | — |
| 4-bit | RTN | 37.259 | +19.63% |
| 4-bit | GPTQ | 33.608 | **+7.91%** |
| 6-bit | RTN | 31.031 | −0.37% |
| 6-bit | GPTQ | 31.404 | **+0.83%** |

GPTQ recovers most of RTN's damage but never reaches lossless at 4 bits. This is why Taalas
shipped 3-bit and 6-bit rather than a uniform 4-bit.

**2. The KV cache outgrows the ROM array at ~1,276 tokens.** At 2K context the fp16 cache is
1.6 T/weight against 1.0 for the weights; at 8K it is 6.4×.

![density](bench/out/density.png)

It is also a **bandwidth** wall. A decoder reads the whole cache once per token, so at 17,000
tok/s an 8K cache needs **18.25 TB/s** — more than two B200s, for KV reads alone. A single B200
sustains about **3,590 tokens** of context at that rate. An off-die cache cannot keep up, which
means the cache must be on-die, which means context length is set by SRAM.

**3. The 2.1× gap is not overhead — it is the cache.** A straightforward model lands at 3.14
T/weight. Pricing the candidates, none reaches 6.6: ECC on the array closes 7% of the gap,
ECC + spare rows 13%, even a 2-transistor bitcell plus both only 54%. A **~6,465-token on-die
cache** closes 100% with zero unexplained overhead. So my bet is that the 53B counts a cache
larger than the 2K I modeled — and that the "1 transistor per weight" pitch is true for the array
while the transistors went to SRAM. (`python bench/redundancy.py`)

That also yields the falsifiable prediction: the 6.6 budget is exhausted at **~6,470 tokens**, so
either HC1's usable context is under 6.5K or the cache is compressed or off-die — and off-die is
ruled out by bandwidth at that token rate.

![via map](bench/out/via_grid.png)

## What this is not

Not manufacturable, not DRC-clean, no PDK. The summation is modeled, not simulated electrically —
no charge sharing, no noise, no sense-amp offset. One architecture only. The layout is a
visualization of the format, not a tape-out. See [`SPEC.md`](SPEC.md) §10.
