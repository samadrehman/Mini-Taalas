# Mini-Taalas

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
| [`docs/BLOG.md`](docs/BLOG.md) | The write-up: four findings and one prediction |
| [`docs/PROGRESS.md`](docs/PROGRESS.md) | Current state, scoreboard, what's left |
| [`docs/HIRING.md`](docs/HIRING.md) | How this converts into work — targets, messages, odds |
| [`bench/results.md`](bench/results.md) | The perplexity table, with the fp32 baseline |

## What exists today (Week 1)

| Module | Status |
|---|---|
| `quantize.py` | 4-bit offset-binary, per-channel — done |
| `gptq.py` | GPTQ + RTN, group-wise — done |
| `bench/t1_accuracy.py` | GPT-2 perplexity: 4-bit +7.9%, 6-bit +0.8% — **T1 done** |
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

## The finding worth writing up

The naive accounting does **not** reproduce Taalas's 6.6 T/weight — it lands near **3.1**.
Matching 6.6 needs a redundancy factor of ~2.1×, which is the cost of ECC, spare rows for yield,
and the compute fabric. That gap is the interesting result, not a bug.
