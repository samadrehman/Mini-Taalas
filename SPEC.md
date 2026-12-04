# Mini-Taalas — Specification

**A model → via-map compiler + bit-accurate simulator for mask-ROM inference.**
Purpose: demonstrate the "weights are the circuit" dataflow at small scale, on a laptop, with no fab.

> This is a **reconstruction** of a published architecture (Taalas HC1, patent US20250123802A1).
> It is a research/portfolio artifact, not a manufacturable design. The exact bitcell,
> capacitance-balancing scheme, and PDK integration are trade secrets and are not reproduced.

---

## 1. Scope

| In scope | Out of scope |
|---|---|
| 4-bit weight quantization with a 16-product LUT | Real silicon / tape-out |
| Via-map construction, packing, layout | TSMC PDK, DRC/LVS |
| ROM-only inference simulator | Training a model from scratch |
| GDSII *visualization* via `gdstk` | Manufacturable GDSII |
| Transistor/area/power accounting | Accurate power signoff |
| KV-cache + LoRA SRAM fabric model | Multi-chip / interconnect |

**Target model:** `TinyLlama-4L` — 4 layers, d_model=256, 8 heads, d_head=32, vocab 8192, ctx 2048, ~6.7M params.
Small enough to run in NumPy in seconds, large enough to show real quantization effects.

---

## 2. The core idea (and the one thing most people get wrong)

The naive story is: *"weight bits select shifted copies of x, and an adder tree sums them."*

**That cannot give you 1 transistor per weight.** An adder tree per output row costs ~10 transistors per weight, which is *worse* than SRAM's 24 T per 4-bit weight.

The only mechanism that reaches ~1 T/weight is **summation on the bitline**:

```
        P0  P1  P2  ...  P15        <- 16 horizontal product lines (x*0 .. x*15)
         |   |   |        |
  row r  T   T   T   ...  T          <- one transistor per weight
         |   |   |        |
         +---+---+--------+-----> column bus  (charge/current summation, Kirchhoff)
                                      |
                                    sense amp / ADC  (one per column, amortized over rows)
```

- The **via position** selects which of 16 product lines the transistor's drain connects to.
  That is how **one transistor encodes 4 bits** — the *position* is the data.
- The column bus **sums by charge sharing**, not by an adder tree. The sum is free; the
  cost is one ADC per column, amortized over `rows` weights.
- `y[r] = scale[r] * Σ_c LUT(code[r,c])[x_c] + bias[r]`

**This is the insight the spec is built to prove.** Everything below follows from it.

---

## 3. Repository structure

As built. (Earlier drafts of this spec listed a `cli.py`, `models/`, and `notebooks/`; they were
not built — `run_tests.py` and `demo.py` cover the same ground, and the spec should describe the
repo that exists.)

```
mini-taalas/
├── README.md
├── SPEC.md
├── .gitignore
├── pyproject.toml
├── run_tests.py             # runs the suite without installing anything
├── demo.py                  # compile -> save -> delete weights -> run
├── src/minitaalas/
│   ├── __init__.py
│   ├── config.py            # dataclasses: QuantCfg, ChipCfg
│   ├── quantize.py          # 4-bit offset-binary, per-output-channel
│   ├── gptq.py              # GPTQ + RTN, group-wise
│   ├── hf.py                # model load, Hessian calibration, perplexity
│   ├── viamap.py            # build / pack / unpack / save / load / rom_linear
│   ├── layout.py            # logical (row,col,code) -> physical (x,y)
│   ├── gds.py               # gdstk emission + PNG render
│   ├── account.py           # transistor / area model
│   └── sim/
│       ├── __init__.py
│       ├── rom_sim.py       # via-map-only NumPy simulator
│       ├── sram.py          # KV cache + LoRA adapters
│       └── attention.py     # fp32 compute-fabric ops
├── bench/
│   ├── t1_accuracy.py       # fp32 / RTN / GPTQ perplexity
│   ├── density_chart.py     # T/weight vs context
│   ├── gds_render.py        # via grid -> .gds + .png
│   ├── results.md
│   └── out/                 # via_grid.gds, via_grid.png, density.png
└── tests/
    ├── test_core.py         # T1-T4: quantization, packing, ROM path
    ├── test_t5.py           # layout, density, GDS read-back
    └── test_t6.py           # KV cache, overflow, LoRA, causality
```

---

## 4. Quantization scheme

### 4.1 Format

**4-bit offset binary, per output channel.**

```
q ∈ [-8, +7]           signed weight
code = q + 8 ∈ [0,15]  stored in the via map
LUT[k](x) = x * (k - 8) for k = 0..15
```

Offset binary is chosen deliberately: **the LUT is scale-agnostic**, so the 16 product lines are
shared by every row and every layer. Scale is applied once per output row, after the column sum.

### 4.2 Scales

```
scale[r] = max(|W[r,:]|) / 7.5        # per output row, fp16 stored
q[r,c]   = clamp(round(W[r,c] / scale[r]), -8, 7)
```

Per-channel (not per-tensor) is required — per-tensor at 4 bits destroys accuracy.

### 4.3 Calibration

| Stage | Method | Target |
|---|---|---|
| v0 | RTN (round-to-nearest) | baseline, measure the damage |
| v1 | GPTQ (layer-wise, Hessian from 128 calibration samples) | < 2% perplexity delta |
| v2 (optional) | QAT, 500 steps, straight-through estimator | < 1% perplexity delta |

**Kill criterion:** if GPTQ at 4-bit gives > 10% perplexity loss, drop to 6-bit and record why.
Measured on GPT-2 small: 4-bit GPTQ **+7.91%**, 6-bit GPTQ **+0.83%** (see `bench/results.md`).
That is why Taalas shipped 3-bit and 6-bit rather than a uniform 4-bit.

### 4.4 What is *not* quantized

Embeddings, LayerNorm, softmax, RoPE, and the residual stream stay fp16 — they live in the
"compute fabric," not the ROM. Only the weight matrices (`q_proj, k_proj, v_proj, o_proj,
gate_proj, up_proj, down_proj, lm_head`) go to mask ROM.

---

## 5. Via-map format

### 5.1 Logical model

For each ROM layer, a `rows × cols` matrix of **codes** (uint8, 0..15).

```python
class RomLayer:
    name: str
    rows: int
    cols: int
    codes: np.ndarray      # uint8[rows, cols], values 0..15
    scale: np.ndarray      # float16[rows]
    bias:  np.ndarray      # float16[rows] or None
```

### 5.2 Physical mapping (the 4×4 sub-grid)

Each weight cell is a `PITCH_X × PITCH_Y` tile containing a **4×4 grid of possible via positions**.
The 4-bit code selects one of the 16 positions:

```python
via_x = col * PITCH_X + (code & 0b11)        * SUBPITCH
via_y = row * PITCH_Y + ((code >> 2) & 0b11) * SUBPITCH
```

So `code` → `(dx, dy)` in `{0,1,2,3}²`. The transistor is identical for every code; **only the
via location differs**. This is what makes a 2-mask re-spin possible: one via mask + one upper
metal mask.

### 5.3 Binary container (`viamap.bin`)

Little-endian.

```
Header (18 bytes)
  0   u8[8]   magic      = "VIAMAP\x01\x00"
  8   u16     version    = 1
 10   u16     n_layers
 12   u32     model_hash            # FNV-1a over sorted (name, shape) pairs
 16   u8      code_bits  = 4
 17   u8      flags      bit0 = packed

Layer table (n_layers entries, variable length)
  u8          name_len
  u8[name_len] name
  u32         rows
  u32         cols
  u32         data_off      # byte offset into code blob
  u32         data_len      # = ceil(rows*cols/2)
  u32         scale_off     # byte offset into fp16 blob
  u32         bias_off      # 0xFFFFFFFF if absent

Code blob      # 2 codes per byte, low nibble first, row-major
fp16 blob      # scale[rows], then bias[rows] per layer
```

**Packing invariant:** `unpack(pack(x)) == x` byte-exact, tested on random and adversarial
(all-0, all-15, alternating) maps.

### 5.4 Human-readable sidecar (`viamap.json`)

```json
{
  "model": "tinyllama_4l",
  "code_bits": 4,
  "layers": [
    {"name": "layers.0.q_proj", "rows": 256, "cols": 256,
     "code_histogram": {"0": 812, "1": 903, "...": 0},
     "scale_mean": 0.0213}
  ]
}
```

---

## 6. Simulator design

Three levels, each must agree with the one above it.

### Level 0 — `reference.py`
Plain fp32 PyTorch forward. Ground truth.

### Level 1 — `quant_ref.py`
Fake-quant: `W → dequant(quant(W))`, everything else fp32. This is the **golden reference**
for the hardware path. Establishes the accuracy cost of quantization alone.

### Level 2 — `rom_sim.py` (the point of the project)

Reads **only** `viamap.bin`. Never opens the checkpoint.

```python
def rom_linear(x, codes, scale, bias):
    # x: fp32[cols], codes: uint8[rows, cols]
    # NO weight tensor exists anywhere in this function
    out = np.zeros(codes.shape[0], dtype=np.float32)
    for r in range(codes.shape[0]):
        acc = 0.0
        for c in range(codes.shape[1]):
            acc += LUT[codes[r, c]](x[c])      # x * (code - 8)
        out[r] = scale[r] * acc + bias[r]
    return out
```

Production version vectorizes to `((codes.astype(np.int16) - 8) @ x) * scale + bias`
and asserts bit-equality against the loop on a sample — so the speedup is proven, not assumed.

**Instrumentation:** count ROM cell activations, product-line reads, and ADC conversions, and
emit them to `bench/results.md`.

### Level 2b — `sram.py`

- **KV cache:** ring buffer of capacity `ctx_max`. Loading a prompt longer than `ctx_max` must
  raise `ContextOverflow`, demonstrating the SRAM limit rather than hiding it.
- **LoRA:** rank-8 adapters on `q_proj`/`v_proj`, stored separately, added at runtime:
  `y += scale * (B @ A) @ x`. Proves the "SRAM recall fabric" story — the frozen ROM is untouched.

### Level 2c — `attention.py`

Softmax, RoPE, LayerNorm, residuals in fp32. Explicitly labelled *compute fabric* in the
accounting, so nobody mistakes them for ROM.

---

## 7. Transistor accounting (`account.py`)

```
Per layer:
  ROM cells        = rows * cols                      * 1.0
  Product drivers  = cols * 16                        / rows   (amortized)
  ADC              = cols * ADC_T (≈600)              / rows
  Sense amp        = cols * 8                         / rows
  Control/wiring   = rows * cols                      * 0.5

Per chip:
  + SRAM (KV + LoRA): 6 T/bit, computed from ctx_max
  + I/O, PCIe, clock, PLL, test
```

Output three configurations:

| Config | Params | ctx | Predicted T/weight | Taalas reference |
|---|---|---|---|---|
| TinyLlama-4L | 6.7M | 2048 | ~2.1 | — |
| Llama-3.1-8B | 8.03B | 8192 | **~6.6** | 6.6 (53B/8.03B) |
| Hypothetical 70B | 70B | 8192 | ~7.2 | — |

**Success = reproducing the 6.6 figure from first principles**, with the breakdown showing where
each transistor goes. If the model doesn't land near 6.6, the accounting is wrong and must be fixed
before publishing.

---

## 8. What success looks like

Success is **not** "it runs." It is four separate, falsifiable claims:

### 8.1 Technical success (must-have)

| # | Claim | Pass criterion |
|---|---|---|
| T1 | Quantization is characterized | 4-bit GPTQ **≤ 10%** ppl; 6-bit GPTQ **≤ 2%** |
| T2 | The map is sufficient | `rom_sim` reproduces `quant_ref` with **max abs diff < 1e-4** |
| T3 | The checkpoint is unnecessary | Delete `model.pt`, run `mt sim` → **still works** |
| T4 | Packing is lossless | `unpack(pack(x)) == x` byte-exact on 3 adversarial maps |
| T5 | Density is explained | Naive model lands at **3.14 T/weight**; quantify the redundancy/ECC/fabric gap to 6.6 |
| T6 | The SRAM limit is visible | Filling the cache raises `ContextOverflow`; window policy evicts oldest |

**T3 is the one that matters.** If the simulator can still find a weight tensor, the demo is a
matmul in costume and proves nothing.

### 8.2 Artifact success

- `make test` green, `make bench` regenerates `results.md` deterministically.
- A GDSII render of one layer showing the 4×4 via sub-grid, with a zoomed inset.
- One figure: **T/weight vs. parameter count**, with the 6.6 point marked.

### 8.3 Career success (Door C)

| Signal | Target |
|---|---|
| Repo published + blog post | 1 each |
| Technical conversations started | **5+** |
| Interviews | **2+** |
| Inbound from a chip/EDA company | 1 |

Realistic timeline: **4 weeks of build, 2 weeks of outreach.** The blog post does the selling;
the tests do the convincing.

### 8.4 Business success (optional, Door A)

- FPGA port of the same map (bitstream instead of vias) running any speed.
- Or: a licensing conversation about the layout/capacitance-balancing code.

### 8.5 What does *not* count as success

- "It compiles" with no equivalence test.
- Accuracy reported without the fp32 baseline next to it.
- A GDSII file that isn't DRC-plausible (overlapping vias, sub-minimum pitch).
- Claiming 1 T/weight while quietly keeping an adder tree per row.

---

## 9. Four-week plan

| Week | Deliverable | Definition of done |
|---|---|---|
| 1 | `quantize.py` + `reference.py` + `quant_ref.py` | T1 passes, perplexity table in `results.md` |
| 2 | `viamap.py` + `rom_sim.py` | T2, T3, T4 pass; `mt sim` runs from `viamap.bin` alone |
| 3 | `layout.py` + `gds.py` + `account.py` | T5, T6 pass; GDSII render + density table |
| 4 | Write-up + publish | Blog post, repo public, 20 outreach messages sent |

---

## 10. Honest limitations (put these in the README)

1. **Not manufacturable.** The layout is a visualization, not a DRC-clean design.
2. **Summation is modeled, not simulated physically.** No charge-sharing, no noise, no sense-amp
   offset. The claim is architectural, not electrical.
3. **One architecture only.** The "generic fabric" is generic only for models with the same
   shape (d_model, heads, GQA ratio). A different shape needs different lower layers — which is
   why Taalas's "2 masks" claim is narrower than the press release implies.
4. **Model lock-in is the real business risk.** The ROM is frozen at tape-out; a new base model
   is a full re-spin.
5. **Patent status.** The architecture is covered by US20250123802A1. This repo is for study and
   for FPGA targets; it is not a commercial mask-ROM implementation.
