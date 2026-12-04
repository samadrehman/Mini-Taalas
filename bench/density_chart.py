"""Density chart: transistors per weight vs context length.

    python bench/density_chart.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from minitaalas.account import llama_3_1_8b  # noqa: E402

OUT = os.path.join(ROOT, "bench", "out")


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ctxs = np.unique(
        np.concatenate([np.linspace(256, 16384, 120), [1276.0, 2048.0]])
    ).astype(int)

    rows = [llama_3_1_8b(ctx=int(c)) for c in ctxs]
    n = np.array([r.n_params for r in rows])
    rom = np.array([r.rom_cells for r in rows]) / n
    ctrl = np.array([r.control for r in rows]) / n
    sram = np.array([r.sram for r in rows]) / n
    other = np.array([(r.drivers + r.adc + r.sense + r.io) for r in rows]) / n

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    ax.stackplot(
        ctxs, rom, ctrl, other, sram,
        labels=["ROM cells (1.0)", "control / wiring", "ADC, drivers, I/O", "KV-cache SRAM"],
        colors=["#2b6cb0", "#63b3ed", "#cbd5e0", "#e53e3e"],
        alpha=0.9,
    )

    ax.axhline(6.6, ls="--", lw=1.2, color="black")
    ax.text(3600, 6.72, "Taalas HC1: 53B / 8.03B = 6.6 T/weight",
            fontsize=9, ha="left", va="bottom")

    crossover = 2048.0 / 1.605
    ax.axvline(crossover, ls=":", lw=1.2, color="#e53e3e")
    ax.text(
        crossover * 1.08, 2.35, f"SRAM > ROM\nat ~{crossover:.0f} tokens",
        fontsize=8, color="#e53e3e", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85),
    )

    ax.set_xscale("log", base=2)
    ax.set_xlabel("context length (tokens)")
    ax.set_ylabel("transistors per weight")
    ax.set_title("Why long context is expensive: KV-cache SRAM vs the ROM array\n"
                 "(Llama-3.1-8B shape, 32 layers, GQA 8 KV heads)")
    ax.set_ylim(0, 7.2)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.25, lw=0.4)

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "density.png")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

    print(f"png: {path}  ({os.path.getsize(path):,} bytes)")
    for c in (512, 2048, 8192):
        a = llama_3_1_8b(ctx=c)
        print(f"ctx={c:>5}: total {a.per_weight:.2f} T/w   "
              f"rom {a.rom_cells / a.n_params:.2f}   sram {a.sram / a.n_params:.2f}")


if __name__ == "__main__":
    main()
