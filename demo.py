"""End-to-end demo: compile -> save -> load -> run from the via map alone."""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from minitaalas.account import implied_redundancy, llama_3_1_8b  # noqa: E402
from minitaalas.quantize import dequantize  # noqa: E402
from minitaalas.viamap import (  # noqa: E402
    build,
    load,
    rom_forward,
    rom_linear,
    save,
)


def main() -> None:
    rng = np.random.default_rng(0)

    # A tiny "model": two linear layers. Replace with a real transformer later.
    weights = {
        "layers.0.proj": rng.normal(0, 0.05, size=(64, 96)).astype(np.float32),
        "layers.1.proj": rng.normal(0, 0.05, size=(32, 64)).astype(np.float32),
    }
    x = rng.normal(0, 1.0, size=(96,)).astype(np.float32)

    # --- golden reference: fp32 + fake-quant ------------------------------- #
    y_fp32 = rom_forward(x, _fake_layers(weights))

    # --- compile ------------------------------------------------------------ #
    vm = build(weights)
    tmp = os.path.join(tempfile.gettempdir(), "minitaalas_demo.viamap")
    save(vm, tmp)
    print(f"wrote {tmp}  ({os.path.getsize(tmp)} bytes, {vm.n_weights} weights)")

    # --- prove the checkpoint is unnecessary -------------------------------- #
    del weights
    vm2 = load(tmp)
    y_rom = rom_forward(x, vm2.layers)

    diff = float(np.abs(y_fp32 - y_rom).max())
    print(f"max |fp32 - rom| = {diff:.3e}")
    assert diff < 1e-3, "ROM path diverges from the reference"

    # --- density ------------------------------------------------------------ #
    print()
    acc = llama_3_1_8b(ctx=2048)
    print(acc.table())
    print()
    print(f"implied redundancy to reach 6.6 T/weight: {implied_redundancy():.2f}x")


def _fake_layers(weights):
    """Build dequantized float layers for the fp32 reference path."""
    from minitaalas.config import QuantCfg
    from minitaalas.quantize import quantize
    from minitaalas.viamap import RomLayer

    out = []
    for name, W in weights.items():
        codes, scale = quantize(W, QuantCfg())
        out.append(
            RomLayer(name, W.shape[0], W.shape[1], codes, scale.reshape(-1))
        )
    return out


if __name__ == "__main__":
    main()
