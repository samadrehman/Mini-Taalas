"""Render a via map to GDSII + PNG.

    python bench/gds_render.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from minitaalas.gds import plot_layer, write_gds  # noqa: E402
from minitaalas.viamap import build  # noqa: E402

OUT = os.path.join(ROOT, "bench", "out")


def main() -> None:
    rng = np.random.default_rng(0)
    d = 128
    weights = {"proj": rng.normal(0, 0.05, (d, d))}
    vm = build(weights)
    layer = vm.layers[0]

    os.makedirs(OUT, exist_ok=True)
    gds_path = os.path.join(OUT, "via_grid.gds")
    png_path = os.path.join(OUT, "via_grid.png")

    write_gds(layer, gds_path, rows=8, cols=8)
    plot_layer(
        layer,
        png_path,
        rows=8,
        cols=8,
        title="Mini-Taalas: 4-bit weights as via positions (mask-ROM recall fabric)",
    )

    print(f"gds: {gds_path}  ({os.path.getsize(gds_path):,} bytes)")
    print(f"png: {png_path}  ({os.path.getsize(png_path):,} bytes)")
    print(f"cells: 64, distinct codes: {len(np.unique(layer.codes[:8, :8]))}")


if __name__ == "__main__":
    main()
