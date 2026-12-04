"""T5: layout, GDSII emission, and the density model."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from minitaalas.account import llama_3_1_8b  # noqa: E402
from minitaalas.layout import CELL, via_coords, via_grid  # noqa: E402
from minitaalas.viamap import build  # noqa: E402

HAS_GDS = importlib.util.find_spec("gdstk") is not None


class TestLayout(unittest.TestCase):
    def test_sixteen_distinct_positions(self):
        pts = {via_coords(0, 0, k) for k in range(16)}
        self.assertEqual(len(pts), 16)

    def test_positions_inside_cell(self):
        for gx, gy in via_grid(3, 5):
            self.assertGreaterEqual(gx, 5.0)
            self.assertLessEqual(gx, 5.0 + CELL)
            self.assertGreaterEqual(gy, 3.0)
            self.assertLessEqual(gy, 3.0 + CELL)


class TestDensity(unittest.TestCase):
    def test_monotonic_in_context(self):
        totals = [llama_3_1_8b(ctx=c).per_weight for c in (256, 1024, 4096, 16384)]
        self.assertEqual(totals, sorted(totals))

    def test_context_ceiling(self):
        """The 6.6 budget is exhausted near 6.5K tokens under this model."""
        ceiling = None
        for ctx in range(500, 20000, 100):
            if llama_3_1_8b(ctx=ctx).per_weight >= 6.6:
                ceiling = ctx
                break
        self.assertIsNotNone(ceiling)
        self.assertTrue(4000 <= ceiling <= 9000, ceiling)


@unittest.skipUnless(HAS_GDS, "gdstk not installed")
class TestGDS(unittest.TestCase):
    def test_writes_gds(self):
        from minitaalas.gds import write_gds

        rng = np.random.default_rng(0)
        vm = build({"a": rng.normal(0, 0.05, (8, 8))})
        path = os.path.join(tempfile.gettempdir(), "mt_layout.gds")
        write_gds(vm.layers[0], path, rows=4, cols=4)
        self.assertGreater(os.path.getsize(path), 1000)
        os.remove(path)

    def test_gds_reads_back_with_three_layers(self):
        """The file must be valid GDSII, not just bytes on disk."""
        import gdstk

        from minitaalas.gds import write_gds

        rng = np.random.default_rng(1)
        vm = build({"a": rng.normal(0, 0.05, (8, 8))})
        path = os.path.join(tempfile.gettempdir(), "mt_layout_rt.gds")
        write_gds(vm.layers[0], path, rows=4, cols=4)

        lib = gdstk.read_gds(path)
        polys = lib.cells[0].polygons
        by_layer = {}
        for p in polys:
            by_layer[p.layer] = by_layer.get(p.layer, 0) + 1

        # 16 cells -> 16 pads, 16 vias, 16 stubs
        self.assertEqual(by_layer, {1: 16, 2: 16, 3: 16})
        os.remove(path)


if __name__ == "__main__":
    unittest.main()
