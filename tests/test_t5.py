"""T5: layout, GDSII emission, and the density model."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from minitaalas.account import (  # noqa: E402
    HBM_BANDWIDTH,
    gap_scenarios,
    implied_context,
    kv_bytes_per_token,
    kv_read_bandwidth,
    llama_3_1_8b,
    max_context_for_bandwidth,
)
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


class TestKVBandwidth(unittest.TestCase):
    def test_bytes_per_token(self):
        """Llama-3.1-8B fp16 KV: 2 x 32 x 8 x 128 x 2 = 128 KiB per token."""
        self.assertEqual(kv_bytes_per_token(), 131072)

    def test_bandwidth_linear_in_context(self):
        a = kv_read_bandwidth(2048, 17000)
        b = kv_read_bandwidth(4096, 17000)
        self.assertAlmostEqual(b / a, 2.0, places=9)

    def test_offdie_is_infeasible_at_8k(self):
        """At 17k tok/s, 8K context needs >2 B200s of bandwidth for KV alone."""
        bw = kv_read_bandwidth(8192, 17000)
        self.assertGreater(bw, 2 * HBM_BANDWIDTH["B200 (HBM3e)"])

    def test_single_b200_sustains_under_4k_tokens(self):
        ctx = max_context_for_bandwidth(HBM_BANDWIDTH["B200 (HBM3e)"], 17000)
        self.assertLess(ctx, 4096)


class TestGap(unittest.TestCase):
    def test_ecc_and_spares_are_not_enough(self):
        """ECC + spares closes ~13% of the gap, not most of it."""
        rows = {name: frac for name, _, frac in gap_scenarios(6.6)}
        self.assertLess(rows["ECC + spares (1.44x array)"], 0.20)

    def test_two_transistor_cell_still_falls_short(self):
        """Even a 2 T cell plus ECC plus spares leaves > 1.5 T/weight unexplained."""
        rows = {name: total for name, total, _ in gap_scenarios(6.6)}
        self.assertLess(rows["2 T + ECC + spares"], 6.6 - 1.0)

    def test_cache_explains_the_target(self):
        """A larger on-die cache closes the gap with no overhead at all."""
        rows = {name: frac for name, _, frac in gap_scenarios(6.6)}
        cache_row = next(v for k, v in rows.items() if k.startswith("cache at"))
        self.assertAlmostEqual(cache_row, 1.0, places=2)

    def test_implied_context_is_plausible(self):
        ctx = implied_context(6.6)
        self.assertTrue(6000 <= ctx <= 7000, ctx)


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
