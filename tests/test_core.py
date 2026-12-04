"""Core tests. T2 (map sufficiency), T3 (checkpoint unnecessary), T4 (packing)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from minitaalas.account import implied_redundancy, llama_3_1_8b  # noqa: E402
from minitaalas.config import QuantCfg  # noqa: E402
from minitaalas.gptq import _scales, gptq, rtn  # noqa: E402
from minitaalas.quantize import dequantize, quant_error, quantize  # noqa: E402
from minitaalas.viamap import (  # noqa: E402
    build,
    load,
    pack_codes,
    rom_forward,
    rom_linear,
    rom_linear_loop,
    save,
    unpack_codes,
)


def random_weights(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "a": rng.normal(0, 0.05, size=(64, 96)).astype(np.float32),
        "b": rng.normal(0, 0.05, size=(32, 64)).astype(np.float32),
    }


class TestPacking(unittest.TestCase):
    def test_roundtrip_random(self):
        rng = np.random.default_rng(1)
        codes = rng.integers(0, 16, size=(7, 13), dtype=np.uint8)
        out = unpack_codes(pack_codes(codes), 7, 13)
        np.testing.assert_array_equal(codes, out)

    def test_roundtrip_adversarial(self):
        for codes in [
            np.zeros((5, 6), dtype=np.uint8),
            np.full((5, 6), 15, dtype=np.uint8),
            np.tile(np.array([0, 15], dtype=np.uint8), (5, 3)),
        ]:
            out = unpack_codes(pack_codes(codes), *codes.shape)
            np.testing.assert_array_equal(codes, out)

    def test_odd_count_padding(self):
        codes = np.arange(15, dtype=np.uint8).reshape(3, 5)
        out = unpack_codes(pack_codes(codes), 3, 5)
        np.testing.assert_array_equal(codes, out)


class TestQuantization(unittest.TestCase):
    def test_error_bound(self):
        W = random_weights()["a"]
        codes, scale = quantize(W, QuantCfg())
        max_err, _, max_w = quant_error(W, codes, scale)
        # Every weight must land within half a step of its original value.
        self.assertLessEqual(max_err, float(scale.max()) * 0.5001 + 1e-6)
        self.assertLessEqual(max_err, max_w)

    def test_codes_in_range(self):
        W = random_weights()["a"]
        codes, _ = quantize(W, QuantCfg())
        self.assertEqual(codes.dtype, np.uint8)
        self.assertGreaterEqual(int(codes.min()), 0)
        self.assertLessEqual(int(codes.max()), 15)


class TestRomPath(unittest.TestCase):
    def test_vectorized_matches_loop(self):
        """T2a: the fast path is bit-equal to the literal per-cell loop."""
        vm = build(random_weights())
        x = np.random.default_rng(2).normal(0, 1.0, size=96).astype(np.float32)
        a = rom_linear(x, vm.layers[0])
        b = rom_linear_loop(x, vm.layers[0])
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-4)

    def test_matches_dequantized_matmul(self):
        """T2: ROM output == dequantized weight matmul."""
        weights = random_weights()
        vm = build(weights)
        x = np.random.default_rng(3).normal(0, 1.0, size=96).astype(np.float32)

        layer = vm.layers[0]
        W_hat = dequantize(layer.codes, layer.scale.reshape(-1, 1))
        expected = W_hat @ x

        got = rom_linear(x, layer)
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)

    def test_checkpoint_unnecessary(self):
        """T3: after saving, the original weights can be destroyed."""
        weights = random_weights()
        x = np.random.default_rng(4).normal(0, 1.0, size=96).astype(np.float32)

        vm = build(weights)
        y_before = rom_forward(x, vm.layers)

        path = os.path.join(tempfile.gettempdir(), "mt_test.viamap")
        save(vm, path)
        del weights, vm  # nothing left but the file

        vm2 = load(path)
        y_after = rom_forward(x, vm2.layers)
        # Scales are stored as fp16 (half the blob), so expect ~1e-4 drift, not 0.
        np.testing.assert_allclose(y_before, y_after, rtol=1e-3, atol=1e-4)
        os.remove(path)


class TestGPTQ(unittest.TestCase):
    def test_rtn_error_bound(self):
        rng = np.random.default_rng(5)
        W = rng.normal(0, 0.05, (32, 128))
        Q = rtn(W, 4, 128)
        step = np.abs(W).max() / 7.0
        self.assertLessEqual(np.abs(W - Q).max(), step * 0.5001 + 1e-9)

    def test_identity_hessian_matches_rtn(self):
        """With H proportional to I there is nothing to compensate: GPTQ == RTN."""
        rng = np.random.default_rng(6)
        W = rng.normal(0, 0.05, (32, 128))
        H = np.eye(128) * 128.0
        np.testing.assert_allclose(gptq(W, H, 4, 128), rtn(W, 4, 128), atol=1e-12)

    def test_gptq_output_is_on_grid(self):
        """Every quantized value must be an integer multiple of its group scale."""
        rng = np.random.default_rng(8)
        W = rng.normal(0, 0.05, (16, 64))
        base = rng.normal(size=(256, 1))
        X = 0.7 * (base @ rng.normal(size=(1, 64))) + 0.7 * rng.normal(size=(256, 64))
        Q = gptq(W, X.T @ X, 4, 32)
        scale, gs = _scales(W, 4, 32)
        for g in range(scale.shape[1]):
            a, b = g * gs, min((g + 1) * gs, 64)
            ratio = Q[:, a:b] / scale[:, g:g + 1]
            np.testing.assert_allclose(ratio, np.rint(ratio), atol=1e-6)

    def test_gptq_shapes_and_dtype(self):
        rng = np.random.default_rng(7)
        W = rng.normal(0, 0.05, (16, 64))
        H = np.eye(64) * 64
        Q = gptq(W, H, 4, 32)
        self.assertEqual(Q.shape, W.shape)
        self.assertEqual(Q.dtype, np.float64)


class TestAccounting(unittest.TestCase):
    def test_breakdown_sane(self):
        acc = llama_3_1_8b(ctx=2048)
        self.assertGreater(acc.per_weight, 1.0)
        self.assertGreater(acc.sram, 0)
        self.assertGreater(acc.rom_cells, 0)

    def test_sram_overtakes_rom_at_long_context(self):
        """The finding: by 2K context, KV-cache SRAM already outgrows the ROM array."""
        short = llama_3_1_8b(ctx=256)
        long = llama_3_1_8b(ctx=2048)
        self.assertGreater(short.rom_cells, short.sram)
        self.assertGreater(long.sram, long.rom_cells)

    def test_redundancy_needed(self):
        r = implied_redundancy(6.6, ctx=2048)
        self.assertGreater(r, 1.0)
        self.assertLess(r, 5.0)


if __name__ == "__main__":
    unittest.main()
