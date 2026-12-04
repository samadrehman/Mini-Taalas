"""T6: SRAM recall fabric — KV cache limits and runtime LoRA."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from minitaalas.sim.attention import (  # noqa: E402
    LoRA,
    block_from_weights,
    softmax,
)
from minitaalas.sim.sram import ContextOverflow, KVCache  # noqa: E402

D_MODEL = 32
D_FF = 64
N_HEADS = 4


def make_weights(seed: int = 0):
    rng = np.random.default_rng(seed)
    return {
        "wq": rng.normal(0, 0.1, (D_MODEL, D_MODEL)),
        "wk": rng.normal(0, 0.1, (D_MODEL, D_MODEL)),
        "wv": rng.normal(0, 0.1, (D_MODEL, D_MODEL)),
        "wo": rng.normal(0, 0.1, (D_MODEL, D_MODEL)),
        "w1": rng.normal(0, 0.1, (D_FF, D_MODEL)),
        "w2": rng.normal(0, 0.1, (D_MODEL, D_FF)),
    }


def make_cache(max_ctx: int = 8, policy: str = "error") -> KVCache:
    return KVCache(1, N_HEADS, D_MODEL // N_HEADS, max_ctx, policy=policy)


class TestKVCache(unittest.TestCase):
    def test_capacity_and_bytes(self):
        c = make_cache(16)
        self.assertEqual(c.length, 0)
        expected = 2 * 1 * N_HEADS * 16 * (D_MODEL // N_HEADS) * 2  # fp16
        self.assertEqual(c.nbytes, expected)

    def test_overflow_raises(self):
        c = make_cache(2)
        for _ in range(2):
            c.begin()
            c.write(0, np.zeros((N_HEADS, 8)), np.zeros((N_HEADS, 8)))
            c.end()
        self.assertEqual(c.length, 2)
        with self.assertRaises(ContextOverflow):
            c.begin()

    def test_window_evicts_oldest(self):
        c = make_cache(2, policy="window")
        for t in range(3):
            c.begin()
            k = np.full((N_HEADS, 8), float(t))
            c.write(0, k, k)
            c.end()
        self.assertEqual(c.length, 2)
        K, _ = c.get(0)
        np.testing.assert_allclose(K[:, 0, 0], 1.0)
        np.testing.assert_allclose(K[:, 1, 0], 2.0)

    def test_roundtrip(self):
        c = make_cache(4)
        k = np.arange(N_HEADS * 8, dtype=np.float32).reshape(N_HEADS, 8)
        c.begin()
        c.write(0, k, k)
        c.end()
        K, V = c.get(0)
        self.assertEqual(K.shape, (N_HEADS, 1, 8))
        np.testing.assert_allclose(K[:, 0, :], k, rtol=1e-3)
        np.testing.assert_allclose(V[:, 0, :], k, rtol=1e-3)


class TestLoRA(unittest.TestCase):
    def test_zero_B_is_identity(self):
        rng = np.random.default_rng(1)
        A = rng.normal(0, 0.02, (4, D_MODEL))
        B = np.zeros((D_MODEL, 4))
        x = rng.normal(size=D_MODEL)
        np.testing.assert_allclose(LoRA(A, B)(x), 0.0)

    def test_nonzero_B_changes_output(self):
        blk = block_from_weights(make_weights(), N_HEADS)
        rng = np.random.default_rng(2)
        a, b = rng.normal(size=D_MODEL), rng.normal(size=D_MODEL)

        # Two tokens are required: at t=1, softmax over one element is always 1,
        # so a change to q cannot affect the output.
        c1 = make_cache()
        for tok in (a, b):
            c1.begin()
            base = blk.forward(tok, c1, 0)
            c1.end()

        blk.lora_q = LoRA(
            np.random.default_rng(3).normal(0, 0.02, (4, D_MODEL)),
            np.random.default_rng(4).normal(0, 0.02, (D_MODEL, 4)),
        )
        c2 = make_cache()
        for tok in (a, b):
            c2.begin()
            adapted = blk.forward(tok, c2, 0)
            c2.end()

        self.assertGreater(np.abs(base - adapted).max(), 1e-6)


class TestBlock(unittest.TestCase):
    def test_causality(self):
        """Outputs for a prefix must not depend on later tokens."""
        blk = block_from_weights(make_weights(), N_HEADS)
        rng = np.random.default_rng(5)
        a, b = rng.normal(size=D_MODEL), rng.normal(size=D_MODEL)
        c_tok, d_tok = rng.normal(size=D_MODEL), rng.normal(size=D_MODEL)

        c1, c2 = make_cache(), make_cache()
        for tok in (a, b):
            c1.begin(); y1 = blk.forward(tok, c1, 0); c1.end()
            c2.begin(); y2 = blk.forward(tok, c2, 0); c2.end()
            np.testing.assert_allclose(y1, y2, atol=1e-6)

        c1.begin(); y1 = blk.forward(c_tok, c1, 0); c1.end()
        c2.begin(); y2 = blk.forward(d_tok, c2, 0); c2.end()
        self.assertGreater(np.abs(y1 - y2).max(), 1e-6)

    def test_block_runs_and_is_finite(self):
        blk = block_from_weights(make_weights(), N_HEADS, lora_rank=4)
        c = make_cache()
        x = np.random.default_rng(6).normal(size=D_MODEL)
        c.begin()
        y = blk.forward(x, c, 0)
        c.end()
        self.assertEqual(y.shape, (D_MODEL,))
        self.assertTrue(np.isfinite(y).all())

    def test_softmax_sums_to_one(self):
        x = np.random.default_rng(7).normal(size=(N_HEADS, 5))
        np.testing.assert_allclose(softmax(x).sum(axis=-1), 1.0, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
