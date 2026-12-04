"""Weight quantization: fp32 -> 4-bit offset-binary codes + per-row scales."""

from __future__ import annotations

import numpy as np

from .config import QuantCfg


def quantize(W: np.ndarray, cfg: QuantCfg = QuantCfg()):
    """Quantize a weight matrix.

    Returns
    -------
    codes : uint8[rows, cols]  values in [0, 2**bits - 1]
    scale : float32[rows, 1] (per-channel) or float32 scalar-ish (per-tensor)

    Encoding is offset binary: code = q - qmin, so code 0 == qmin (-8 at 4 bits).
    This keeps the 16-product LUT independent of the scale.
    """
    W = np.asarray(W, dtype=np.float32)
    if W.ndim == 1:
        W = W[None, :]

    if cfg.per_channel:
        amax = np.abs(W).max(axis=1, keepdims=True)
    else:
        amax = np.abs(W).max()

    # Avoid division by zero for all-zero rows.
    scale = np.where(amax == 0.0, 1.0, amax / cfg.qmax).astype(np.float32)

    q = np.clip(np.rint(W / scale), cfg.qmin, cfg.qmax).astype(np.int8)
    codes = (q.astype(np.int16) - cfg.qmin).astype(np.uint8)
    return codes, scale


def dequantize(codes: np.ndarray, scale: np.ndarray, bits: int = 4) -> np.ndarray:
    """Inverse of quantize() for reference comparisons."""
    offset = 1 << (bits - 1)
    return (codes.astype(np.float32) - offset) * scale


def quant_error(W: np.ndarray, codes: np.ndarray, scale: np.ndarray, bits: int = 4):
    """Return (max_abs_error, mean_abs_error, max_abs_weight)."""
    W = np.asarray(W, dtype=np.float32)
    if W.ndim == 1:
        W = W[None, :]
    W_hat = dequantize(codes, scale, bits)
    err = np.abs(W - W_hat)
    return float(err.max()), float(err.mean()), float(np.abs(W).max())
