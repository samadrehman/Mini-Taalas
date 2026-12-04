"""GPTQ and RTN weight-only quantization for Linear / Conv1D layers.

Operates on numpy arrays in (out_features, in_features) orientation.

Group-wise quantization (groupsize=128 by default) is the single biggest
accuracy lever at 4 bits: each group of input channels gets its own scale.
"""

from __future__ import annotations

import numpy as np


def _scales(W: np.ndarray, bits: int, groupsize: int):
    """Per-output-channel, per-group symmetric scales. Returns (out, n_groups)."""
    out, inc = W.shape
    if groupsize <= 0 or groupsize >= inc:
        groupsize = inc
    n_groups = (inc + groupsize - 1) // groupsize

    pad = n_groups * groupsize - inc
    Wp = np.pad(W, ((0, 0), (0, pad))) if pad else W
    amax = np.abs(Wp.reshape(out, n_groups, groupsize)).max(axis=2)

    qmax = (1 << (bits - 1)) - 1
    scale = np.where(amax == 0.0, 1.0, amax / qmax)
    return scale, groupsize


def _q(w: np.ndarray, scale: np.ndarray, bits: int) -> np.ndarray:
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    return np.clip(np.rint(w / scale), qmin, qmax) * scale


def rtn(W: np.ndarray, bits: int = 4, groupsize: int = 128) -> np.ndarray:
    """Round-to-nearest with per-group, per-output-channel scales."""
    W = np.asarray(W, dtype=np.float64)
    scale, gs = _scales(W, bits, groupsize)
    out, inc = W.shape
    Q = np.empty_like(W)
    for g in range(scale.shape[1]):
        a, b = g * gs, min((g + 1) * gs, inc)
        Q[:, a:b] = _q(W[:, a:b], scale[:, g:g + 1], bits)
    return Q


def gptq(
    W: np.ndarray,
    H: np.ndarray,
    bits: int = 4,
    groupsize: int = 128,
    blocksize: int = 128,
    percdamp: float = 0.01,
) -> np.ndarray:
    """GPTQ (Frantar et al. 2022) with group-wise, per-output-channel scales."""
    W = np.array(W, dtype=np.float64, copy=True)
    out, inc = W.shape
    scale, gs = _scales(W, bits, groupsize)

    H = np.array(H, dtype=np.float64, copy=True)
    dead = np.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    H += percdamp * np.mean(np.diag(H)) * np.eye(inc)
    Hinv = np.linalg.cholesky(np.linalg.inv(H)).T

    Q = np.zeros_like(W)
    for i1 in range(0, inc, blocksize):
        i2 = min(i1 + blocksize, inc)
        W1 = W[:, i1:i2].copy()
        E1 = np.zeros_like(W1)
        H1 = Hinv[i1:i2, i1:i2]

        for i in range(i2 - i1):
            col = i1 + i
            w = W1[:, i]
            q = _q(w, scale[:, col // gs], bits)
            Q[:, col] = q
            E1[:, i] = (w - q) / H1[i, i]
            if i + 1 < (i2 - i1):
                W1[:, i + 1:] -= np.outer(E1[:, i], H1[i, i + 1:])

        if i2 < inc:
            W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]

    return Q
