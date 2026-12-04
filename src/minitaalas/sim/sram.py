"""SRAM recall fabric: the fixed-size KV cache.

The ROM holds the frozen weights; this is the part that must stay writable.
Its capacity is what "configurable context size" actually means.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class ContextOverflow(RuntimeError):
    """Raised when a prompt exceeds the on-chip KV-cache capacity."""


@dataclass
class KVCache:
    """Per-layer key/value store, fp16, fixed capacity.

    policy="error"  -> raise ContextOverflow when full (the honest default)
    policy="window" -> evict the oldest token (a sliding context window)
    """

    n_layers: int
    n_heads: int
    d_head: int
    max_ctx: int
    dtype: np.dtype = np.float16
    policy: str = "error"

    _k: np.ndarray = field(init=False, repr=False)
    _v: np.ndarray = field(init=False, repr=False)
    _pos: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        shape = (self.n_layers, self.n_heads, self.max_ctx, self.d_head)
        self._k = np.zeros(shape, dtype=self.dtype)
        self._v = np.zeros(shape, dtype=self.dtype)

    # -- lifecycle --------------------------------------------------------- #
    @property
    def length(self) -> int:
        return self._pos

    @property
    def nbytes(self) -> int:
        return int(self._k.nbytes + self._v.nbytes)

    def begin(self) -> None:
        """Reserve a slot for the next token, or raise / evict."""
        if self._pos < self.max_ctx:
            return
        if self.policy == "error":
            raise ContextOverflow(
                f"prompt exceeds KV capacity: {self.max_ctx} tokens"
            )
        # slide the window left by one token
        self._k[:, :, :-1, :] = self._k[:, :, 1:, :]
        self._v[:, :, :-1, :] = self._v[:, :, 1:, :]
        self._pos = self.max_ctx - 1

    def write(self, layer: int, k: np.ndarray, v: np.ndarray) -> None:
        if not 0 <= layer < self.n_layers:
            raise IndexError(f"layer {layer} out of range")
        self._k[layer, :, self._pos, :] = k
        self._v[layer, :, self._pos, :] = v

    def end(self) -> None:
        self._pos += 1

    def get(self, layer: int):
        """Committed tokens only (after end())."""
        return self._slice(layer, self._pos)

    def get_current(self, layer: int):
        """Committed tokens plus the slot just written in this step."""
        return self._slice(layer, min(self._pos + 1, self.max_ctx))

    def _slice(self, layer: int, n: int):
        return (
            self._k[layer, :, :n, :].astype(np.float32),
            self._v[layer, :, :n, :].astype(np.float32),
        )

    def reset(self) -> None:
        self._pos = 0
        self._k.fill(0)
        self._v.fill(0)
