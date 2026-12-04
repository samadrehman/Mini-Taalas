"""A transformer block where every projection runs from a via map.

Attention, softmax, LayerNorm and GELU are the "compute fabric" (fp32).
The four attention projections and the two MLP projections are mask ROM.
LoRA adapters live in SRAM and are added at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from ..config import QuantCfg
from ..viamap import RomLayer, build, rom_linear
from .sram import KVCache


# --------------------------------------------------------------------------- #
# Compute fabric
# --------------------------------------------------------------------------- #
def layer_norm(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5):
    mu = x.mean()
    var = x.var()
    return (x - mu) / np.sqrt(var + eps) * g + b


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


# --------------------------------------------------------------------------- #
# SRAM-resident adapter
# --------------------------------------------------------------------------- #
@dataclass
class LoRA:
    """Low-rank adapter: y += scale * (x @ A^T) @ B^T."""

    A: np.ndarray  # (rank, d_in)
    B: np.ndarray  # (d_out, rank)
    scale: float = 1.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.scale * ((x @ self.A.T) @ self.B.T)


# --------------------------------------------------------------------------- #
# Block
# --------------------------------------------------------------------------- #
@dataclass
class Block:
    d_model: int
    n_heads: int
    wq: RomLayer
    wk: RomLayer
    wv: RomLayer
    wo: RomLayer
    w1: RomLayer
    w2: RomLayer
    ln1_g: np.ndarray
    ln1_b: np.ndarray
    ln2_g: np.ndarray
    ln2_b: np.ndarray
    lora_q: Optional[LoRA] = None
    lora_v: Optional[LoRA] = None

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def forward(self, x: np.ndarray, cache: KVCache, layer: int) -> np.ndarray:
        d = self.d_head

        h = layer_norm(x, self.ln1_g, self.ln1_b)
        q = rom_linear(h, self.wq)
        k = rom_linear(h, self.wk)
        v = rom_linear(h, self.wv)
        if self.lora_q is not None:
            q = q + self.lora_q(h)
        if self.lora_v is not None:
            v = v + self.lora_v(h)

        cache.write(layer, k.reshape(self.n_heads, d), v.reshape(self.n_heads, d))
        K, V = cache.get_current(layer)  # (heads, t+1, d)

        qh = q.reshape(self.n_heads, d)
        scores = np.einsum("hd,htd->ht", qh, K) / np.sqrt(d)
        probs = softmax(scores, axis=-1)
        ctx = np.einsum("ht,htd->hd", probs, V).reshape(self.d_model)

        x = x + rom_linear(ctx, self.wo)
        h2 = layer_norm(x, self.ln2_g, self.ln2_b)
        x = x + rom_linear(gelu(rom_linear(h2, self.w1)), self.w2)
        return x


def block_from_weights(
    weights: Dict[str, np.ndarray],
    n_heads: int,
    cfg: QuantCfg = QuantCfg(),
    lora_rank: int = 0,
    seed: int = 0,
) -> Block:
    """Compile a block: weights -> via map -> ROM layers."""
    vm = build(weights, cfg)
    L = {layer.name: layer for layer in vm.layers}
    d_model = L["wq"].rows

    lora_q = lora_v = None
    if lora_rank:
        rng = np.random.default_rng(seed)
        lora_q = LoRA(
            rng.normal(0, 0.02, (lora_rank, d_model)),
            rng.normal(0, 0.02, (d_model, lora_rank)),
        )
        lora_v = LoRA(
            rng.normal(0, 0.02, (lora_rank, d_model)),
            rng.normal(0, 0.02, (d_model, lora_rank)),
        )

    return Block(
        d_model=d_model,
        n_heads=n_heads,
        wq=L["wq"], wk=L["wk"], wv=L["wv"], wo=L["wo"], w1=L["w1"], w2=L["w2"],
        ln1_g=np.ones(d_model, dtype=np.float32),
        ln1_b=np.zeros(d_model, dtype=np.float32),
        ln2_g=np.ones(d_model, dtype=np.float32),
        ln2_b=np.zeros(d_model, dtype=np.float32),
        lora_q=lora_q,
        lora_v=lora_v,
    )


# --------------------------------------------------------------------------- #
# Whole model
# --------------------------------------------------------------------------- #
@dataclass
class TinyTransformer:
    blocks: List[Block]
    emb: np.ndarray          # (vocab, d_model)
    ln_f_g: np.ndarray
    ln_f_b: np.ndarray
    lm_head: np.ndarray      # (vocab, d_model)

    def step(self, token: int, cache: KVCache) -> np.ndarray:
        cache.begin()
        x = self.emb[token].astype(np.float32)
        for i, blk in enumerate(self.blocks):
            x = blk.forward(x, cache, i)
        cache.end()
        return x

    def logits(self, x: np.ndarray) -> np.ndarray:
        return self.lm_head @ layer_norm(x, self.ln_f_g, self.ln_f_b)
