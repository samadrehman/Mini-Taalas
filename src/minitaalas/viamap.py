"""Via-map construction, packing, layout, and the ROM dataflow."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .config import QuantCfg
from .quantize import quantize

MAGIC = b"VIAMAP\x01\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIBB")   # 18 bytes
LAYER = struct.Struct("<IIIIII")     # 24 bytes


# --------------------------------------------------------------------------- #
# Core data structures
# --------------------------------------------------------------------------- #
@dataclass
class RomLayer:
    name: str
    rows: int
    cols: int
    codes: np.ndarray                 # uint8[rows, cols], 0..15
    scale: np.ndarray                 # float32[rows]
    bias: Optional[np.ndarray] = None

    def __post_init__(self):
        self.codes = np.ascontiguousarray(self.codes, dtype=np.uint8)
        self.scale = np.ascontiguousarray(self.scale, dtype=np.float32).reshape(-1)
        assert self.codes.shape == (self.rows, self.cols), (
            f"{self.name}: codes {self.codes.shape} != {(self.rows, self.cols)}"
        )
        assert self.scale.shape == (self.rows,), f"{self.name}: scale shape"


@dataclass
class ViaMap:
    layers: List[RomLayer] = field(default_factory=list)
    model_hash: int = 0
    code_bits: int = 4

    @property
    def n_weights(self) -> int:
        return sum(l.rows * l.cols for l in self.layers)


def _fnv1a(weights: Dict[str, np.ndarray]) -> int:
    h = 0x811C9DC5
    for name in sorted(weights):
        payload = name.encode("utf-8") + str(weights[name].shape).encode("ascii")
        for byte in payload:
            h ^= byte
            h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def build(weights: Dict[str, np.ndarray], cfg: QuantCfg = QuantCfg()) -> ViaMap:
    """Compile a dict of weight matrices into a via map."""
    layers = []
    for name, W in weights.items():
        codes, scale = quantize(W, cfg)
        layers.append(
            RomLayer(name, codes.shape[0], codes.shape[1], codes, scale.reshape(-1))
        )
    return ViaMap(layers=layers, model_hash=_fnv1a(weights), code_bits=cfg.bits)


# --------------------------------------------------------------------------- #
# Packing: 2 codes per byte, low nibble first, row-major
# --------------------------------------------------------------------------- #
def pack_codes(codes: np.ndarray) -> bytes:
    flat = np.asarray(codes, dtype=np.uint8).reshape(-1)
    if flat.size % 2:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)])
    lo = flat[0::2] & 0x0F
    hi = flat[1::2] & 0x0F
    return (lo | (hi << 4)).astype(np.uint8).tobytes()


def unpack_codes(buf: bytes, rows: int, cols: int) -> np.ndarray:
    n = rows * cols
    b = np.frombuffer(buf, dtype=np.uint8)
    out = np.empty(b.size * 2, dtype=np.uint8)
    out[0::2] = b & 0x0F
    out[1::2] = (b >> 4) & 0x0F
    return out[:n].reshape(rows, cols)


def save(vm: ViaMap, path: str) -> None:
    names = [l.name.encode("utf-8") for l in vm.layers]
    datas = [pack_codes(l.codes) for l in vm.layers]
    scales = [l.scale.astype(np.float16).tobytes() for l in vm.layers]

    table_size = sum(1 + len(n) + LAYER.size for n in names)
    off = HEADER.size + table_size

    entries = []
    for layer, name, data, scale in zip(vm.layers, names, datas, scales):
        data_off = off
        off += len(data)
        scale_off = off
        off += len(scale)
        entries.append(
            struct.pack("<B", len(name))
            + name
            + LAYER.pack(layer.rows, layer.cols, data_off, len(data), scale_off, 0xFFFFFFFF)
        )

    header = HEADER.pack(MAGIC, VERSION, len(vm.layers), vm.model_hash, vm.code_bits, 0)
    # Offsets are interleaved (data, scale per layer), so the body must be too.
    body = b"".join(d + s for d, s in zip(datas, scales))
    with open(path, "wb") as f:
        f.write(header)
        f.write(b"".join(entries))
        f.write(body)


def load(path: str) -> ViaMap:
    with open(path, "rb") as f:
        buf = f.read()

    magic, version, n_layers, model_hash, bits, _flags = HEADER.unpack_from(buf, 0)
    if magic != MAGIC:
        raise ValueError(f"bad magic: {magic!r}")
    if version != VERSION:
        raise ValueError(f"unsupported version: {version}")

    pos = HEADER.size
    layers = []
    for _ in range(n_layers):
        (name_len,) = struct.unpack_from("<B", buf, pos)
        pos += 1
        name = buf[pos:pos + name_len].decode("utf-8")
        pos += name_len
        rows, cols, data_off, data_len, scale_off, _bias_off = LAYER.unpack_from(buf, pos)
        pos += LAYER.size

        codes = unpack_codes(buf[data_off:data_off + data_len], rows, cols)
        scale = np.frombuffer(buf[scale_off:scale_off + rows * 2], dtype=np.float16).astype(np.float32)
        layers.append(RomLayer(name, rows, cols, codes, scale))

    return ViaMap(layers=layers, model_hash=model_hash, code_bits=bits)


# --------------------------------------------------------------------------- #
# The dataflow: LUT + gather + column sum. No weight tensor anywhere.
# --------------------------------------------------------------------------- #
def lut_products(x: np.ndarray, bits: int = 4) -> np.ndarray:
    """products[k, c] = x[c] * (k - 2**(bits-1))  -> shape (16, cols)."""
    x = np.asarray(x, dtype=np.float32)
    k = np.arange(1 << bits, dtype=np.float32) - float(1 << (bits - 1))
    return k[:, None] * x[None, :]


def rom_linear(x: np.ndarray, layer: RomLayer, bits: int = 4) -> np.ndarray:
    """Inference from the via map only: no weights exist in this function."""
    codes = layer.codes
    rows, cols = codes.shape
    products = lut_products(x, bits)                      # (16, cols)
    picked = products[codes, np.arange(cols)[None, :]]    # (rows, cols)
    acc = picked.sum(axis=1)                              # column-bus summation
    y = acc * layer.scale
    if layer.bias is not None:
        y = y + layer.bias
    return y


def rom_linear_loop(x: np.ndarray, layer: RomLayer, bits: int = 4) -> np.ndarray:
    """Reference loop, used only to prove the vectorized path is bit-equal."""
    codes = layer.codes
    rows, cols = codes.shape
    offset = 1 << (bits - 1)
    out = np.zeros(rows, dtype=np.float32)
    for r in range(rows):
        acc = np.float32(0.0)
        for c in range(cols):
            acc += np.float32(x[c]) * np.float32(int(codes[r, c]) - offset)
        out[r] = layer.scale[r] * acc
        if layer.bias is not None:
            out[r] += layer.bias[r]
    return out


def rom_forward(x: np.ndarray, layers: List[RomLayer], bits: int = 4) -> np.ndarray:
    for layer in layers:
        x = rom_linear(x, layer, bits)
    return x
