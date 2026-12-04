"""Transistor / area accounting for a mask-ROM inference chip."""

from __future__ import annotations

from dataclasses import dataclass

from .config import ChipCfg


@dataclass
class Accounting:
    n_params: float
    rom_cells: float
    control: float
    drivers: float
    adc: float
    sense: float
    sram: float
    io: float
    total: float
    per_weight: float

    def table(self) -> str:
        rows = [
            ("ROM cells (1 T/weight)", self.rom_cells),
            ("Control / wiring", self.control),
            ("Product-line drivers", self.drivers),
            ("ADC (amortized)", self.adc),
            ("Sense amps", self.sense),
            ("KV-cache SRAM", self.sram),
            ("I/O, PCIe, PLL, test", self.io),
        ]
        out = [f"{'component':<28}{'transistors':>16}{'T/weight':>10}"]
        out.append("-" * 54)
        for name, val in rows:
            out.append(f"{name:<28}{val:>16,.0f}{val / self.n_params:>10.3f}")
        out.append("-" * 54)
        out.append(f"{'TOTAL':<28}{self.total:>16,.0f}{self.per_weight:>10.3f}")
        return "\n".join(out)


def account(
    n_params: float,
    n_layers: int,
    d_model: int,
    n_kv_heads: int,
    d_head: int,
    ctx: int,
    cfg: ChipCfg = ChipCfg(),
) -> Accounting:
    """Estimate transistors for a ROM-based chip.

    The KV-cache SRAM term is the one people forget: at long context it rivals
    the ROM array itself, which is why "configurable context" is really a
    question of how much SRAM you bought.
    """
    rom = n_params * 1.0
    control = n_params * cfg.control_per_weight

    drivers = n_layers * d_model * (1 << 4)
    adc = n_layers * d_model * cfg.adc_transistors
    sense = n_layers * d_model * cfg.sense_amp_transistors

    kv_bits = 2 * n_layers * n_kv_heads * d_head * ctx * 16  # fp16 KV cache
    sram = kv_bits * cfg.sram_transistors_per_bit

    io = cfg.io_transistors
    total = (rom + control + drivers + adc + sense + sram + io) * cfg.redundancy
    return Accounting(
        n_params=n_params,
        rom_cells=rom,
        control=control,
        drivers=drivers,
        adc=adc,
        sense=sense,
        sram=sram,
        io=io,
        total=total,
        per_weight=total / n_params,
    )


def llama_3_1_8b(ctx: int = 2048, cfg: ChipCfg = ChipCfg()) -> Accounting:
    """Reference configuration: Llama-3.1-8B, 32 layers, GQA 8 KV heads."""
    return account(
        n_params=8.03e9,
        n_layers=32,
        d_model=4096,
        n_kv_heads=8,
        d_head=128,
        ctx=ctx,
        cfg=cfg,
    )


def implied_redundancy(target_t_per_w: float = 6.6, ctx: int = 2048) -> float:
    """What redundancy factor would be needed to hit Taalas's 6.6 T/weight?"""
    base = llama_3_1_8b(ctx=ctx, cfg=ChipCfg(redundancy=1.0))
    return target_t_per_w / base.per_weight


# --------------------------------------------------------------------------- #
# KV-cache bandwidth: the constraint an off-die cache would hit
# --------------------------------------------------------------------------- #
# Reference package bandwidths, bytes/s (vendor figures).
HBM_BANDWIDTH = {
    "H100 SXM (HBM3)": 3.35e12,
    "H200 (HBM3e)": 4.8e12,
    "B200 (HBM3e)": 8.0e12,
}


def kv_bytes_per_token(
    n_layers: int = 32,
    n_kv_heads: int = 8,
    d_head: int = 128,
    nbytes: int = 2,
) -> int:
    """K and V for every layer, one token. fp16 by default."""
    return 2 * n_layers * n_kv_heads * d_head * nbytes


def kv_read_bandwidth(ctx: int, tok_s: float, **shape) -> float:
    """Bytes/s needed to stream the whole cache once per generated token."""
    return kv_bytes_per_token(**shape) * ctx * tok_s


def max_context_for_bandwidth(bandwidth: float, tok_s: float, **shape) -> float:
    """Context a given memory bandwidth can sustain at a token rate."""
    return bandwidth / (kv_bytes_per_token(**shape) * tok_s)
