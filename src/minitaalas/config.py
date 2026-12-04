"""Configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QuantCfg:
    """4-bit offset-binary, per-output-channel quantization."""

    bits: int = 4
    per_channel: bool = True
    method: str = "rtn"  # "rtn" | "gptq" | "qat"

    @property
    def qmin(self) -> int:
        return -(1 << (self.bits - 1))

    @property
    def qmax(self) -> int:
        return (1 << (self.bits - 1)) - 1

    @property
    def levels(self) -> int:
        return 1 << self.bits


@dataclass(frozen=True)
class ChipCfg:
    """Physical cost model for the transistor accounting."""

    adc_transistors: int = 600
    sense_amp_transistors: int = 8
    control_per_weight: float = 0.5
    sram_transistors_per_bit: int = 6
    io_transistors: float = 2e8
    redundancy: float = 1.0
