"""ROM-only inference path (re-exported for convenience)."""

from ..viamap import rom_forward, rom_linear, rom_linear_loop  # noqa: F401

__all__ = ["rom_linear", "rom_forward", "rom_linear_loop"]
