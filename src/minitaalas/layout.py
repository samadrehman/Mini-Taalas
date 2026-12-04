"""Physical layout: one weight cell is a 4x4 grid of possible via positions.

The transistor is identical for every code; only the via location changes.
That is what makes a two-mask re-spin possible.
"""

from __future__ import annotations

PITCH_X = 1.0
PITCH_Y = 1.0
SUBPITCH = 0.22
CELL = 0.82
VIA = 0.10

# Centre the 3*SUBPITCH-wide via grid inside the cell, leaving an even margin.
MARGIN = (CELL - 3 * SUBPITCH) / 2


def via_coords(row: int, col: int, code: int):
    """Logical (row, col, code) -> physical (x, y) of the via centre."""
    dx = MARGIN + (code & 0b11) * SUBPITCH
    dy = MARGIN + ((code >> 2) & 0b11) * SUBPITCH
    return col * PITCH_X + dx, row * PITCH_Y + dy


def via_grid(row: int, col: int):
    """All 16 candidate via positions for one cell, code order."""
    return [via_coords(row, col, k) for k in range(16)]
