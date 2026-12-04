"""GDSII emission and PNG rendering of a via-map layer.

Layer 1: lower-metal cell pad (identical for every code)
Layer 2: the via (the only thing that changes)
Layer 3: upper-metal stub connecting the via to the column bus
"""

from __future__ import annotations

import os

from .layout import CELL, PITCH_X, PITCH_Y, VIA, via_coords, via_grid
from .viamap import RomLayer


def write_gds(
    layer: RomLayer,
    path: str,
    rows: int = 8,
    cols: int = 8,
    origin: tuple[int, int] = (0, 0),
) -> str:
    """Write a real .gds containing a sub-block of the via grid."""
    import gdstk

    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    top = lib.new_cell("VIA_GRID")
    r0, c0 = origin

    for r in range(rows):
        for c in range(cols):
            x, y = c * PITCH_X, r * PITCH_Y
            top.add(gdstk.rectangle((x, y), (x + CELL, y + CELL), layer=1, datatype=0))

            code = int(layer.codes[r0 + r, c0 + c])
            vx, vy = via_coords(r, c, code)
            top.add(
                gdstk.rectangle(
                    (vx - VIA / 2, vy - VIA / 2),
                    (vx + VIA / 2, vy + VIA / 2),
                    layer=2,
                    datatype=0,
                )
            )
            top.add(
                gdstk.rectangle(
                    (vx, vy - VIA / 2),
                    (x + CELL, vy + VIA / 2),
                    layer=3,
                    datatype=0,
                )
            )

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lib.write_gds(path)
    return path


def plot_layer(
    layer: RomLayer,
    png: str,
    rows: int = 8,
    cols: int = 8,
    origin: tuple[int, int] = (0, 0),
    title: str = "via map",
) -> str:
    """Two-panel figure: an 8x8 block, and one cell zoomed to its 16 positions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    cmap = plt.get_cmap("viridis")
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.5, 6), gridspec_kw={"width_ratios": [1.25, 1]}, dpi=180
    )
    r0, c0 = origin

    # -- left: block -------------------------------------------------------- #
    for r in range(rows):
        for c in range(cols):
            x, y = c * PITCH_X, r * PITCH_Y
            ax1.add_patch(Rectangle((x, y), CELL, CELL, fill=False, lw=0.4, ec="#b8b8b8"))
            for gx, gy in via_grid(r, c):
                ax1.plot(gx, gy, ".", ms=1.0, color="#e2e2e2", zorder=1)
            code = int(layer.codes[r0 + r, c0 + c])
            vx, vy = via_coords(r, c, code)
            ax1.add_patch(
                Rectangle((vx - VIA / 2, vy - VIA / 2), VIA, VIA,
                          color=cmap(code / 15.0), zorder=3)
            )

    ax1.set_xlim(-0.3, cols * PITCH_X)
    ax1.set_ylim(rows * PITCH_Y, -0.3)
    ax1.set_aspect("equal")
    ax1.set_title(f"{rows}x{cols} weight cells", fontsize=11)
    ax1.set_xlabel("cell column")
    ax1.set_ylabel("cell row")

    # -- right: one cell, 16 candidates ------------------------------------- #
    r, c = 0, 0
    code = int(layer.codes[r0 + r, c0 + c])
    x, y = c * PITCH_X, r * PITCH_Y
    ax2.add_patch(Rectangle((x, y), CELL, CELL, fill=False, lw=1.0, ec="#888888"))

    for k in range(16):
        gx, gy = via_coords(r, c, k)
        selected = k == code
        ax2.add_patch(
            Circle(
                (gx, gy),
                VIA * (0.85 if selected else 0.55),
                facecolor=cmap(k / 15.0) if selected else "#f2f2f2",
                edgecolor="black" if selected else "#cccccc",
                lw=0.8 if selected else 0.4,
                zorder=3,
            )
        )
        ax2.text(gx, gy - 0.105, str(k), ha="center", va="center", fontsize=7,
                 color="black" if selected else "#999999")

    ax2.set_xlim(-0.2, CELL + 0.2)
    ax2.set_ylim(CELL + 0.2, -0.2)
    ax2.set_aspect("equal")
    ax2.set_title(f"one cell: code {code} selects position {code}", fontsize=11)
    ax2.set_xlabel("4x4 via sub-grid")

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    os.makedirs(os.path.dirname(png) or ".", exist_ok=True)
    fig.savefig(png, bbox_inches="tight")
    plt.close(fig)
    return png
