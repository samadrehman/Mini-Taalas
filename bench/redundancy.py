"""Which explanation closes the 6.6 T/weight gap?

The public number is 2.1x a straightforward model of the same architecture at 2K
context. Four candidates get suggested: ECC, spare rows, the compute fabric, and
the bitcell being more than one transistor. This script prices each one.

    python bench/redundancy.py
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from minitaalas.account import gap_scenarios, implied_context, llama_3_1_8b  # noqa: E402

TARGET = 6.6


def main() -> None:
    base = llama_3_1_8b(ctx=2048)
    ctx = implied_context(TARGET)
    print(f"baseline: {base.per_weight:.3f} T/weight at 2K context")
    print(f"target:   {TARGET:.1f} T/weight = {TARGET / base.per_weight:.2f}x")
    print()

    print(f"{'scenario':<34}{'T/weight':>10}{'gap closed':>12}")
    print("-" * 56)
    for name, total, frac in gap_scenarios(TARGET):
        print(f"{name:<34}{total:>10.2f}{frac * 100:>11.1f}%")

    print()
    print(f"A cache of {ctx:,} tokens explains the target with no overhead at all.")


if __name__ == "__main__":
    main()
