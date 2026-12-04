"""KV-cache read bandwidth: what an off-die cache would actually cost.

A decoder reads the whole KV cache once per generated token, so the required
bandwidth is (cache bytes) x (tokens/second). That is the hard constraint on
any design claiming high throughput at long context.

    python bench/kv_bandwidth.py
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from minitaalas.account import (  # noqa: E402
    HBM_BANDWIDTH,
    kv_bytes_per_token,
    kv_read_bandwidth,
    max_context_for_bandwidth,
)

TOK_S = 17_000  # published HC1 claim


def main() -> None:
    per_tok = kv_bytes_per_token()
    print(f"Llama-3.1-8B, fp16 KV: {per_tok} bytes/token ({per_tok / 1024:.0f} KiB)")
    print(f"assumed throughput: {TOK_S:,} tok/s")
    print()
    print(f"{'context':>9}  {'cache':>9}  {'read bw':>10}  {'= B200s':>8}")
    print("-" * 44)

    for ctx in (2_048, 8_192, 32_768, 131_072):
        cache = per_tok * ctx
        bw = kv_read_bandwidth(ctx, TOK_S)
        print(
            f"{ctx:>9,}  {cache / 2**30:>7.2f}GiB  {bw / 1e12:>8.2f}TB/s"
            f"  {bw / HBM_BANDWIDTH['B200 (HBM3e)']:>7.1f}"
        )

    print()
    for name, bw in HBM_BANDWIDTH.items():
        ctx = max_context_for_bandwidth(bw, TOK_S)
        print(f"{name:>18} = {bw / 1e12:>4.1f} TB/s -> sustains {ctx:>6,.0f} tokens of context")

    print()
    print("Reading the cache once per token is unavoidable: attention needs every")
    print("previous key and value. At 17,000 tok/s no memory technology keeps up")
    print("off-die, so the cache has to be on-die, so context is bounded by SRAM.")


if __name__ == "__main__":
    main()
