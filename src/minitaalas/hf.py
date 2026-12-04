"""HuggingFace helpers: load a causal LM, calibrate Hessians, measure perplexity.

Handles both nn.Linear and transformers Conv1D (GPT-2 style), which stores
weights transposed as (in_features, out_features).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn


def is_quantizable(mod: nn.Module) -> bool:
    return isinstance(mod, nn.Linear) or mod.__class__.__name__ == "Conv1D"


def in_features(mod: nn.Module) -> int:
    if isinstance(mod, nn.Linear):
        return mod.in_features
    return int(mod.weight.shape[0])  # Conv1D: (in, out)


def get_W(mod: nn.Module) -> np.ndarray:
    """Weight in (out_features, in_features) orientation, float64."""
    W = mod.weight.data
    if not isinstance(mod, nn.Linear):
        W = W.T
    return W.double().cpu().numpy()


def set_W(mod: nn.Module, W: np.ndarray) -> None:
    assert W.shape == (get_W(mod).shape), (W.shape, get_W(mod).shape)
    t = torch.from_numpy(W.astype(np.float32))
    if not isinstance(mod, nn.Linear):
        t = t.T
    mod.weight.data = t


def load_model(name: str = "gpt2"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    model.eval()
    return model, tokenizer


def quantizable_layers(model) -> List[Tuple[str, nn.Module]]:
    """All quantizable layers (lm_head excluded; it is tied to embeddings)."""
    return [
        (name, mod)
        for name, mod in model.named_modules()
        if is_quantizable(mod) and not name.endswith("lm_head")
    ]


def calibrate(
    model,
    ids: torch.Tensor,
    seq_len: int = 512,
    n_samples: int = 16,
) -> Dict[str, np.ndarray]:
    """Accumulate X^T X for every quantizable layer over calibration text."""
    hs: Dict[str, np.ndarray] = {}
    handles = []

    def make_hook(name: str, d_in: int):
        def hook(_mod, inp, _out):
            x = inp[0].detach().reshape(-1, d_in).double().numpy()
            hs[name] += x.T @ x
        return hook

    for name, mod in quantizable_layers(model):
        d_in = in_features(mod)
        hs[name] = np.zeros((d_in, d_in), dtype=np.float64)
        handles.append(mod.register_forward_hook(make_hook(name, d_in)))

    with torch.no_grad():
        for s in range(n_samples):
            chunk = ids[s * seq_len:(s + 1) * seq_len]
            if chunk.numel() < seq_len:
                break
            model(chunk.unsqueeze(0))

    for h in handles:
        h.remove()
    return hs


@torch.no_grad()
def perplexity(model, ids: torch.Tensor, seq_len: int = 512) -> float:
    """Chunked perplexity, no cross-chunk context."""
    model.eval()
    total_nll = 0.0
    total_tok = 0
    for i in range(0, len(ids) - seq_len + 1, seq_len):
        chunk = ids[i:i + seq_len].unsqueeze(0)
        loss = model(chunk, labels=chunk).loss.item()
        total_nll += loss * seq_len
        total_tok += seq_len
    return float(np.exp(total_nll / max(total_tok, 1)))
