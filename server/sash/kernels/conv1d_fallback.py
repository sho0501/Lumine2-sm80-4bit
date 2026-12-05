"""Portable PyTorch fallback for causal_conv1d when C++/CUDA extension is unavailable (e.g. Windows)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def causal_conv1d_fn_fallback(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    initial_states: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in replacement for ``causal_conv1d.causal_conv1d_fn``.

    Args:
        x: ``[B, C, L]`` input tensor.
        weight: ``[C, width]`` depthwise kernel weights.
        bias: optional ``[C]`` bias vector.
        activation: ``None`` or ``"silu"`` / ``"swish"``.
        initial_states: optional ``[B, C, width - 1]`` causal history state.
    """
    _, channels, seq_len = x.shape
    width = int(weight.shape[-1])
    pad = width - 1
    if pad > 0:
        if initial_states is not None:
            hist = initial_states[:, :, -pad:].to(dtype=x.dtype, device=x.device)
            x_padded = torch.cat([hist, x], dim=-1)
        else:
            x_padded = F.pad(x, (pad, 0))
    else:
        x_padded = x

    w = weight.to(dtype=x.dtype, device=x.device).unsqueeze(1)  # [C, 1, width]
    b = bias.to(dtype=x.dtype, device=x.device) if bias is not None else None
    out = F.conv1d(x_padded, w, b, groups=channels)
    if out.shape[-1] != seq_len:
        out = out[..., -seq_len:]
    if activation in ("silu", "swish"):
        out = F.silu(out)
    elif activation is not None:
        raise ValueError(f"Unsupported activation {activation!r} in causal_conv1d_fn_fallback")
    return out
