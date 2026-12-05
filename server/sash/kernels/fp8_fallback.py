"""Fallback and capability probing helpers for torch._scaled_mm FP8 linears."""

from __future__ import annotations

import sys
from typing import Callable, Optional, Tuple, Union

import torch
import torch.nn.functional as F


def probe_scaled_mm_capabilities(
    device: torch.device | str,
    out_dtype: torch.dtype = torch.bfloat16,
    use_fast_accum: bool = True,
) -> Tuple[bool, bool]:
    """Probe once (outside CUDA Graph capture) which ``torch._scaled_mm`` paths work.

    Returns ``(supports_rowwise, supports_unit_fp32)``.
    Linux SM89/SM90/SM120 typically supports both; Windows cuBLASLt on SM89
    currently lacks row-wise scaling (``scale_a=[M,1], scale_b=[1,N]``) while
    supporting unit-scale FP32 accumulation (``scale_a=[1], scale_b=[1]``).
    """
    if not hasattr(torch, "_scaled_mm"):
        return False, False

    a = torch.zeros((16, 16), device=device, dtype=torch.float8_e4m3fn)
    b = torch.zeros((16, 16), device=device, dtype=torch.float8_e4m3fn)
    sa_row = torch.ones((16, 1), device=device, dtype=torch.float32)
    sb_col = torch.ones((1, 16), device=device, dtype=torch.float32)
    s_unit = torch.ones(1, device=device, dtype=torch.float32)

    supports_rowwise = False
    try:
        torch._scaled_mm(a, b.t(), scale_a=sa_row, scale_b=sb_col, out_dtype=out_dtype)
        supports_rowwise = True
    except (RuntimeError, NotImplementedError, TypeError):
        supports_rowwise = False

    supports_unit_fp32 = False
    try:
        torch._scaled_mm(
            a,
            b.t(),
            scale_a=s_unit,
            scale_b=s_unit,
            out_dtype=torch.float32,
            use_fast_accum=use_fast_accum,
        )
        supports_unit_fp32 = True
    except (RuntimeError, NotImplementedError, TypeError):
        supports_unit_fp32 = False

    if not supports_rowwise:
        mode = "unit-scale FP8 + epilogue" if supports_unit_fp32 else "BF16 F.linear"
        print(
            f"[fp8] row-wise torch._scaled_mm unavailable on {device}; using {mode} fallback.",
            file=sys.stderr,
        )

    return supports_rowwise, supports_unit_fp32


def probe_unit_bf16_scaled_mm(
    device: torch.device | str,
    out_dtype: torch.dtype = torch.bfloat16,
    use_fast_accum: bool = True,
) -> bool:
    """Return True if unit-scale ``torch._scaled_mm(..., out_dtype=out_dtype)`` works on ``device``."""
    if not hasattr(torch, "_scaled_mm"):
        return False
    a = torch.zeros((16, 16), device=device, dtype=torch.float8_e4m3fn)
    b = torch.zeros((16, 16), device=device, dtype=torch.float8_e4m3fn)
    s_unit = torch.ones(1, device=device, dtype=torch.float32)
    try:
        torch._scaled_mm(
            a,
            b.t(),
            scale_a=s_unit,
            scale_b=s_unit,
            out_dtype=out_dtype,
            use_fast_accum=use_fast_accum,
        )
        return True
    except (RuntimeError, NotImplementedError, TypeError):
        return False


def fp8_linear_rowwise_fallback(
    x2d: torch.Tensor,
    scale_a: torch.Tensor,
    w_fp8: torch.Tensor,
    scale_s: torch.Tensor,
    out_shape: Tuple[int, ...],
    *,
    out_dtype: torch.dtype,
    supports_unit_fp32: bool,
    mm_raw_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    epilogue_fn: Optional[Callable[..., torch.Tensor]] = None,
    raw_ok: bool = False,
    mm_raw_bf16_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute FP8 linear when row-wise ``torch._scaled_mm`` is unavailable.

    Fast path (CUDA Graph safe, keeps 1-byte FP8 weights on Tensor Cores):
    pads rows to a multiple of 16 when needed, runs unit-scale ``_scaled_mm``
    (using ``mm_raw_bf16_fn`` when ``raw_ok=False`` and provided to cut write
    bandwidth, otherwise ``mm_raw_fn``), slices back to ``M``, and applies
    ``fp8_epilogue_scale`` (or returns raw tuple).

    Safe fallback: dequantizes activations/weights to ``out_dtype`` and runs
    ``F.linear``.
    """
    M, K = x2d.shape
    N = w_fp8.shape[0]

    raw_fn = mm_raw_bf16_fn if (not raw_ok and mm_raw_bf16_fn is not None) else mm_raw_fn
    if (
        (supports_unit_fp32 or (not raw_ok and mm_raw_bf16_fn is not None))
        and raw_fn is not None
        and (raw_ok or epilogue_fn is not None)
        and K % 16 == 0
        and N % 16 == 0
        and scale_a.numel() == M
        and scale_s.numel() == N
    ):
        m_pad = ((M + 15) // 16) * 16
        if m_pad != M:
            x_in = torch.zeros((m_pad, K), dtype=x2d.dtype, device=x2d.device)
            x_in[:M].copy_(x2d)
        else:
            x_in = x2d
        raw = raw_fn(x_in, w_fp8)
        if m_pad != M:
            raw = raw[:M]
        if raw_ok:
            return raw, scale_a, scale_s
        return epilogue_fn(raw, scale_a, scale_s, out_dtype=out_dtype).reshape(*out_shape)

    sa = scale_a.reshape(M, 1) if scale_a.numel() == M else scale_a
    sb = scale_s.reshape(N, 1) if scale_s.numel() == N else scale_s
    x_deq = x2d.to(out_dtype) * sa.to(out_dtype)
    w_deq = w_fp8.to(out_dtype) * sb.to(out_dtype)
    return F.linear(x_deq, w_deq).reshape(*out_shape)
