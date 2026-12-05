"""Select the attention implementation explicitly, with PyTorch SDPA support for Windows."""
from __future__ import annotations

import sys
import warnings

import torch
import torch.nn.functional as F

from sash import config


def _expand_kv_heads(t: torch.Tensor, q_heads: int) -> torch.Tensor:
    """Expand ``[B, Hkv, T, D]`` to ``[B, Hq, T, D]`` for GQA."""
    kv_heads = t.shape[1]
    if kv_heads == q_heads:
        return t
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be divisible by kv_heads={kv_heads}")
    return t.repeat_interleave(q_heads // kv_heads, dim=1)


def _sdpa(
    q_bhld: torch.Tensor,
    k_bhld: torch.Tensor,
    v_bhld: torch.Tensor,
    *,
    causal: bool,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Compute scaled dot-product attention with FlashAttention bottom-right causal alignment."""
    q_heads = q_bhld.shape[1]
    q_len = q_bhld.shape[2]
    kv_len = k_bhld.shape[2]
    k_exp = _expand_kv_heads(k_bhld, q_heads)
    v_exp = _expand_kv_heads(v_bhld, q_heads)

    if not causal or q_len <= 1:
        return F.scaled_dot_product_attention(
            q_bhld, k_exp, v_exp, is_causal=False, scale=softmax_scale
        )
    if kv_len == q_len:
        return F.scaled_dot_product_attention(
            q_bhld, k_exp, v_exp, is_causal=True, scale=softmax_scale
        )
    # Bottom-right alignment: query i attends to key j iff j <= i + (kv_len - q_len).
    row_idx = torch.arange(q_len, device=q_bhld.device).unsqueeze(1)
    col_idx = torch.arange(kv_len, device=q_bhld.device).unsqueeze(0)
    mask = col_idx <= (row_idx + (kv_len - q_len))
    return F.scaled_dot_product_attention(
        q_bhld, k_exp, v_exp, attn_mask=mask, scale=softmax_scale
    )


def sdpa_flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    **kwargs,
) -> torch.Tensor:
    """Portable PyTorch SDPA replacement for ``flash_attn.flash_attn_func`` (``[B, T, H, D]``)."""
    del dropout_p, kwargs
    q_t = q.transpose(1, 2)
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)
    out = _sdpa(q_t, k_t, v_t, causal=causal, softmax_scale=softmax_scale)
    return out.transpose(1, 2).contiguous()


def sdpa_flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens=None,
    softmax_scale: float | None = None,
    causal: bool = False,
    **kwargs,
) -> torch.Tensor:
    """Portable PyTorch SDPA replacement for ``flash_attn.flash_attn_with_kvcache``."""
    del rotary_cos, rotary_sin, kwargs
    bsz, q_len, _, _ = q.shape
    if isinstance(cache_seqlens, torch.Tensor):
        seqlens = [int(x) for x in cache_seqlens.detach().reshape(-1).tolist()]
    elif cache_seqlens is None:
        seqlens = [0] * bsz
    else:
        seqlens = [int(cache_seqlens)] * bsz

    if k is not None and v is not None:
        t_new = k.shape[1]
        for b in range(bsz):
            s = seqlens[b]
            k_cache[b, s : s + t_new].copy_(k[b])
            v_cache[b, s : s + t_new].copy_(v[b])
        total_lens = [seqlens[b] + t_new for b in range(bsz)]
    else:
        total_lens = seqlens

    if bsz == 1 or len(set(total_lens)) == 1:
        kv_len = max(1, total_lens[0])
        k_t = k_cache[:, :kv_len].transpose(1, 2)
        v_t = v_cache[:, :kv_len].transpose(1, 2)
        out = _sdpa(q.transpose(1, 2), k_t, v_t, causal=causal, softmax_scale=softmax_scale)
        return out.transpose(1, 2).contiguous()

    outs = []
    for b in range(bsz):
        kv_len = max(1, total_lens[b])
        q_b = q[b : b + 1].transpose(1, 2)
        k_b = k_cache[b : b + 1, :kv_len].transpose(1, 2)
        v_b = v_cache[b : b + 1, :kv_len].transpose(1, 2)
        outs.append(_sdpa(q_b, k_b, v_b, causal=causal, softmax_scale=softmax_scale).transpose(1, 2))
    return torch.cat(outs, dim=0).contiguous()


ATTENTION_BACKEND = (config.get_str("ATTENTION_BACKEND") or config.recommended_backend()).lower()


if ATTENTION_BACKEND == "fa3":
    if torch.cuda.is_available() and torch.cuda.get_device_capability() != (9, 0):
        major, minor = torch.cuda.get_device_capability()
        raise RuntimeError(
            f"The FA3 build targets Hopper SM90 (H20/H100/H200/GH200); this GPU is "
            f"SM{major}{minor}. RTX 5090/SM120 needs a different backend/build; "
            f"no silent FA2 fallback. Set ATTENTION_BACKEND=fa2 to use the FA2 build."
        )
    try:
        from flash_attn_interface import flash_attn_func, flash_attn_with_kvcache
    except ImportError as exc:
        raise ImportError(
            "FA3 requires a Hopper SM90 flash_attn_3 build (see docs/INSTALL.md). "
            "On SM120 (RTX 5090), set ATTENTION_BACKEND=fa2 with flash-attn installed."
        ) from exc
elif ATTENTION_BACKEND == "fa2":
    try:
        from flash_attn import flash_attn_func, flash_attn_with_kvcache
    except ImportError:
        if sys.platform == "win32":
            warnings.warn(
                "flash_attn is unavailable on Windows; falling back to PyTorch SDPA "
                "(sdpa_flash_attn_func / sdpa_flash_attn_with_kvcache).",
                RuntimeWarning,
                stacklevel=2,
            )
            flash_attn_func = sdpa_flash_attn_func
            flash_attn_with_kvcache = sdpa_flash_attn_with_kvcache
        else:
            raise
elif ATTENTION_BACKEND == "sdpa":
    flash_attn_func = sdpa_flash_attn_func
    flash_attn_with_kvcache = sdpa_flash_attn_with_kvcache
else:
    raise ValueError(f"Unsupported ATTENTION_BACKEND={ATTENTION_BACKEND!r}; use fa2, fa3, or sdpa")
