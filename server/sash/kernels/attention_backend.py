"""Select the attention implementation explicitly, with CUDA-graph-safe Triton/SDPA for Windows."""
from __future__ import annotations

import sys
import warnings

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU environments without triton
    triton = None
    tl = None
    _HAS_TRITON = False

from sash import config


_TRITON_KV_WS: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_SDPA_CHOICE: dict[tuple[int, torch.dtype, int, str], list | None] = {}


if _HAS_TRITON:

    @triton.jit
    def _contig_kv_append_kernel(
        K_ptr,
        V_ptr,
        KC_ptr,
        VC_ptr,
        SEQLENS_ptr,
        sk_b,
        sk_t,
        sk_h,
        sv_b,
        sv_t,
        sv_h,
        skc_b,
        skc_t,
        skc_h,
        svc_b,
        svc_t,
        svc_h,
        MAX_LEN,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Append k[B, T_new, H_kv, D], v[B, T_new, H_kv, D] into k_cache/v_cache at cache_seqlens[b] on GPU."""
        b = tl.program_id(0)
        t = tl.program_id(1)
        h = tl.program_id(2)
        pos = tl.load(SEQLENS_ptr + b).to(tl.int32) + t
        if pos < 0 or pos >= MAX_LEN:
            return
        ds = tl.arange(0, BLOCK_D)
        d_mask = ds < D
        k_val = tl.load(K_ptr + b * sk_b + t * sk_t + h * sk_h + ds, mask=d_mask, other=0.0)
        v_val = tl.load(V_ptr + b * sv_b + t * sv_t + h * sv_h + ds, mask=d_mask, other=0.0)
        tl.store(KC_ptr + b * skc_b + pos * skc_t + h * skc_h + ds, k_val, mask=d_mask)
        tl.store(VC_ptr + b * svc_b + pos * svc_t + h * svc_h + ds, v_val, mask=d_mask)

    @triton.jit
    def _contig_kv_attn_split_kernel(
        Q_ptr,
        KC_ptr,
        VC_ptr,
        SEQLENS_ptr,
        OPART_ptr,
        OLSE_ptr,
        sq_b,
        sq_t,
        sq_h,
        skc_b,
        skc_t,
        skc_h,
        svc_b,
        svc_t,
        svc_h,
        sp_bh,
        sp_s,
        sp_m,
        sl_bh,
        sl_s,
        SCALE,
        T_Q: tl.constexpr,
        T_APPEND: tl.constexpr,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        M_TOTAL: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NSPLIT: tl.constexpr,
        CAUSAL: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        """CUDA-graph-safe Split-K GQA attention scanning only 0..(cache_seqlens[b] + T_APPEND)."""
        bh = tl.program_id(0)
        sp = tl.program_id(1)
        m_blk = tl.program_id(2)
        b = bh // H_KV
        h_kv = bh % H_KV

        kv = tl.load(SEQLENS_ptr + b).to(tl.int32)
        total = tl.maximum(kv + T_APPEND, 0)
        nblk = tl.cdiv(total, BLOCK_N)
        per = tl.cdiv(nblk, NSPLIT)
        b0 = sp * per
        b1 = tl.minimum(b0 + per, nblk)

        m_idx = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        m_valid = m_idx < M_TOTAL
        tpos = m_idx // G
        g_off = m_idx % G
        q_head = h_kv * G + g_off

        ds = tl.arange(0, BLOCK_D)
        d_mask = ds < D
        q_mask = m_valid[:, None] & d_mask[None, :]
        q = tl.load(
            Q_ptr + b * sq_b + tpos[:, None] * sq_t + q_head[:, None] * sq_h + ds[None, :],
            mask=q_mask,
            other=0.0,
        )

        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

        causal_offset = total - T_Q
        offn = tl.arange(0, BLOCK_N)

        for blk in range(b0, b1):
            key = blk * BLOCK_N + offn
            k_in_bounds = key < total
            if CAUSAL:
                valid = k_in_bounds[None, :] & (key[None, :] <= (causal_offset + tpos)[:, None])
            else:
                valid = k_in_bounds[None, :] & m_valid[:, None]

            kt = tl.load(
                KC_ptr + b * skc_b + key[None, :] * skc_t + h_kv * skc_h + ds[:, None],
                mask=k_in_bounds[None, :] & d_mask[:, None],
                other=0.0,
            )
            if USE_IEEE:
                s = tl.dot(q, kt, input_precision="ieee") * SCALE
            else:
                s = tl.dot(q, kt) * SCALE
            s = tl.where(valid, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_i - m_new))
            p = tl.exp(s - m_new[:, None])
            p = tl.where(valid, p, 0.0)
            v = tl.load(
                VC_ptr + b * svc_b + key[:, None] * svc_t + h_kv * svc_h + ds[None, :],
                mask=k_in_bounds[:, None] & d_mask[None, :],
                other=0.0,
            )
            if USE_IEEE:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
            else:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_new

        empty = l_i == 0.0
        out = tl.where(empty[:, None], 0.0, acc / tl.where(empty, 1.0, l_i)[:, None])
        lse = tl.where(empty, float("-inf"), m_i + tl.log(tl.where(empty, 1.0, l_i)))
        tl.store(
            OPART_ptr + bh * sp_bh + sp * sp_s + m_idx[:, None] * sp_m + ds[None, :],
            out,
            mask=q_mask,
        )
        tl.store(OLSE_ptr + bh * sl_bh + sp * sl_s + m_idx, lse, mask=m_valid)

    @triton.jit
    def _contig_kv_attn_merge_kernel(
        OPART_ptr,
        OLSE_ptr,
        OUT_ptr,
        sp_bh,
        sp_s,
        sp_m,
        sl_bh,
        sl_s,
        so_b,
        so_t,
        so_h,
        T_Q: tl.constexpr,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        M_TOTAL: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        NSPLIT: tl.constexpr,
    ):
        """Reduce Split-K partial outputs and log-sum-exp states into final [B, T_q, H_q, D]."""
        bh = tl.program_id(0)
        m_blk = tl.program_id(1)
        b = bh // H_KV
        h_kv = bh % H_KV

        m_idx = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        m_valid = m_idx < M_TOTAL
        tpos = m_idx // G
        g_off = m_idx % G
        q_head = h_kv * G + g_off
        ds = tl.arange(0, BLOCK_D)
        d_mask = ds < D

        m_max = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        for sp in range(NSPLIT):
            lse_sp = tl.load(OLSE_ptr + bh * sl_bh + sp * sl_s + m_idx, mask=m_valid, other=float("-inf"))
            m_max = tl.maximum(m_max, lse_sp)

        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        l_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
        for sp in range(NSPLIT):
            lse_sp = tl.load(OLSE_ptr + bh * sl_bh + sp * sl_s + m_idx, mask=m_valid, other=float("-inf"))
            w = tl.where(lse_sp == float("-inf"), 0.0, tl.exp(lse_sp - m_max))
            part = tl.load(
                OPART_ptr + bh * sp_bh + sp * sp_s + m_idx[:, None] * sp_m + ds[None, :],
                mask=m_valid[:, None] & d_mask[None, :],
                other=0.0,
            )
            acc += part * w[:, None]
            l_sum += w

        safe_l = tl.where(l_sum == 0.0, 1.0, l_sum)
        final = tl.where((l_sum == 0.0)[:, None], 0.0, acc / safe_l[:, None])
        tl.store(
            OUT_ptr + b * so_b + tpos[:, None] * so_t + q_head[:, None] * so_h + ds[None, :],
            final,
            mask=m_valid[:, None] & d_mask[None, :],
        )


def _expand_kv_heads(t: torch.Tensor, q_heads: int) -> torch.Tensor:
    """Expand ``[B, Hkv, T, D]`` to ``[B, Hq, T, D]`` for GQA."""
    kv_heads = t.shape[1]
    if kv_heads == q_heads:
        return t
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be divisible by kv_heads={kv_heads}")
    return t.repeat_interleave(q_heads // kv_heads, dim=1)


def _select_sdpa_backend(q_bhld: torch.Tensor, causal_kind: str):
    """Benchmark FLASH / CUDNN / EFFICIENT SDPA once per (device, dtype, head_dim, causal_kind)."""
    if not q_bhld.is_cuda or causal_kind not in ("bidir", "causal"):
        return None
    dev_idx = 0 if q_bhld.device.index is None else int(q_bhld.device.index)
    key = (dev_idx, q_bhld.dtype, int(q_bhld.shape[-1]), causal_kind)
    if key in _SDPA_CHOICE:
        return _SDPA_CHOICE[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        _SDPA_CHOICE[key] = None
        return None

    candidates = [SDPBackend.FLASH_ATTENTION]
    if hasattr(SDPBackend, "CUDNN_ATTENTION"):
        candidates.append(SDPBackend.CUDNN_ATTENTION)
    candidates.append(SDPBackend.EFFICIENT_ATTENTION)

    dim = int(q_bhld.shape[-1])
    sq = torch.empty((1, 16, 1024, dim), dtype=q_bhld.dtype, device=q_bhld.device)
    sk = torch.empty((1, 16, 1024, dim), dtype=q_bhld.dtype, device=q_bhld.device)
    sv = torch.empty((1, 16, 1024, dim), dtype=q_bhld.dtype, device=q_bhld.device)
    is_causal = causal_kind == "causal"

    best_backend = None
    best_ms = float("inf")
    for backend in candidates:
        try:
            with sdpa_kernel([backend]):
                _ = F.scaled_dot_product_attention(sq, sk, sv, is_causal=is_causal)
                torch.cuda.synchronize(q_bhld.device)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(3):
                    _ = F.scaled_dot_product_attention(sq, sk, sv, is_causal=is_causal)
                ev1.record()
                torch.cuda.synchronize(q_bhld.device)
                ms = float(ev0.elapsed_time(ev1))
            if ms < best_ms:
                best_ms = ms
                best_backend = [backend]
        except RuntimeError:
            continue

    del sq, sk, sv
    _SDPA_CHOICE[key] = best_backend
    return best_backend


def _sdpa_fast(
    q_bhld: torch.Tensor,
    k_bhld: torch.Tensor,
    v_bhld: torch.Tensor,
    *,
    causal: bool,
    softmax_scale: float | None = None,
    attn_mask=None,
) -> torch.Tensor:
    """Invoke PyTorch SDPA using the cached fastest kernel when applicable."""
    causal_kind = "mask" if attn_mask is not None else ("causal" if causal else "bidir")
    choice = _select_sdpa_backend(q_bhld, causal_kind)
    if choice is not None:
        try:
            from torch.nn.attention import sdpa_kernel

            with sdpa_kernel(choice):
                return F.scaled_dot_product_attention(
                    q_bhld,
                    k_bhld,
                    v_bhld,
                    attn_mask=attn_mask,
                    is_causal=causal if attn_mask is None else False,
                    scale=softmax_scale,
                )
        except RuntimeError:
            dev_idx = 0 if q_bhld.device.index is None else int(q_bhld.device.index)
            _SDPA_CHOICE[(dev_idx, q_bhld.dtype, int(q_bhld.shape[-1]), causal_kind)] = None
    return F.scaled_dot_product_attention(
        q_bhld,
        k_bhld,
        v_bhld,
        attn_mask=attn_mask,
        is_causal=causal if attn_mask is None else False,
        scale=softmax_scale,
    )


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
        return _sdpa_fast(q_bhld, k_exp, v_exp, causal=False, softmax_scale=softmax_scale)
    if kv_len == q_len:
        return _sdpa_fast(q_bhld, k_exp, v_exp, causal=True, softmax_scale=softmax_scale)
    # Bottom-right alignment: prefer flash/efficient AttentionBias when supported, else bool mask.
    try:
        from torch.nn.attention.bias import causal_lower_right

        return _sdpa_fast(
            q_bhld,
            k_exp,
            v_exp,
            causal=False,
            softmax_scale=softmax_scale,
            attn_mask=causal_lower_right(q_len, kv_len),
        )
    except (ImportError, RuntimeError):
        row_idx = torch.arange(q_len, device=q_bhld.device).unsqueeze(1)
        col_idx = torch.arange(kv_len, device=q_bhld.device).unsqueeze(0)
        mask = col_idx <= (row_idx + (kv_len - q_len))
        return _sdpa_fast(
            q_bhld, k_exp, v_exp, causal=False, softmax_scale=softmax_scale, attn_mask=mask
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


def bidirectional_attention_into(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Compute bidirectional ``[N, H, D]`` attention directly into ``out`` without redundant copies."""
    if flash_attn_func is sdpa_flash_attn_func:
        o = _sdpa_fast(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            causal=False,
        )
        out.copy_(o[0].transpose(0, 1))
        return out
    out.copy_(flash_attn_func(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), causal=False)[0])
    return out


def _triton_kvcache_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seqlens_dev: torch.Tensor,
    *,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    softmax_scale: float,
    causal: bool,
) -> torch.Tensor:
    """Run zero-host-sync Triton KV-append + Split-K GQA attention inside CUDA graphs."""
    bsz, t_q, h_q, head_dim = q.shape
    max_len = k_cache.shape[1]
    h_kv = k_cache.shape[2]
    if h_q % h_kv != 0:
        raise ValueError(f"q_heads={h_q} must be divisible by kv_heads={h_kv}")
    group = h_q // h_kv
    m_total = t_q * group
    block_d = max(16, triton.next_power_of_2(head_dim))
    t_append = 0

    if k is not None and v is not None:
        t_append = int(k.shape[1])
        if t_append > 0:
            _contig_kv_append_kernel[(bsz, t_append, h_kv)](
                k,
                v,
                k_cache,
                v_cache,
                seqlens_dev,
                k.stride(0),
                k.stride(1),
                k.stride(2),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                v_cache.stride(0),
                v_cache.stride(1),
                v_cache.stride(2),
                max_len,
                D=head_dim,
                BLOCK_D=block_d,
                num_warps=4,
            )

    nsplit = 16 if t_q <= 8 else 8
    block_m = 16
    block_n = 32
    bh = bsz * h_kv
    ws_key = (bh, nsplit, m_total, head_dim, q.device)
    ws = _TRITON_KV_WS.get(ws_key)
    if ws is None:
        opart = torch.empty((bh, nsplit, m_total, head_dim), dtype=torch.float32, device=q.device)
        olse = torch.empty((bh, nsplit, m_total), dtype=torch.float32, device=q.device)
        ws = (opart, olse)
        _TRITON_KV_WS[ws_key] = ws
    opart, olse = ws

    m_blocks = triton.cdiv(m_total, block_m)
    out = torch.empty_like(q)
    _contig_kv_attn_split_kernel[(bh, nsplit, m_blocks)](
        q,
        k_cache,
        v_cache,
        seqlens_dev,
        opart,
        olse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        opart.stride(0),
        opart.stride(1),
        opart.stride(2),
        olse.stride(0),
        olse.stride(1),
        softmax_scale,
        T_Q=t_q,
        T_APPEND=t_append,
        H_KV=h_kv,
        G=group,
        M_TOTAL=m_total,
        D=head_dim,
        BLOCK_D=block_d,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        NSPLIT=nsplit,
        CAUSAL=causal,
        USE_IEEE=(q.dtype == torch.float32),
        num_warps=4,
        num_stages=1,
    )
    _contig_kv_attn_merge_kernel[(bh, m_blocks)](
        opart,
        olse,
        out,
        opart.stride(0),
        opart.stride(1),
        opart.stride(2),
        olse.stride(0),
        olse.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        T_Q=t_q,
        H_KV=h_kv,
        G=group,
        M_TOTAL=m_total,
        D=head_dim,
        BLOCK_D=block_d,
        BLOCK_M=block_m,
        NSPLIT=nsplit,
        num_warps=4,
    )
    return out


def _sdpa_kvcache_no_sync(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seqlens: torch.Tensor,
    *,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    softmax_scale: float,
    causal: bool,
) -> torch.Tensor:
    """Tensor-only fallback with zero `.tolist()`/`.item()` host copies (graph-safe without Triton)."""
    bsz, q_len, q_heads, _ = q.shape
    max_len = k_cache.shape[1]
    kv_pos = seqlens.to(device=k_cache.device, dtype=torch.long).reshape(-1)
    if kv_pos.numel() == 1 and bsz > 1:
        kv_pos = kv_pos.expand(bsz)

    t_append = 0
    if k is not None and v is not None:
        t_append = int(k.shape[1])
        if t_append > 0:
            offs = torch.arange(t_append, device=k_cache.device, dtype=torch.long).unsqueeze(0)
            idx = (kv_pos.unsqueeze(1) + offs).clamp(min=0, max=max_len - 1)
            batch_idx = torch.arange(bsz, device=k_cache.device, dtype=torch.long).unsqueeze(1)
            k_cache[batch_idx, idx] = k.to(dtype=k_cache.dtype)
            v_cache[batch_idx, idx] = v.to(dtype=v_cache.dtype)

    total_len = kv_pos + t_append  # [B]
    key_pos = torch.arange(max_len, device=q.device, dtype=torch.long).view(1, 1, 1, max_len)
    total_exp = total_len.view(bsz, 1, 1, 1)
    valid = key_pos < total_exp
    if causal:
        q_pos = torch.arange(q_len, device=q.device, dtype=torch.long).view(1, 1, q_len, 1)
        causal_lim = (total_len - q_len).view(bsz, 1, 1, 1) + q_pos
        valid = valid & (key_pos <= causal_lim)

    k_exp = _expand_kv_heads(k_cache.transpose(1, 2), q_heads)
    v_exp = _expand_kv_heads(v_cache.transpose(1, 2), q_heads)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k_exp,
        v_exp,
        attn_mask=valid.expand(bsz, q_heads, q_len, max_len),
        scale=softmax_scale,
    )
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
    """CUDA-graph-safe GQA KV-cache attention fallback replacing ``flash_attn_with_kvcache``."""
    del rotary_cos, rotary_sin, kwargs
    bsz, q_len, _, head_dim = q.shape
    scale = float(softmax_scale) if softmax_scale is not None else (head_dim ** -0.5)

    # Fast zero-sync GPU Triton Split-K path (scans only 0..cache_seqlens[b] + T).
    if _HAS_TRITON and q.is_cuda:
        if isinstance(cache_seqlens, torch.Tensor):
            seqlens_dev = cache_seqlens.reshape(-1)
            if seqlens_dev.device != q.device:
                seqlens_dev = seqlens_dev.to(device=q.device, non_blocking=True)
            if seqlens_dev.numel() == 1 and bsz > 1:
                seqlens_dev = seqlens_dev.expand(bsz)
        else:
            val = 0 if cache_seqlens is None else int(cache_seqlens)
            seqlens_dev = torch.full((bsz,), val, dtype=torch.int32, device=q.device)
        return _triton_kvcache_attn(
            q,
            k_cache,
            v_cache,
            seqlens_dev,
            k=k,
            v=v,
            softmax_scale=scale,
            causal=bool(causal),
        )

    # Tensor-only zero-sync fallback (CUDA without Triton, or tensor seqlens).
    if isinstance(cache_seqlens, torch.Tensor):
        if q.is_cuda:
            return _sdpa_kvcache_no_sync(
                q,
                k_cache,
                v_cache,
                cache_seqlens,
                k=k,
                v=v,
                softmax_scale=scale,
                causal=bool(causal),
            )
        seqlens = [int(x) for x in cache_seqlens.detach().reshape(-1).tolist()]
    elif cache_seqlens is None:
        seqlens = [0] * bsz
    else:
        seqlens = [int(cache_seqlens)] * bsz

    if len(seqlens) == 1 and bsz > 1:
        seqlens = seqlens * bsz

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
        out = _sdpa(q.transpose(1, 2), k_t, v_t, causal=causal, softmax_scale=scale)
        return out.transpose(1, 2).contiguous()

    outs = []
    for b in range(bsz):
        kv_len = max(1, total_lens[b])
        q_b = q[b : b + 1].transpose(1, 2)
        k_b = k_cache[b : b + 1, :kv_len].transpose(1, 2)
        v_b = v_cache[b : b + 1, :kv_len].transpose(1, 2)
        outs.append(_sdpa(q_b, k_b, v_b, causal=causal, softmax_scale=scale).transpose(1, 2))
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
                "flash_attn is unavailable on Windows; falling back to CUDA-graph-safe "
                "Triton/SDPA (sdpa_flash_attn_func / sdpa_flash_attn_with_kvcache).",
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
