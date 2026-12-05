"""CUDA-graph-safe phase-adaptive MTP / sparse target proposal head.

For MTP, only proposals change and the verifier retains its full target support.
The optional action-grammar target head also reuses this projection over the
complete union of grammar-legal action tokens, then applies a per-state mask.
The supplied phase is the phase AFTER the token conditioning this proposal, not
the request's initial phase. The caller owns speculative phase/rollback state.

When `reason_ids` is provided (MTP reasoning shortlist), the reasoning branch
projects only `reason_w` (`K_reason` rows) and scatters into real vocabulary
coordinates; when omitted (target verifier or full-vocab draft), it projects the
full `V` vocabulary directly. In either case, inactive CTAs load no weights and
execute no dot products. Output is always dense float32 [..,V] in real
vocabulary coordinates with -1e30 off-support so exact speculative verification
preserves the target distribution exactly.
"""
import torch
import triton
import triton.language as tl

from sash.kernels.arch_profile import get_arch_profile
from sash.kernels.decode_dequant import _dq_e4m3_bf16


@triton.jit
def _phase_draft_kernel(X, REASON_W, REASON_S, REASON_IDS, SHORT_W, SHORT_S, SHORT_IDS,
                        PHASE, OUT,
                        reason_temp, action_temp,
                        M: tl.constexpr, V: tl.constexpr, REASON_N: tl.constexpr,
                        SHORT_N: tl.constexpr, HAS_REASON_IDS: tl.constexpr,
                        COMPACT_REASON_OUT: tl.constexpr,
                        H: tl.constexpr, BLOCK_M: tl.constexpr,
                        BLOCK_N: tl.constexpr, BLOCK_H: tl.constexpr,
                        USE_FP16: tl.constexpr):
    tile = tl.program_id(0)
    reasoning = tl.load(PHASE)
    if COMPACT_REASON_OUT and not reasoning:
        return
    if reasoning:
        weights, scales, count = REASON_W, REASON_S, REASON_N
    else:
        weights, scales, count = SHORT_W, SHORT_S, SHORT_N
    # Dynamic, uniform CTA branch: inactive tiles load no head weights
    # and execute no dot products. This is not compute-both-then-select.
    if tile * BLOCK_N < count:
        rows = tl.arange(0, BLOCK_M)
        cols = tile * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for offset in tl.range(0, H, BLOCK_H):
            hs = offset + tl.arange(0, BLOCK_H)
            x = tl.load(X + rows[:, None] * H + hs[None, :],
                        (rows[:, None] < M) & (hs[None, :] < H), other=0.)
            w_raw = tl.load(
                weights + cols[:, None] * H + hs[None, :],
                (cols[:, None] < count) & (hs[None, :] < H), other=0.)
            if USE_FP16:
                acc = tl.dot(x.to(tl.float16), tl.trans(w_raw.to(tl.float16)),
                             acc=acc, out_dtype=tl.float32)
            else:
                weight = _dq_e4m3_bf16(w_raw)
                acc = tl.dot(x, tl.trans(weight), acc=acc, out_dtype=tl.float32)
        scale = tl.load(scales + cols, cols < count, other=1.)
        # Match the original head's BF16 epilogue, then fuse exact proposal
        # temperature scaling in-register (off-shortlist -1e30 sentinels remain untouched).
        values = (acc * scale[None, :]).to(tl.bfloat16).to(tl.float32)
        temp = tl.where(reasoning, reason_temp, action_temp).to(tl.float32)
        values = tl.where(temp == 1.0, values, values / temp)
        if COMPACT_REASON_OUT:
            tl.store(OUT + rows[:, None] * REASON_N + cols[None, :], values,
                     (rows[:, None] < M) & (cols[None, :] < count))
            return
        if reasoning:
            if HAS_REASON_IDS:
                output_cols = tl.load(REASON_IDS + cols, cols < count, other=0)
            else:
                output_cols = cols.to(tl.int64)
        else:
            output_cols = tl.load(SHORT_IDS + cols, cols < count, other=0)
        tl.store(OUT + rows[:, None] * V + output_cols[None, :], values,
                 (rows[:, None] < M) & (cols[None, :] < count))


def phase_adaptive_draft_head(x, full_w, full_scale, short_w, short_scale,
                              short_ids, reasoning_phase,
                              reason_w=None, reason_scale=None, reason_ids=None,
                              reason_temp: float = 1.0, action_temp: float = 1.0,
                              vocab_size: int | None = None,
                              compact_reason_out: bool = False):
    """Project BF16 [...,H] to float32 [...,V] (or compact [...,REASON_N]) using one device-selected head.

    Weights/scales use fp8w_bf16a_gemm's [N,H] FP8 / [1,N] FP32 format.
    short_ids (and optional reason_ids) must be unique valid vocabulary IDs.
    All batch rows share one scalar phase, as in the single-sequence MTP graph.
    """
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError('Phase-adaptive draft head requires CUDA BF16 activations')
    if reasoning_phase.dtype != torch.bool or reasoning_phase.numel() != 1:
        raise ValueError('reasoning_phase must be a scalar bool CUDA tensor')
    has_reason_short = reason_ids is not None
    if has_reason_short:
        if reason_w is None or reason_scale is None:
            raise ValueError('reason_w and reason_scale are required when reason_ids is provided')
        rw, rs, rids = reason_w, reason_scale, reason_ids
    else:
        rw, rs, rids = (full_w if reason_w is None else reason_w,
                        full_scale if reason_scale is None else reason_scale,
                        short_ids)
    if rw.dtype != torch.float8_e4m3fn or short_w.dtype != rw.dtype:
        raise ValueError('Head weights must be float8_e4m3fn')
    if rs.dtype != torch.float32 or short_scale.dtype != torch.float32:
        raise ValueError('Head scales must be float32')
    if short_ids.dtype != torch.long or (has_reason_short and reason_ids.dtype != torch.long):
        raise ValueError('short_ids and reason_ids must be int64 real vocabulary IDs')
    tensors = (rw, rs, rids, short_w, short_scale, short_ids, reasoning_phase)
    if any(t.device != x.device or not t.is_contiguous() for t in tensors):
        raise ValueError('All head inputs must be contiguous on the activation device')
    hidden = x.shape[-1]
    vocab = int(vocab_size) if vocab_size is not None else full_w.shape[0]
    reason_n, shortlist = rw.shape[0], short_w.shape[0]
    if (rw.shape != (reason_n, hidden) or short_w.shape != (shortlist, hidden)
            or rs.numel() != reason_n or short_scale.numel() != shortlist
            or short_ids.numel() != shortlist or not 0 < shortlist <= vocab
            or (has_reason_short and (reason_ids.numel() != reason_n or not 0 < reason_n <= vocab))):
        raise ValueError('Head shape mismatch')
    x2d = x.reshape(-1, hidden).contiguous()
    rows = x2d.shape[0]
    if rows > 16:
        raise ValueError('This experimental MTP head supports at most 16 activation rows')
    if compact_reason_out:
        out = torch.empty((rows, reason_n), dtype=torch.float32, device=x.device)
        out_cols = reason_n
    else:
        # Every call, including a full -> short transition, gets zero proposal mass
        # off the active support. The sentinel avoids all--inf LSE chunks in the sampler.
        out = torch.full((rows, vocab), -1e30, dtype=torch.float32, device=x.device)
        out_cols = vocab
    max_n = reason_n if compact_reason_out else max(reason_n, shortlist)
    profile = get_arch_profile(x.device)
    block_h = profile.draft_block_h
    use_fp16 = profile.draft_use_fp16
    num_stages = 2 if profile.is_sm80_family else 3
    _phase_draft_kernel[(triton.cdiv(max_n, 64),)](
        x2d, rw, rs, rids, short_w, short_scale, short_ids, reasoning_phase, out,
        float(reason_temp), float(action_temp),
        M=rows, V=vocab, REASON_N=reason_n, SHORT_N=shortlist,
        HAS_REASON_IDS=has_reason_short, COMPACT_REASON_OUT=compact_reason_out,
        H=hidden, BLOCK_M=16, BLOCK_N=64, BLOCK_H=block_h, USE_FP16=use_fp16,
        num_warps=4, num_stages=num_stages)
    return out.reshape(*x.shape[:-1], out_cols)


@triton.jit
def _phase_draft_bf16_kernel(
    X, REASON_W, REASON_S, REASON_IDS, SHORT_W, SHORT_IDS,
    PHASE, OUT,
    reason_temp, action_temp,
    M: tl.constexpr, V: tl.constexpr, REASON_N: tl.constexpr,
    SHORT_N: tl.constexpr, HAS_REASON_IDS: tl.constexpr,
    COMPACT_REASON_OUT: tl.constexpr,
    USE_W8_REASON: tl.constexpr,
    H: tl.constexpr, BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_H: tl.constexpr,
):
    tile = tl.program_id(0)
    reasoning = tl.load(PHASE)
    if COMPACT_REASON_OUT and not reasoning:
        return
    rows = tl.arange(0, BLOCK_M)
    cols = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    temp = tl.where(reasoning, reason_temp, action_temp).to(tl.float32)
    if reasoning:
        if tile * BLOCK_N < REASON_N:
            acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
            if USE_W8_REASON:
                r_scale = tl.load(REASON_S + cols, cols < REASON_N, other=1.0).to(tl.bfloat16)
            for offset in tl.range(0, H, BLOCK_H):
                hs = offset + tl.arange(0, BLOCK_H)
                x = tl.load(X + rows[:, None] * H + hs[None, :],
                            (rows[:, None] < M) & (hs[None, :] < H), other=0.)
                w_raw = tl.load(
                    REASON_W + cols[:, None] * H + hs[None, :],
                    (cols[:, None] < REASON_N) & (hs[None, :] < H), other=0.)
                if USE_W8_REASON:
                    w_bf16 = w_raw.to(tl.bfloat16) * r_scale[:, None]
                    acc = tl.dot(x, tl.trans(w_bf16), acc=acc, out_dtype=tl.float32)
                else:
                    acc = tl.dot(x, tl.trans(w_raw), acc=acc, out_dtype=tl.float32)
            values = acc.to(tl.bfloat16).to(tl.float32)
            values = tl.where(temp == 1.0, values, values / temp)
            if COMPACT_REASON_OUT:
                tl.store(OUT + rows[:, None] * REASON_N + cols[None, :], values,
                         (rows[:, None] < M) & (cols[None, :] < REASON_N))
                return
            if HAS_REASON_IDS:
                output_cols = tl.load(REASON_IDS + cols, cols < REASON_N, other=0)
            else:
                output_cols = cols.to(tl.int64)
            tl.store(OUT + rows[:, None] * V + output_cols[None, :], values,
                     (rows[:, None] < M) & (cols[None, :] < REASON_N))
    else:
        if tile * BLOCK_N < SHORT_N:
            acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
            for offset in tl.range(0, H, BLOCK_H):
                hs = offset + tl.arange(0, BLOCK_H)
                x = tl.load(X + rows[:, None] * H + hs[None, :],
                            (rows[:, None] < M) & (hs[None, :] < H), other=0.)
                w_raw = tl.load(
                    SHORT_W + cols[:, None] * H + hs[None, :],
                    (cols[:, None] < SHORT_N) & (hs[None, :] < H), other=0.)
                acc = tl.dot(x, tl.trans(w_raw), acc=acc, out_dtype=tl.float32)
            values = acc.to(tl.bfloat16).to(tl.float32)
            values = tl.where(temp == 1.0, values, values / temp)
            output_cols = tl.load(SHORT_IDS + cols, cols < SHORT_N, other=0)
            tl.store(OUT + rows[:, None] * V + output_cols[None, :], values,
                     (rows[:, None] < M) & (cols[None, :] < SHORT_N))


def phase_adaptive_draft_head_bf16(
    x, full_w, short_w, short_ids, reasoning_phase,
    reason_w=None, reason_ids=None,
    reason_temp: float = 1.0, action_temp: float = 1.0,
    vocab_size: int | None = None,
    compact_reason_out: bool = False,
):
    """BF16 / INT8-lm_head variant of ``phase_adaptive_draft_head`` for SM80+/W4A16 (no FP8 ops)."""
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError('Phase-adaptive BF16 draft head requires CUDA BF16 activations')
    if reasoning_phase.dtype != torch.bool or reasoning_phase.numel() != 1:
        raise ValueError('reasoning_phase must be a scalar bool CUDA tensor')
    has_reason_short = reason_ids is not None
    use_w8_reason = False
    reason_scale = None
    if has_reason_short:
        if reason_w is None:
            raise ValueError('reason_w is required when reason_ids is provided')
        rw, rids = reason_w, reason_ids
    elif hasattr(full_w, "weight_int8"):
        use_w8_reason = True
        rw = full_w.weight_int8
        reason_scale = full_w.weight_scale.reshape(-1).contiguous()
        rids = short_ids
    else:
        rw, rids = (full_w if reason_w is None else reason_w), short_ids
    if not use_w8_reason and rw.dtype != torch.bfloat16:
        raise ValueError('BF16 head weights must be torch.bfloat16')
    if short_w.dtype != torch.bfloat16:
        raise ValueError('BF16 short_w must be torch.bfloat16')
    if short_ids.dtype != torch.long or (has_reason_short and reason_ids.dtype != torch.long):
        raise ValueError('short_ids and reason_ids must be int64 real vocabulary IDs')
    check_tensors = [rw, rids, short_w, short_ids, reasoning_phase]
    if reason_scale is not None:
        check_tensors.append(reason_scale)
    if any(t.device != x.device or not t.is_contiguous() for t in check_tensors):
        raise ValueError('All head inputs must be contiguous on the activation device')
    hidden = x.shape[-1]
    if vocab_size is not None:
        vocab = int(vocab_size)
    elif hasattr(full_w, "out_features"):
        vocab = int(full_w.out_features)
    else:
        vocab = int(full_w.shape[0])
    reason_n, shortlist = rw.shape[0], short_w.shape[0]
    if (rw.shape != (reason_n, hidden) or short_w.shape != (shortlist, hidden)
            or short_ids.numel() != shortlist or not 0 < shortlist <= vocab
            or (has_reason_short and (reason_ids.numel() != reason_n or not 0 < reason_n <= vocab))):
        raise ValueError('BF16 head shape mismatch')
    x2d = x.reshape(-1, hidden).contiguous()
    rows = x2d.shape[0]
    if rows > 16:
        raise ValueError('This experimental MTP head supports at most 16 activation rows')
    if compact_reason_out:
        out = torch.empty((rows, reason_n), dtype=torch.float32, device=x.device)
        out_cols = reason_n
    else:
        out = torch.full((rows, vocab), -1e30, dtype=torch.float32, device=x.device)
        out_cols = vocab
    max_n = reason_n if compact_reason_out else max(reason_n, shortlist)
    profile = get_arch_profile(x.device)
    block_h = profile.draft_block_h
    num_stages = 2 if profile.is_sm80_family else 3
    _phase_draft_bf16_kernel[(triton.cdiv(max_n, 64),)](
        x2d, rw, (reason_scale if reason_scale is not None else short_ids), rids, short_w, short_ids,
        reasoning_phase, out,
        float(reason_temp), float(action_temp),
        M=rows, V=vocab, REASON_N=reason_n, SHORT_N=shortlist,
        HAS_REASON_IDS=has_reason_short, COMPACT_REASON_OUT=compact_reason_out,
        USE_W8_REASON=use_w8_reason,
        H=hidden, BLOCK_M=16, BLOCK_N=64, BLOCK_H=block_h,
        num_warps=4, num_stages=num_stages)
    return out.reshape(*x.shape[:-1], out_cols)
