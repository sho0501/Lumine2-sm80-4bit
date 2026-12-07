"""W4A16 (INT4 symmetric, group_size=128) linear layer for SM80 / SM86 / SM89.

Supports checkpoints exported by ``colab/quantize_lumine2_w4a16.py``
(``compressed-tensors`` ``pack-quantized`` layout: ``weight_packed`` [N, K//8] int32,
``weight_scale`` [N, K//group_size] bfloat16, symmetric zero-point 8), as well as
standard GPTQ layout (``qweight`` [K//8, N], ``scales`` [K//group_size, N]).

Backends (selected by ``W4A16_BACKEND=auto|marlin|triton|torch``):
  * ``marlin``: native Marlin CUDA kernel (via ``vllm._custom_ops`` or ``gptqmodel``
    if installed), with load-time repacking and preallocated CUDA-graph workspace.
  * ``triton``: built-in zero-dependency Triton BF16xINT4 Tensor Core kernel
    (SM80+ compatible, CUDA-graph safe, no external compilation required).
  * ``torch``: pure PyTorch reference unpack + ``F.linear`` (CPU/GPU parity).
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Sequence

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


def detect_weight_quant(model_path: str | Path, requested: str | None = None) -> str:
    """Resolve ``WEIGHT_QUANT`` ('auto', 'fp8', or 'w4a16') from env and checkpoint files."""
    req = config.get_str("WEIGHT_QUANT") if requested is None else str(requested)
    if req in ("fp8", "w4a16"):
        return req
    if req != "auto":
        raise ValueError(f"WEIGHT_QUANT={req!r}; use one of auto, fp8, w4a16")
    root = Path(model_path)
    qcfg_path = root / "quant_config.json"
    if qcfg_path.is_file():
        try:
            qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))
            method = str(qcfg.get("quant_method", "")).lower()
            if "w4a16" in method or "marlin" in method or qcfg.get("bits") == 4:
                return "w4a16"
        except Exception:
            return "w4a16"
    cfg_path = root / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            qc = cfg.get("quantization_config") or {}
            if isinstance(qc, dict):
                fmt = str(qc.get("format", "")).lower()
                qmethod = str(qc.get("quant_method", "")).lower()
                if "pack-quantized" in fmt or "marlin" in qmethod or "gptq" in qmethod or "awq" in qmethod:
                    return "w4a16"
        except Exception:
            pass
    return "fp8"


def load_quant_config(model_path: str | Path) -> dict:
    """Read ``quant_config.json`` if present, otherwise return ``{}``."""
    p = Path(model_path) / "quant_config.json"
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


_LAST_MARLIN_PROBE_ERROR: str | None = None


@lru_cache(maxsize=1)
def _probe_external_marlin():
    """Return (kind, ops_module) prioritizing:
    1) Prebuilt C-ABI Marlin shared library (ctypes DLL/.so)
    2) Compiled PyTorch Marlin extensions (sgl_kernel / vllm / gptqmodel)
    """
    global _LAST_MARLIN_PROBE_ERROR
    errors: list[str] = []
    try:
        from sash.kernels import marlin_c_loader
        dll_ops = marlin_c_loader.load_marlin_library()
        if dll_ops is not None:
            _LAST_MARLIN_PROBE_ERROR = None
            return ("marlin_dll", dll_ops)
        dll_err = marlin_c_loader.get_last_dll_error()
        if dll_err:
            errors.append(f"marlin_dll: {dll_err}")
    except Exception as exc:
        errors.append(f"marlin_dll: {type(exc).__name__}: {exc}")
    try:
        import sgl_kernel  # type: ignore
        from sgl_kernel import scalar_type as _sgl_st  # type: ignore
        if (
            hasattr(sgl_kernel, "gptq_marlin_gemm")
            and hasattr(sgl_kernel, "gptq_marlin_repack")
            and hasattr(_sgl_st, "scalar_types")
            and hasattr(_sgl_st.scalar_types, "uint4b8")
        ):
            _LAST_MARLIN_PROBE_ERROR = None
            return ("sgl_kernel", sgl_kernel)
        errors.append("sgl_kernel missing required gptq_marlin_* or scalar_types.uint4b8 attributes")
    except Exception as exc:
        errors.append(f"sgl_kernel: {type(exc).__name__}: {exc}")
    try:
        from vllm import _custom_ops as vllm_ops  # type: ignore
        if hasattr(vllm_ops, "gptq_marlin_gemm") and hasattr(vllm_ops, "gptq_marlin_repack"):
            _LAST_MARLIN_PROBE_ERROR = None
            return ("vllm", vllm_ops)
        errors.append("vllm._custom_ops missing gptq_marlin_gemm/repack")
    except Exception as exc:
        errors.append(f"vllm: {type(exc).__name__}: {exc}")
    try:
        import gptqmodel_marlin_kernels as gm_ops  # type: ignore
        if hasattr(gm_ops, "gptq_marlin_gemm") and hasattr(gm_ops, "gptq_marlin_repack"):
            _LAST_MARLIN_PROBE_ERROR = None
            return ("gptqmodel", gm_ops)
        errors.append("gptqmodel_marlin_kernels missing gptq_marlin_gemm/repack")
    except Exception as exc:
        errors.append(f"gptqmodel: {type(exc).__name__}: {exc}")
    _LAST_MARLIN_PROBE_ERROR = "; ".join(errors) if errors else "no Marlin package installed"
    return (None, None)


def get_marlin_probe_info() -> dict[str, str | None]:
    """Return probed external Marlin op kind and any diagnostic error string."""
    kind, _ = _probe_external_marlin()
    return {"kind": kind, "error": _LAST_MARLIN_PROBE_ERROR}


def resolve_w4a16_backend(requested: str | None = None, *, is_cuda: bool = True) -> str:
    """Resolve effective W4A16 backend ('marlin', 'triton', or 'torch')."""
    req = config.get_str("W4A16_BACKEND") if requested is None else str(requested)
    if req not in ("auto", "marlin", "triton", "torch"):
        raise ValueError(f"W4A16_BACKEND={req!r}; use auto, marlin, triton, or torch")
    if not is_cuda or req == "torch":
        return "torch"
    if req == "marlin":
        kind, _ = _probe_external_marlin()
        if kind is None:
            detail = _LAST_MARLIN_PROBE_ERROR or "no Marlin CUDA extension found"
            raise RuntimeError(f"W4A16_BACKEND=marlin requested, but Marlin CUDA extension unavailable ({detail})")
        return "marlin"
    if req == "triton":
        if not _HAS_TRITON:
            raise RuntimeError("W4A16_BACKEND=triton requested, but triton is not installed")
        return "triton"
    # auto
    if is_cuda and torch.cuda.is_available():
        # Marlin requires SM80+ (cp.async); pre-Ampere (Turing) always uses
        # the Triton W4A16 backend (Split-K GEMV decode, dequant+cuBLAS
        # prefill), regardless of whether a Marlin extension is importable.
        from sash.kernels.arch_profile import get_device_capability_cached, is_pre_ampere
        if is_pre_ampere(get_device_capability_cached()):
            return "triton" if _HAS_TRITON else "torch"
    kind, _ = _probe_external_marlin()
    if kind is not None:
        return "marlin"
    if _HAS_TRITON:
        return "triton"
    return "torch"


if _HAS_TRITON:
    @triton.jit
    def _w4a16_gemm_kernel(
        X_ptr, W_ptr, S_ptr, Out_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_sn, stride_sk,
        stride_om, stride_on,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """BF16 activation x symmetric INT4 (zp=8) weight GEMM/GEMV kernel.

        W_ptr holds [N, K//8] int32 with 8 nibbles packed along K; S_ptr holds
        [N, K//GROUP_SIZE] bfloat16 scales.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < N

        k_local = tl.arange(0, BLOCK_K)
        pack_local = k_local // 8
        bit_shift = (k_local % 8) * 4

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k_off in tl.range(0, K, BLOCK_K):
            offs_k = k_off + k_local
            k_mask = offs_k < K

            x = tl.load(
                X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)

            packed = tl.load(
                W_ptr + offs_n[:, None] * stride_wn + (k_off // 8 + pack_local)[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0,
            )
            nibbles = (packed >> bit_shift[None, :]) & 0xF

            sc = tl.load(
                S_ptr + offs_n * stride_sn + (k_off // GROUP_SIZE) * stride_sk,
                mask=n_mask,
                other=1.0,
            ).to(tl.bfloat16)

            w_dq = (nibbles - 8).to(tl.bfloat16) * sc[:, None]
            acc = tl.dot(x, tl.trans(w_dq), acc=acc, out_dtype=tl.float32)

        tl.store(
            Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc.to(tl.bfloat16),
            mask=m_mask[:, None] & n_mask[None, :],
        )


if _HAS_TRITON:
    @triton.jit
    def _w4a16_gemv_kernel(
        X_ptr, W_ptr, S_ptr, Out_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_sn, stride_sk,
        GROUP_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        MAX_M: tl.constexpr,
        STAGES: tl.constexpr,
    ):
        """W4A16 GEMV for small M (decode): one program per output row.

        Threads map along K so packed-weight loads coalesce; the K loop is
        software-pipelined (num_stages) which is what makes this fast on
        pre-Ampere parts — measured on a T4 at ~170 GB/s for M=1 and
        ~70-90 GB/s for M=4, versus ~10 GB/s for the GEMM-shaped kernel
        whose tl.dot lowers to emulated BF16 math on SM75 (Triton emits
        no tensor-core MMA there).  Dequantisation and accumulation are
        FP32; activations keep their native dtype (FP16 on SM75).
        """
        row = tl.program_id(0)
        acc = tl.zeros((MAX_M,), dtype=tl.float32)
        shifts = (tl.arange(0, 8) * 4)
        for k0 in tl.range(0, K, BLOCK_K, num_stages=STAGES):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            offs_p = k0 // 8 + tl.arange(0, BLOCK_K // 8)
            p_mask = (k0 + tl.arange(0, BLOCK_K // 8) * 8) < K
            packed = tl.load(
                W_ptr + row * stride_wn + offs_p * stride_wk,
                mask=p_mask, other=0)
            grp = (offs_p * 8) // GROUP_SIZE
            sc = tl.load(
                S_ptr + row * stride_sn + grp * stride_sk,
                mask=p_mask, other=0.0).to(tl.float32)
            nib = (packed[:, None] >> shifts[None, :]) & 0xF
            w = tl.reshape((nib - 8).to(tl.float32) * sc[:, None], (BLOCK_K,))
            offs_m = tl.arange(0, MAX_M)
            x = tl.load(
                X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)
            acc += tl.sum(w[None, :] * x.to(tl.float32), axis=1)
        tl.store(Out_ptr + tl.arange(0, MAX_M) * N + row, acc,
                 mask=tl.arange(0, MAX_M) < M)


def _triton_w4a16_gemv(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Small-M (decode) W4A16 via the row-per-program GEMV kernel; x is [M, K]."""
    M, K = x.shape
    N = w_packed.shape[0]
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    if M == 1:
        block_k, num_stages = 512, 3
    else:
        block_k, num_stages = 256, 4
    _w4a16_gemv_kernel[(N,)](
        x, w_packed, w_scale, out,
        M, N, K,
        x.stride(0), x.stride(1),
        w_packed.stride(0), w_packed.stride(1),
        w_scale.stride(0), w_scale.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_K=block_k,
        MAX_M=M,
        STAGES=num_stages,
        num_warps=2,
    )
    return out


def _select_w4a16_triton_config(
    m: int,
    n: int,
    group_size: int,
) -> tuple[int, int, int, int, int]:
    """Select (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) within 99 KB SMEM (SM86/SM89)."""
    block_k = min(64, group_size)
    if m <= 8:
        block_m = 16
        block_n = 16 if n <= 4096 else 32
        num_warps = 4
        num_stages = 2
    elif m <= 64:
        block_m = 32
        block_n = 64
        num_warps = 4
        num_stages = 2
    else:
        block_m = 64
        block_n = 64
        num_warps = 4
        num_stages = 2
    return block_m, block_n, block_k, num_warps, num_stages


def _triton_w4a16_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).contiguous()
    M, K = x2d.shape
    N = w_packed.shape[0]
    assert w_packed.shape[1] * 8 == K, f"K mismatch: x has {K}, w_packed has {w_packed.shape[1] * 8}"
    assert group_size in (32, 64, 128), f"Unsupported group_size={group_size}"
    assert K % group_size == 0

    if M <= 4 and x.is_cuda and group_size in (32, 64, 128):
        from sash.kernels.arch_profile import get_device_capability_cached, is_pre_ampere
        if is_pre_ampere(get_device_capability_cached(x.device)):
            return _triton_w4a16_gemv(x2d, w_packed, w_scale,
                                      group_size).reshape(*orig_shape[:-1], N)

    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    block_m, block_n, block_k, num_warps, num_stages = _select_w4a16_triton_config(M, N, group_size)

    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    _w4a16_gemm_kernel[grid](
        x2d, w_packed, w_scale, out,
        M, N, K,
        x2d.stride(0), x2d.stride(1),
        w_packed.stride(0), w_packed.stride(1),
        w_scale.stride(0), w_scale.stride(1),
        out.stride(0), out.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out.reshape(*orig_shape[:-1], N)


if _HAS_TRITON:
    @triton.jit
    def _unpack_int4_bf16_kernel(
        W_ptr, S_ptr, Out_ptr,
        K_PACK,
        stride_wn, stride_wk,
        stride_sn, stride_sk,
        stride_on, stride_ok,
        GROUP_SIZE: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Fused symmetric INT4 (zp=8) -> BF16 weight dequantization (1 int32 word = 8 elems)."""
        row = tl.program_id(0)
        p_blk = tl.program_id(1)
        p_offs = p_blk * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < K_PACK
        packed = tl.load(W_ptr + row * stride_wn + p_offs * stride_wk, mask=p_mask, other=0)
        g_offs = (p_offs * 8) // GROUP_SIZE
        sc = tl.load(S_ptr + row * stride_sn + g_offs * stride_sk, mask=p_mask, other=1.0).to(tl.bfloat16)
        shifts = tl.arange(0, 8) * 4
        nibbles = (packed[:, None] >> shifts[None, :]) & 0xF
        vals = (nibbles - 8).to(tl.bfloat16) * sc[:, None]
        out_offs = p_offs[:, None] * 8 + tl.arange(0, 8)[None, :]
        tl.store(
            Out_ptr + row * stride_on + out_offs * stride_ok,
            vals,
            mask=p_mask[:, None],
        )


def unpack_int4_nk_to_bf16(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    group_size: int = 128,
    zero_point: int = 8,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reference unpack of [N, K//8] int32 + [N, K//gs] scale -> [N, K] out_dtype."""
    n, k_pack = w_packed.shape
    k = k_pack * 8
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=w_packed.device)
    # [N, K//8, 8] -> [N, K]
    nibbles = ((w_packed.unsqueeze(-1) >> shifts) & 0xF).reshape(n, k)
    signed = (nibbles - zero_point).to(out_dtype)
    scales_exp = w_scale.to(out_dtype).repeat_interleave(group_size, dim=1)
    return signed * scales_exp


def unpack_int4_nk_to_bf16_fast(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    group_size: int = 128,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fast CUDA Triton unpack (zp=8) -> [N, K] out_dtype, falling back to reference unpack on CPU."""
    if _HAS_TRITON and w_packed.is_cuda and group_size in (32, 64, 128):
        n, k_pack = w_packed.shape
        k = k_pack * 8
        out = torch.empty((n, k), dtype=out_dtype, device=w_packed.device)
        block_p = 32
        grid = (n, triton.cdiv(k_pack, block_p))
        _unpack_int4_bf16_kernel[grid](
            w_packed, w_scale, out,
            k_pack,
            w_packed.stride(0), w_packed.stride(1),
            w_scale.stride(0), w_scale.stride(1),
            out.stride(0), out.stride(1),
            GROUP_SIZE=group_size,
            BLOCK_P=block_p,
            num_warps=4,
            num_stages=1,
        )
        return out
    return unpack_int4_nk_to_bf16(w_packed, w_scale, group_size=group_size, out_dtype=out_dtype)


def _dequant_cublas_w4a16(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Unpack INT4->activation dtype on the fly and run native cuBLAS linear (fast for large-M Prefill)."""
    w_full = unpack_int4_nk_to_bf16_fast(w_packed, w_scale, group_size=group_size,
                                         out_dtype=x.dtype)
    return F.linear(x, w_full)


if _HAS_TRITON:
    @triton.jit
    def _w8a16_gemv_kernel(
        X_ptr, W_ptr, WS_ptr, Bias_ptr, Out_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_om, stride_on,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused INT8 weight x BF16 activation GEMM/GEMV for small M (e.g. lm_head M=1..4)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k_off in tl.range(0, K, BLOCK_K):
            offs_k = k_off + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            x = tl.load(
                X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w = tl.load(
                W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0,
            ).to(tl.bfloat16)
            acc = tl.dot(x, tl.trans(w), acc=acc, out_dtype=tl.float32)

        ws = tl.load(WS_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc * ws[None, :]
        if HAS_BIAS:
            b = tl.load(Bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc + b[None, :]
        tl.store(
            Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc.to(tl.bfloat16),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _rms_norm_gated_bf16_kernel(
        OUT_ptr, Z_ptr, W_ptr, Y_ptr,
        stride_o_tok, stride_o_head,
        stride_z_tok, stride_z_head,
        stride_y_tok, stride_y_head,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """Fused per-head RMSNorm(out) * w * silu(z) in BF16 for GDN prefill."""
        tok = tl.program_id(0)
        head = tl.program_id(1)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        o = tl.load(
            OUT_ptr + tok * stride_o_tok + head * stride_o_head + cols, mask=mask, other=0.0
        ).to(tl.float32)
        z = tl.load(
            Z_ptr + tok * stride_z_tok + head * stride_z_head + cols, mask=mask, other=0.0
        ).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.bfloat16)
        rms_inv = tl.rsqrt(tl.sum(o * o) / D + EPS)
        normed = (o * rms_inv).to(tl.bfloat16) * w
        silu_z = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
        tl.store(
            Y_ptr + tok * stride_y_tok + head * stride_y_head + cols,
            normed * silu_z,
            mask=mask,
        )

    @triton.jit
    def _fp8_quant_amax_1d_kernel(X_ptr, Amax_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X_ptr + offs, mask=offs < N, other=0.0).to(tl.float32)
        tl.atomic_max(Amax_ptr, tl.max(tl.abs(x)))

    @triton.jit
    def _fp8_quant_apply_pad16_kernel(
        X_ptr, Out_ptr, Amax_ptr,
        N_valid, N_total,
        FP8MAX: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Apply global FP8 scale to [0..N_valid) and zero-fill [N_valid..N_total) in 1 pass."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        amax = tl.maximum(tl.load(Amax_ptr), 1e-12)
        scale = FP8MAX / amax
        is_valid = offs < N_valid
        x = tl.load(X_ptr + offs, mask=is_valid, other=0.0).to(tl.float32)
        q = tl.clamp(x * scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
        tl.store(Out_ptr + offs, q, mask=offs < N_total)

    @triton.jit
    def _gemma_rms_norm_amax_kernel(
        X_ptr, W_ptr, O_ptr, Amax_ptr,
        stride_x_row,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
        EPS: tl.constexpr,
    ):
        row = tl.program_id(0)
        xp = X_ptr + row * stride_x_row
        op = O_ptr + row * D
        ss = tl.zeros([BLOCK], dtype=tl.float32)
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            x = tl.load(xp + cols, mask=cols < D, other=0.0).to(tl.float32)
            ss += x * x
        rms_inv = tl.rsqrt(tl.sum(ss) / D + EPS)
        amax = 0.0
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < D
            x = tl.load(xp + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            normed = (x * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)
            tl.store(op + cols, normed, mask=mask)
            amax = tl.maximum(amax, tl.max(tl.where(mask, tl.abs(normed.to(tl.float32)), 0.0)))
        tl.atomic_max(Amax_ptr, amax)

    @triton.jit
    def _fused_add_gemma_rms_norm_amax_kernel(
        X_ptr, R_ptr, W_ptr, O_ptr, Amax_ptr,
        stride_x_row, stride_r_row,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
        EPS: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        xp = X_ptr + row * stride_x_row + cols
        x = tl.load(xp, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R_ptr + row * stride_r_row + cols, mask=mask, other=0.0).to(tl.float32)
        nx = (x + r).to(tl.bfloat16)
        tl.store(xp, nx, mask=mask)
        xf = nx.to(tl.float32)
        rms_inv = tl.rsqrt(tl.sum(xf * xf) / D + EPS)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        normed = (xf * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)
        tl.store(O_ptr + row * D + cols, normed, mask=mask)
        tl.atomic_max(Amax_ptr, tl.max(tl.where(mask, tl.abs(normed.to(tl.float32)), 0.0)))

    @triton.jit
    def _fused_silu_mul_amax_kernel(
        GATE_ptr, UP_ptr, OUT_ptr, Amax_ptr,
        stride_g_row, stride_u_row,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK + tl.arange(0, BLOCK)
        mask = cols < D
        g = tl.load(GATE_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(UP_ptr + row * stride_u_row + cols, mask=mask, other=0.0).to(tl.float32)
        res = ((g * (1.0 / (1.0 + tl.exp(-g)))) * u).to(tl.bfloat16)
        tl.store(OUT_ptr + row * D + cols, res, mask=mask)
        tl.atomic_max(Amax_ptr, tl.max(tl.where(mask, tl.abs(res.to(tl.float32)), 0.0)))

    @triton.jit
    def _fused_sigmoid_mul_amax_kernel(
        X_ptr, GATE_ptr, OUT_ptr, Amax_ptr,
        stride_x_row, stride_g_row,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK + tl.arange(0, BLOCK)
        mask = cols < D
        x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(GATE_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
        res = (x * (1.0 / (1.0 + tl.exp(-g)))).to(tl.bfloat16)
        tl.store(OUT_ptr + row * D + cols, res, mask=mask)
        tl.atomic_max(Amax_ptr, tl.max(tl.where(mask, tl.abs(res.to(tl.float32)), 0.0)))

    @triton.jit
    def _rms_norm_gated_bf16_amax_kernel(
        OUT_ptr, Z_ptr, W_ptr, Y_ptr, Amax_ptr,
        stride_o_tok, stride_o_head,
        stride_z_tok, stride_z_head,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
        EPS: tl.constexpr,
    ):
        tok = tl.program_id(0)
        head = tl.program_id(1)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        o = tl.load(
            OUT_ptr + tok * stride_o_tok + head * stride_o_head + cols, mask=mask, other=0.0
        ).to(tl.float32)
        z = tl.load(
            Z_ptr + tok * stride_z_tok + head * stride_z_head + cols, mask=mask, other=0.0
        ).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.bfloat16)
        rms_inv = tl.rsqrt(tl.sum(o * o) / D + EPS)
        normed = (o * rms_inv).to(tl.bfloat16) * w
        silu_z = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
        res = normed * silu_z
        tl.store(Y_ptr + tok * (H * D) + head * D + cols, res, mask=mask)
        tl.atomic_max(Amax_ptr, tl.max(tl.where(mask, tl.abs(res.to(tl.float32)), 0.0)))

    @triton.jit
    def _fp8_quant_rowwise_pad16_kernel(
        X_ptr, Out_ptr, Scale_ptr,
        M, K,
        stride_xm, stride_xk,
        stride_om, stride_ok,
        BLOCK_K: tl.constexpr,
        FP8MAX: tl.constexpr,
    ):
        """Per-row dynamic FP8 quantization padded to 16 rows for torch._scaled_mm."""
        row = tl.program_id(0)
        if row >= M:
            tl.store(Scale_ptr + row, 1.0)
            z_zero = tl.zeros((BLOCK_K,), dtype=tl.float32).to(tl.float8e4nv)
            for k_off in tl.range(0, K, BLOCK_K):
                cols = k_off + tl.arange(0, BLOCK_K)
                tl.store(Out_ptr + row * stride_om + cols * stride_ok, z_zero, mask=cols < K)
            return

        amax_vec = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for k_off in tl.range(0, K, BLOCK_K):
            cols = k_off + tl.arange(0, BLOCK_K)
            x = tl.load(X_ptr + row * stride_xm + cols * stride_xk, mask=cols < K, other=0.0).to(tl.float32)
            amax_vec = tl.maximum(amax_vec, tl.abs(x))
        amax = tl.maximum(tl.max(amax_vec), 1e-12)
        scale = amax / FP8MAX
        inv_scale = FP8MAX / amax
        tl.store(Scale_ptr + row, scale.to(tl.float32))

        for k_off in tl.range(0, K, BLOCK_K):
            cols = k_off + tl.arange(0, BLOCK_K)
            x = tl.load(X_ptr + row * stride_xm + cols * stride_xk, mask=cols < K, other=0.0).to(tl.float32)
            q = tl.clamp(x * inv_scale, -FP8MAX, FP8MAX).to(tl.float8e4nv)
            tl.store(Out_ptr + row * stride_om + cols * stride_ok, q, mask=cols < K)


def _triton_w8a16_gemv(
    x: torch.Tensor,
    weight_int8: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused INT8 weight x BF16 activation GEMV without materializing BF16 weights."""
    orig_shape = x.shape
    n, k = weight_int8.shape
    x2d = x.reshape(-1, k)
    m = x2d.shape[0]
    ws_flat = weight_scale.reshape(n)
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    has_bias = bias is not None
    bias_ptr = bias.reshape(n) if has_bias else ws_flat
    block_m, block_n, block_k = 16, 64, 128
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _w8a16_gemv_kernel[grid](
        x2d, weight_int8, ws_flat, bias_ptr, out,
        m, n, k,
        x2d.stride(0), x2d.stride(1),
        weight_int8.stride(0), weight_int8.stride(1),
        out.stride(0), out.stride(1),
        HAS_BIAS=has_bias,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=2,
    )
    return out.reshape(*orig_shape[:-1], n)


def fused_rms_norm_gated_bf16(
    out: torch.Tensor,
    z: torch.Tensor,
    w: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused per-head RMSNorm(out) * w * silu(z) in BF16 (CUDA Triton fast path)."""
    if not (_HAS_TRITON and out.is_cuda):
        x = out.float()
        rms_inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = (x * rms_inv).to(out.dtype) * w.to(out.dtype)
        return normed * F.silu(z.float()).to(out.dtype)
    if out.stride(-1) != 1:
        out = out.contiguous()
    if z.stride(-1) != 1:
        z = z.contiguous()
    if out.ndim == 2:
        o3 = out.unsqueeze(1)
        z3 = z.unsqueeze(1)
        squeeze_mid = True
    else:
        o3 = out.reshape(-1, out.shape[-2], out.shape[-1])
        z3 = z.reshape(-1, z.shape[-2], z.shape[-1])
        squeeze_mid = False
    tokens, heads, dim = o3.shape
    y = torch.empty((tokens, heads, dim), dtype=out.dtype, device=out.device)
    block = triton.next_power_of_2(dim)
    _rms_norm_gated_bf16_kernel[(tokens, heads)](
        o3, z3, w, y,
        o3.stride(0), o3.stride(1),
        z3.stride(0), z3.stride(1),
        y.stride(0), y.stride(1),
        D=dim,
        BLOCK=block,
        EPS=eps,
        num_warps=4 if block <= 256 else 8,
    )
    if squeeze_mid:
        return y.squeeze(1)
    return y.reshape(*out.shape)


_FP8MAX_CONST = 448.0


def _fp8_quant_rowwise_pad16(x2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [M, K] BF16 -> ([M_pad, K] e4m3fn, [M_pad, 1] fp32) with M_pad % 16 == 0."""
    m, k = x2d.shape
    m_pad = ((m + 15) // 16) * 16
    if not (_HAS_TRITON and x2d.is_cuda):
        amax = x2d.detach().float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        q_f32 = (x2d.float() * (_FP8MAX_CONST / amax)).clamp(-_FP8MAX_CONST, _FP8MAX_CONST)
        s = (amax / _FP8MAX_CONST).to(torch.float32)
        if m_pad > m:
            q_f32 = F.pad(q_f32, (0, 0, 0, m_pad - m))
            s = F.pad(s, (0, 0, 0, m_pad - m), value=1.0)
        return q_f32.to(torch.float8_e4m3fn).contiguous(), s.contiguous()
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    out_q = torch.empty((m_pad, k), dtype=torch.float8_e4m3fn, device=x2d.device)
    out_s = torch.empty((m_pad, 1), dtype=torch.float32, device=x2d.device)
    block_k = 2048 if k >= 2048 else max(128, triton.next_power_of_2(k))
    _fp8_quant_rowwise_pad16_kernel[(m_pad,)](
        x2d, out_q, out_s,
        m, k,
        x2d.stride(0), x2d.stride(1),
        out_q.stride(0), out_q.stride(1),
        BLOCK_K=block_k,
        FP8MAX=_FP8MAX_CONST,
        num_warps=8,
    )
    return out_q, out_s


def _apply_fp8_pad16_from_amax(bf16_2d: torch.Tensor, amax: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize contiguous [M, K] BF16 -> ([M_pad, K] e4m3fn, [1] fp32) in a single pass with zero F.pad."""
    m, k = bf16_2d.shape
    m_pad = ((m + 15) // 16) * 16
    n_valid = m * k
    n_total = m_pad * k
    if _HAS_TRITON and bf16_2d.is_cuda:
        flat = bf16_2d.reshape(-1)
        out_fp8 = torch.empty((m_pad, k), dtype=torch.float8_e4m3fn, device=bf16_2d.device)
        block = 1024
        grid = (triton.cdiv(n_total, block),)
        _fp8_quant_apply_pad16_kernel[grid](
            flat,
            out_fp8.reshape(-1),
            amax,
            n_valid,
            n_total,
            FP8MAX=_FP8MAX_CONST,
            BLOCK=block,
        )
        return out_fp8, (amax.clamp(min=1e-12) / _FP8MAX_CONST)
    amax_c = amax.clamp(min=1e-12)
    q = (bf16_2d.float() * (_FP8MAX_CONST / amax_c)).clamp(-_FP8MAX_CONST, _FP8MAX_CONST)
    if m_pad > m:
        q = F.pad(q, (0, 0, 0, m_pad - m))
    return q.to(torch.float8_e4m3fn).contiguous(), (amax_c / _FP8MAX_CONST).to(torch.float32).reshape(1)


def _fp8_quant_tensor_pad16(x2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor FP8 quantize [M, K] BF16 -> ([M_pad, K] e4m3fn, [1] fp32) for fast _scaled_mm."""
    if x2d.stride(-1) != 1 or not x2d.is_contiguous():
        x2d = x2d.contiguous()
    m, k = x2d.shape
    if _HAS_TRITON and x2d.is_cuda:
        flat = x2d.reshape(-1)
        n_valid = m * k
        amax = torch.zeros(1, dtype=torch.float32, device=x2d.device)
        _fp8_quant_amax_1d_kernel[(triton.cdiv(n_valid, 1024),)](flat, amax, n_valid, BLOCK=1024)
        return _apply_fp8_pad16_from_amax(x2d, amax)
    amax = x2d.detach().float().abs().max().clamp(min=1e-12).reshape(1)
    return _apply_fp8_pad16_from_amax(x2d, amax)


def gemma_rms_norm_fp8_tensor_pad16(
    x: torch.Tensor,
    w: torch.Tensor,
    eps: float = 1e-6,
    *,
    return_bf16: bool = False,
):
    """Fused GemmaRMSNorm + per-tensor pad-16 FP8 quant -> (fp8_pad16, scale_a) or (bf16, fp8_pad16, scale_a)."""
    orig_shape = x.shape
    d = orig_shape[-1]
    x2d = x.reshape(-1, d)
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    rows = x2d.shape[0]
    if _HAS_TRITON and x.is_cuda:
        bf16 = torch.empty((rows, d), dtype=x.dtype, device=x.device)
        amax = torch.zeros(1, dtype=torch.float32, device=x.device)
        block = min(4096, triton.next_power_of_2(d))
        _gemma_rms_norm_amax_kernel[(rows,)](
            x2d, w, bf16, amax,
            x2d.stride(0),
            D=d, BLOCK=block, EPS=eps,
            num_warps=max(1, min(16, block // 64)),
        )
        fp8_out, sa = _apply_fp8_pad16_from_amax(bf16, amax)
    else:
        xf = x2d.float()
        rms_inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        bf16 = (xf * rms_inv).to(x.dtype) * (1.0 + w.float()).to(x.dtype)
        bf16 = bf16.contiguous()
        fp8_out, sa = _fp8_quant_tensor_pad16(bf16)
    if return_bf16:
        return bf16.reshape(orig_shape), fp8_out, sa
    return fp8_out, sa


def fused_add_gemma_rms_norm_fp8_tensor_pad16(
    x: torch.Tensor,
    r: torch.Tensor,
    w: torch.Tensor,
    eps: float = 1e-6,
    *,
    return_bf16: bool = False,
):
    """In-place x += r + GemmaRMSNorm + per-tensor pad-16 FP8 quant."""
    orig_shape = x.shape
    d = orig_shape[-1]
    x2d = x.reshape(-1, d)
    r2d = r.reshape(-1, d)
    rows = x2d.shape[0]
    if _HAS_TRITON and x.is_cuda and d <= 4096 and x2d.stride(-1) == 1 and r2d.stride(-1) == 1:
        bf16 = torch.empty((rows, d), dtype=x.dtype, device=x.device)
        amax = torch.zeros(1, dtype=torch.float32, device=x.device)
        block = triton.next_power_of_2(d)
        _fused_add_gemma_rms_norm_amax_kernel[(rows,)](
            x2d, r2d, w, bf16, amax,
            x2d.stride(0), r2d.stride(0),
            D=d, BLOCK=block, EPS=eps,
            num_warps=max(1, min(16, block // 64)),
        )
        fp8_out, sa = _apply_fp8_pad16_from_amax(bf16, amax)
        if return_bf16:
            return bf16.reshape(orig_shape), fp8_out, sa
        return fp8_out, sa
    x.add_(r)
    return gemma_rms_norm_fp8_tensor_pad16(x, w, eps=eps, return_bf16=return_bf16)


def fused_silu_mul_fp8_tensor_pad16(
    gate: torch.Tensor,
    up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused silu(gate) * up + per-tensor pad-16 FP8 quant (handles strided gate/up views)."""
    d = gate.shape[-1]
    gate2d = gate.reshape(-1, d)
    up2d = up.reshape(-1, d)
    if gate2d.stride(-1) != 1:
        gate2d = gate2d.contiguous()
    if up2d.stride(-1) != 1:
        up2d = up2d.contiguous()
    rows = gate2d.shape[0]
    if _HAS_TRITON and gate.is_cuda:
        bf16 = torch.empty((rows, d), dtype=gate.dtype, device=gate.device)
        amax = torch.zeros(1, dtype=torch.float32, device=gate.device)
        block = min(1024, triton.next_power_of_2(d))
        _fused_silu_mul_amax_kernel[(rows, triton.cdiv(d, block))](
            gate2d, up2d, bf16, amax,
            gate2d.stride(0), up2d.stride(0),
            D=d, BLOCK=block,
            num_warps=max(1, min(8, block // 64)),
        )
        return _apply_fp8_pad16_from_amax(bf16, amax)
    bf16 = (F.silu(gate2d.float()) * up2d.float()).to(gate.dtype).contiguous()
    return _fp8_quant_tensor_pad16(bf16)


def fused_sigmoid_mul_fp8_tensor_pad16(
    x: torch.Tensor,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused x * sigmoid(gate) + per-tensor pad-16 FP8 quant."""
    d = x.shape[-1]
    x2d = x.reshape(-1, d)
    g2d = gate.reshape(-1, d)
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    if g2d.stride(-1) != 1:
        g2d = g2d.contiguous()
    rows = x2d.shape[0]
    if _HAS_TRITON and x.is_cuda:
        bf16 = torch.empty((rows, d), dtype=x.dtype, device=x.device)
        amax = torch.zeros(1, dtype=torch.float32, device=x.device)
        block = min(1024, triton.next_power_of_2(d))
        _fused_sigmoid_mul_amax_kernel[(rows, triton.cdiv(d, block))](
            x2d, g2d, bf16, amax,
            x2d.stride(0), g2d.stride(0),
            D=d, BLOCK=block,
            num_warps=max(1, min(8, block // 64)),
        )
        return _apply_fp8_pad16_from_amax(bf16, amax)
    bf16 = (x2d.float() * torch.sigmoid(g2d.float())).to(x.dtype).contiguous()
    return _fp8_quant_tensor_pad16(bf16)


def fused_rms_norm_gated_fp8_tensor_pad16(
    out: torch.Tensor,
    z: torch.Tensor,
    w: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused per-head RMSNorm(out) * w * silu(z) + per-tensor pad-16 FP8 quant."""
    if _HAS_TRITON and out.is_cuda:
        if out.stride(-1) != 1:
            out = out.contiguous()
        if z.stride(-1) != 1:
            z = z.contiguous()
        o3 = out.unsqueeze(1) if out.ndim == 2 else out.reshape(-1, out.shape[-2], out.shape[-1])
        z3 = z.unsqueeze(1) if z.ndim == 2 else z.reshape(-1, z.shape[-2], z.shape[-1])
        tokens, heads, dim = o3.shape
        bf16 = torch.empty((tokens, heads * dim), dtype=out.dtype, device=out.device)
        amax = torch.zeros(1, dtype=torch.float32, device=out.device)
        block = triton.next_power_of_2(dim)
        _rms_norm_gated_bf16_amax_kernel[(tokens, heads)](
            o3, z3, w, bf16, amax,
            o3.stride(0), o3.stride(1),
            z3.stride(0), z3.stride(1),
            H=heads, D=dim, BLOCK=block, EPS=eps,
            num_warps=4 if block <= 256 else 8,
        )
        return _apply_fp8_pad16_from_amax(bf16, amax)
    bf16 = fused_rms_norm_gated_bf16(out, z, w, eps=eps)
    dim_flat = out.shape[-1] if out.ndim == 2 else (out.shape[-2] * out.shape[-1])
    return _fp8_quant_tensor_pad16(bf16.reshape(-1, dim_flat))


def fp8_quant_w_tensor_1d(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 weight per-tensor -> ([N, K] e4m3fn, [1] fp32)."""
    amax = w_bf16.detach().float().abs().max().clamp(min=1e-12)
    w_fp8 = (w_bf16.float() * (_FP8MAX_CONST / amax)).clamp(-_FP8MAX_CONST, _FP8MAX_CONST).to(torch.float8_e4m3fn)
    w_s = (amax / _FP8MAX_CONST).to(torch.float32).reshape(1).contiguous()
    return w_fp8.contiguous(), w_s


def _nk_to_gptq_qweight(w_packed_nk: torch.Tensor) -> torch.Tensor:
    """Convert compressed-tensors [N, K//8] int32 (packed along K) -> GPTQ [K//8, N] int32."""
    n, k_pack = w_packed_nk.shape
    k = k_pack * 8
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=w_packed_nk.device)
    nibbles = ((w_packed_nk.unsqueeze(-1) >> shifts) & 0xF).reshape(n, k)  # [N, K]
    kn = nibbles.t().contiguous().reshape(k_pack, 8, n)
    qweight = torch.zeros((k_pack, n), dtype=torch.int32, device=w_packed_nk.device)
    for i in range(8):
        qweight |= (kn[:, i, :] & 0xF) << (4 * i)
    return qweight.contiguous()


def _gptq_qweight_to_nk(qweight_kn: torch.Tensor) -> torch.Tensor:
    """Convert GPTQ [K//8, N] int32 (packed along K) -> [N, K//8] int32."""
    k_pack, n = qweight_kn.shape
    k = k_pack * 8
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=qweight_kn.device)
    nibbles = ((qweight_kn.unsqueeze(1) >> shifts.view(1, 8, 1)) & 0xF).reshape(k, n)
    nk = nibbles.t().contiguous().reshape(n, k_pack, 8)
    w_packed = torch.zeros((n, k_pack), dtype=torch.int32, device=qweight_kn.device)
    for i in range(8):
        w_packed |= (nk[:, :, i] & 0xF) << (4 * i)
    return w_packed.contiguous()


def _get_marlin_scale_perms() -> tuple[list[int], list[int]]:
    scale_perm = [i + 8 * j for i in range(8) for j in range(8)]
    scale_perm_single = [2 * i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25)]
    return scale_perm, scale_perm_single


def marlin_permute_scales(
    s: torch.Tensor,
    size_k: int,
    size_n: int,
    group_size: int,
) -> torch.Tensor:
    """Permute [K//group_size, N] BF16 scales into the layout expected by Marlin GEMM."""
    scale_perm, scale_perm_single = _get_marlin_scale_perms()
    if group_size < size_k and group_size != -1:
        s = s.reshape((-1, len(scale_perm)))[:, scale_perm]
    else:
        s = s.reshape((-1, len(scale_perm_single)))[:, scale_perm_single]
    return s.reshape((-1, size_n)).contiguous()


class W4A16MarlinLinear:
    """Linear projection backed by symmetric INT4 weights + BF16 scales (group_size=128)."""

    def __init__(
        self,
        w_packed: torch.Tensor,
        w_scale: torch.Tensor,
        *,
        group_size: int = 128,
        zero_point: int = 8,
        backend: str | None = None,
        prefill_fp8: bool | str | None = None,
    ):
        if w_packed.dtype != torch.int32 or w_packed.ndim != 2:
            raise ValueError(f"Expected 2D int32 w_packed, got {w_packed.dtype} {tuple(w_packed.shape)}")
        self.out_features = int(w_packed.shape[0])
        self.in_features = int(w_packed.shape[1]) * 8
        self.group_size = int(group_size)
        self.zero_point = int(zero_point)
        self.w_packed = w_packed.contiguous()
        # Scales live in the activation dtype: BF16 on SM80+, FP16 on
        # pre-Ampere (the Triton GEMV multiplies activations by scales
        # directly and Triton does not promote mixed FP16/BF16 operands).
        _scale_dtype = torch.bfloat16
        if w_packed.is_cuda and torch.cuda.is_available():
            from sash.kernels.arch_profile import get_device_capability_cached, is_pre_ampere
            if is_pre_ampere(get_device_capability_cached(w_packed.device)):
                _scale_dtype = torch.float16
        self.w_scale = w_scale.to(_scale_dtype).contiguous()

        req_backend = config.get_str("W4A16_BACKEND") if backend is None else str(backend)
        resolved = resolve_w4a16_backend(req_backend, is_cuda=self.w_packed.is_cuda)
        marlin_shape_ok = (
            self.out_features % 64 == 0
            and self.in_features % 128 == 0
            and self.group_size in (32, 64, 128)
        )
        if resolved == "marlin" and not marlin_shape_ok:
            if req_backend == "auto":
                resolved = "triton" if _HAS_TRITON else "torch"
            else:
                raise ValueError(
                    f"Marlin backend requires out_features%64==0, in_features%128==0, "
                    f"group_size in (32,64,128); got ({self.out_features}, {self.in_features}, gs={self.group_size})"
                )
        self.backend = resolved

        self._marlin_kind: str | None = None
        self._marlin_ops = None
        self._marlin_qtype = None
        self._marlin_w = None
        self._marlin_s = None
        self._marlin_zp = None
        self._marlin_g_idx = None
        self._marlin_sort_idx = None
        self._marlin_ws = None
        is_cuda_device = self.w_packed.device.type == "cuda"
        self._stream_min_m = int(config.get_int("W4A16_STREAM_FP8_MIN_M"))
        if isinstance(prefill_fp8, bool):
            mode = "resident" if prefill_fp8 else "off"
        elif isinstance(prefill_fp8, str):
            mode = resolve_w4a16_prefill_fp8_mode(prefill_fp8)
        elif self.backend == "marlin" and is_cuda_device:
            mode = resolve_w4a16_prefill_fp8_mode()
        else:
            mode = "off"
        self.prefill_fp8_mode = mode
        self._use_prefill_fp8 = mode == "resident"
        self._prefill_fp8_w: torch.Tensor | None = None
        self._prefill_fp8_s: torch.Tensor | None = None
        self._stream_fp8 = None

        if self.backend == "marlin":
            self._init_marlin_state()

    def _init_marlin_state(self) -> None:
        kind, ops = _probe_external_marlin()
        if ops is None:
            raise RuntimeError("Marlin CUDA ops unavailable")
        self._marlin_kind = kind
        dev = self.w_packed.device
        qweight_gptq = _nk_to_gptq_qweight(self.w_packed)
        scales_kn = self.w_scale.t().contiguous()
        if kind == "marlin_dll":
            self._marlin_w = ops.repack_gptq_int4(qweight_gptq, self.in_features, self.out_features)
            self._marlin_s = scales_kn
            self._marlin_ws = ops.get_shared_workspace(dev, max_m=32, max_n=self.out_features, max_k=self.in_features)
            self._marlin_ops = ops
        else:
            perm = torch.empty(0, dtype=torch.int32, device=dev)
            self._marlin_w = ops.gptq_marlin_repack(
                qweight_gptq, perm, self.in_features, self.out_features, 4
            )
            if hasattr(ops, "marlin_permute_scales"):
                self._marlin_s = ops.marlin_permute_scales(
                    scales_kn, self.in_features, self.out_features, self.group_size
                )
            else:
                self._marlin_s = marlin_permute_scales(
                    scales_kn, self.in_features, self.out_features, self.group_size
                )
            self._marlin_zp = torch.empty(0, dtype=torch.int32, device=dev)
            self._marlin_g_idx = torch.empty(0, dtype=torch.int32, device=dev)
            self._marlin_sort_idx = torch.empty(0, dtype=torch.int32, device=dev)
            self._marlin_ws = torch.zeros(
                max((self.out_features // 64) * 16, 4096), dtype=torch.int32, device=dev
            )
            if kind == "sgl_kernel":
                if hasattr(ops, "scalar_type"):
                    st_mod = ops.scalar_type
                else:
                    from sgl_kernel import scalar_type as st_mod  # type: ignore
                self._marlin_qtype = st_mod.scalar_types.uint4b8
            self._marlin_ops = ops
        if self._use_prefill_fp8 and self.out_features % 16 == 0 and self.in_features % 16 == 0:
            if self.zero_point == 8:
                w_bf16 = unpack_int4_nk_to_bf16_fast(
                    self.w_packed, self.w_scale, group_size=self.group_size
                )
            else:
                w_bf16 = unpack_int4_nk_to_bf16(
                    self.w_packed,
                    self.w_scale,
                    group_size=self.group_size,
                    zero_point=self.zero_point,
                )
            self._prefill_fp8_w, self._prefill_fp8_s = fp8_quant_w_tensor_1d(w_bf16)
        elif (
            self.prefill_fp8_mode == "streaming"
            and self.zero_point == 8
            and self.out_features % 64 == 0
            and self.in_features % 128 == 0
            and self.group_size in (32, 64, 128)
        ):
            from sash.kernels.w4a16_stream_fp8 import StreamFP8Weight

            if kind == "marlin_dll":
                repack_fn = lambda q, k, n: ops.repack_gptq_int4(q, k, n)
                stream_scales = self._marlin_s
            else:
                empty_perm = torch.empty(0, dtype=torch.int32, device=dev)
                repack_fn = lambda q, k, n: ops.gptq_marlin_repack(q, empty_perm, k, n, 4)
                stream_scales = scales_kn
            self._stream_fp8 = StreamFP8Weight.build(
                kind_key=kind,
                repack_fn=repack_fn,
                marlin_w=self._marlin_w,
                scales_kn=stream_scales,
                w_packed=self.w_packed,
                w_scale=self.w_scale,
                group_size=self.group_size,
            )
            if self._stream_fp8 is None:
                self.prefill_fp8_mode = "off"
        # Release raw packed weights after repacking so Marlin does not double VRAM usage.
        self.w_packed = None
        self.w_scale = None

    def fp8_prefill_ok(self, m: int) -> bool:
        """Return True when FP8 prefill should run for ``m`` tokens (resident >= 64, streaming >= min_m)."""
        if self._prefill_fp8_w is not None and m >= 64:
            return True
        return self._stream_fp8 is not None and m >= self._stream_min_m

    @property
    def has_fp8_prefill(self) -> bool:
        return self._prefill_fp8_w is not None or self._stream_fp8 is not None

    def forward_fp8_tensor(
        self,
        x_fp8: torch.Tensor,
        scale_a: torch.Tensor,
        orig_m: int,
        orig_shape: tuple[int, ...],
    ) -> torch.Tensor:
        """Execute FP8 weight _scaled_mm from pre-quantized pad-16 activation (resident or streaming)."""
        if self._prefill_fp8_w is not None:
            w_fp8 = self._prefill_fp8_w
            w_scale = self._prefill_fp8_s
        elif self._stream_fp8 is not None:
            w_fp8 = self._stream_fp8.materialize()
            w_scale = self._stream_fp8.w_scale
        else:
            raise RuntimeError("forward_fp8_tensor called without cached or streaming FP8 weights")
        out = torch._scaled_mm(
            x_fp8,
            w_fp8.t(),
            scale_a=scale_a,
            scale_b=w_scale,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )[:orig_m]
        return out.reshape(*orig_shape[:-1], self.out_features)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.backend == "marlin":
            orig = x.shape
            x2d = x.reshape(-1, self.in_features).contiguous()
            if self.fp8_prefill_ok(x2d.shape[0]):
                x_fp8, sa = _fp8_quant_tensor_pad16(x2d)
                return self.forward_fp8_tensor(x_fp8, sa, x2d.shape[0], orig)
            if self._marlin_kind == "marlin_dll":
                out = self._marlin_ops.gemm(
                    x2d,
                    self._marlin_w,
                    self._marlin_s,
                    self._marlin_ws,
                    x2d.shape[0],
                    self.out_features,
                    self.in_features,
                    self.group_size,
                )
            elif self._marlin_kind == "sgl_kernel":
                out = self._marlin_ops.gptq_marlin_gemm(
                    a=x2d,
                    c=None,
                    b_q_weight=self._marlin_w,
                    b_scales=self._marlin_s,
                    global_scale=None,
                    b_zeros=self._marlin_zp,
                    g_idx=self._marlin_g_idx,
                    perm=self._marlin_sort_idx,
                    workspace=self._marlin_ws,
                    b_q_type=self._marlin_qtype,
                    size_m=x2d.shape[0],
                    size_n=self.out_features,
                    size_k=self.in_features,
                    is_k_full=True,
                    use_atomic_add=False,
                    use_fp32_reduce=True,
                    is_zp_float=False,
                )
            else:
                # vLLM / gptqmodel ScalarType::uint4b8 id == 6 in gptq_marlin_gemm
                out = self._marlin_ops.gptq_marlin_gemm(
                    x2d,
                    self._marlin_w,
                    self._marlin_s,
                    self._marlin_zp,
                    self._marlin_g_idx,
                    self._marlin_sort_idx,
                    self._marlin_ws,
                    6,
                    x2d.shape[0],
                    self.out_features,
                    self.in_features,
                    True,
                    False,
                    False,
                    False,
                )
            return out.reshape(*orig[:-1], self.out_features)
        if self.backend == "triton":
            m_tokens = x.numel() // self.in_features
            if m_tokens >= 64:
                return _dequant_cublas_w4a16(x, self.w_packed, self.w_scale, self.group_size)
            return _triton_w4a16_gemm(x, self.w_packed, self.w_scale, self.group_size)
        w_full = unpack_int4_nk_to_bf16(
            self.w_packed, self.w_scale, group_size=self.group_size,
            zero_point=self.zero_point, out_dtype=x.dtype
        )
        return F.linear(x, w_full)

    @classmethod
    def from_safetensors(
        cls,
        sd: dict[str, torch.Tensor],
        prefix: str,
        device: str | torch.device,
        *,
        group_size: int = 128,
        backend: str | None = None,
        row_slice: tuple[int, int] | None = None,
        col_slice: tuple[int, int] | None = None,
    ) -> "W4A16MarlinLinear | BF16Linear":
        """Load one linear projection from compressed-tensors, GPTQ, or protected BF16 keys."""
        if f"{prefix}.weight_packed" in sd:
            wp = sd[f"{prefix}.weight_packed"]
            ws = sd[f"{prefix}.weight_scale"]
        elif f"{prefix}.qweight" in sd:
            wp = _gptq_qweight_to_nk(sd[f"{prefix}.qweight"])
            ws = sd[f"{prefix}.scales"].t().contiguous()
        elif f"{prefix}.weight" in sd:
            w = sd[f"{prefix}.weight"]
            if row_slice is not None:
                w = w[row_slice[0] : row_slice[1]]
            if col_slice is not None:
                w = w[:, col_slice[0] : col_slice[1]]
            _w_dtype = torch.bfloat16
            _dev = torch.device(device)
            if _dev.type == "cuda" and torch.cuda.is_available():
                from sash.kernels.arch_profile import get_device_capability_cached, is_pre_ampere
                if is_pre_ampere(get_device_capability_cached(_dev)):
                    _w_dtype = torch.float16
            return BF16Linear(w.contiguous().to(_w_dtype).to(device))
        else:
            raise KeyError(f"Missing W4A16 or BF16 tensors for prefix {prefix!r}")

        if row_slice is not None:
            r0, r1 = row_slice
            wp = wp[r0:r1].contiguous()
            ws = ws[r0:r1].contiguous()
        if col_slice is not None:
            c0, c1 = col_slice
            if c0 % group_size != 0 or c1 % group_size != 0:
                raise ValueError(f"col_slice {col_slice} must align to group_size={group_size}")
            wp = wp[:, c0 // 8 : c1 // 8].contiguous()
            ws = ws[:, c0 // group_size : c1 // group_size].contiguous()

        return cls(
            wp.to(device),
            ws.to(torch.bfloat16).to(device),
            group_size=group_size,
            backend=backend,
        )

    @classmethod
    def from_cat(
        cls,
        sd: dict[str, torch.Tensor],
        prefixes: Sequence[str],
        device: str | torch.device,
        *,
        group_size: int = 128,
        backend: str | None = None,
    ) -> "W4A16MarlinLinear | BF16Linear":
        """Concatenate multiple out_features-aligned projections (e.g. gate+up or q+k+v)."""
        if all(
            f"{pref}.weight" in sd and f"{pref}.weight_packed" not in sd and f"{pref}.qweight" not in sd
            for pref in prefixes
        ):
            w_cat = torch.cat([sd[f"{pref}.weight"] for pref in prefixes], dim=0).contiguous()
            return BF16Linear(w_cat.to(torch.bfloat16).to(device))

        wps, wss = [], []
        for pref in prefixes:
            if f"{pref}.weight_packed" in sd:
                wps.append(sd[f"{pref}.weight_packed"])
                wss.append(sd[f"{pref}.weight_scale"])
            elif f"{pref}.qweight" in sd:
                wps.append(_gptq_qweight_to_nk(sd[f"{pref}.qweight"]))
                wss.append(sd[f"{pref}.scales"].t().contiguous())
            else:
                raise KeyError(f"Missing W4A16 or BF16 tensors for prefix {pref!r}")
        wp = torch.cat(wps, dim=0).contiguous().to(device)
        ws = torch.cat(wss, dim=0).to(torch.bfloat16).contiguous().to(device)
        return cls(wp, ws, group_size=group_size, backend=backend)


class BF16Linear:
    """BF16 linear wrapper sharing the W4A16MarlinLinear call interface for protected layers."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None):
        self.weight = weight
        self.bias = bias
        self.out_features, self.in_features = weight.shape
        # Report the actual element type: on pre-Ampere hardware these
        # dense weights are FP16, elsewhere BF16.
        self.backend = "fp16" if weight.dtype == torch.float16 else "bf16"

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


def dequantize_int8_weight(
    weight_int8: torch.Tensor,
    weight_scale: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize symmetric per-channel INT8 weight [N, K] + scale [N, 1] -> dtype."""
    return weight_int8.to(dtype) * weight_scale.to(dtype)


class W8A16Linear:
    """Symmetric per-channel INT8 weight + BF16 activation linear wrapper (ViT / lm_head 8-bit)."""

    def __init__(
        self,
        weight_int8: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        chunk_rows: int = 32768,
    ):
        self.weight_int8 = weight_int8
        self.weight_scale = weight_scale
        self.bias = bias
        self.chunk_rows = int(chunk_rows)
        self.out_features, self.in_features = weight_int8.shape
        self.backend = "w8a16"

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if (
            _HAS_TRITON
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and (x.numel() // self.in_features) <= 16
            and self.in_features % 16 == 0
        ):
            return _triton_w8a16_gemv(x, self.weight_int8, self.weight_scale, self.bias)
        if self.out_features <= self.chunk_rows:
            w_bf16 = dequantize_int8_weight(self.weight_int8, self.weight_scale, dtype=x.dtype)
            return F.linear(x, w_bf16, self.bias)
        out = torch.empty((*x.shape[:-1], self.out_features), dtype=x.dtype, device=x.device)
        for r0 in range(0, self.out_features, self.chunk_rows):
            r1 = min(r0 + self.chunk_rows, self.out_features)
            w_chunk = dequantize_int8_weight(self.weight_int8[r0:r1], self.weight_scale[r0:r1], dtype=x.dtype)
            b_chunk = self.bias[r0:r1] if self.bias is not None else None
            out[..., r0:r1] = F.linear(x, w_chunk, b_chunk)
        return out

    def dequantize_rows(self, idx: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Dequantize a subset of output rows (e.g. MTP / grammar shortlists) to BF16."""
        return dequantize_int8_weight(self.weight_int8[idx], self.weight_scale[idx], dtype=dtype).contiguous()

    @classmethod
    def from_safetensors(
        cls,
        sd: dict[str, torch.Tensor],
        prefix: str,
        device: str | torch.device,
        *,
        bias: torch.Tensor | None = None,
        chunk_rows: int = 32768,
    ) -> "W8A16Linear":
        w8 = sd[f"{prefix}.weight_int8"].to(device)
        ws = sd[f"{prefix}.weight_scale"].to(torch.bfloat16).to(device)
        if bias is not None:
            bias = bias.to(torch.bfloat16).to(device)
        return cls(w8, ws, bias=bias, chunk_rows=chunk_rows)


EMBED_CPU_AUTO_VRAM_BYTES = 10_000_000_000
_TRUE_VALUES = {"1", "true", "on", "yes"}
_FALSE_VALUES = {"0", "false", "off", "no"}


def resolve_embed_tokens_cpu(
    requested: str | bool | None = None,
    *,
    total_vram_bytes: int | None = None,
    environ=None,
) -> bool:
    """Resolve whether embed_tokens lives in pinned CPU RAM (auto: <10 GB VRAM)."""
    if isinstance(requested, bool):
        return requested
    raw = config.get_str("EMBED_TOKENS_CPU", environ=environ) if requested is None else str(requested)
    val = ("auto" if raw is None else str(raw)).strip().lower()
    if val in _TRUE_VALUES:
        return True
    if val in _FALSE_VALUES:
        return False
    if val != "auto":
        raise ValueError(f"EMBED_TOKENS_CPU={raw!r}; use auto, 1, or 0")
    if total_vram_bytes is None:
        if not torch.cuda.is_available():
            return False
        total_vram_bytes = int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)
    return int(total_vram_bytes) < EMBED_CPU_AUTO_VRAM_BYTES


VIT_BF16_AUTO_VRAM_BYTES = 14_000_000_000


def _hw_supports_fp8() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from sash.kernels.arch_profile import get_arch_profile
        return bool(get_arch_profile().supports_fp8)
    except Exception:
        cap = torch.cuda.get_device_capability(torch.cuda.current_device())
        return cap >= (8, 9)


def resolve_vit_weight_dtype(
    requested: str | None = None,
    *,
    total_vram_bytes: int | None = None,
    supports_fp8: bool | None = None,
    environ=None,
) -> str:
    """Resolve effective ViT linear weight mode ('fp8', 'bf16', 'fp16', or 'w8a16').

    The dense 16-bit mode is reported as 'fp16' on pre-Ampere hardware,
    where the compute dtype (and therefore the dequantised ViT weights)
    is FP16, and as 'bf16' elsewhere; both select the same dense path in
    the loader, only the element type differs (it follows DTYPE).
    """
    req = config.get_str("VIT_WEIGHT_DTYPE", environ=environ) if requested is None else str(requested)
    val = ("auto" if req is None else str(req)).strip().lower()
    pre_ampere = False
    if torch.cuda.is_available():
        try:
            from sash.kernels.arch_profile import (
                get_device_capability_cached,
                is_pre_ampere,
            )
            pre_ampere = is_pre_ampere(get_device_capability_cached())
        except Exception:
            pre_ampere = False
    dense = "fp16" if pre_ampere else "bf16"
    if val in ("bf16", "fp16"):
        return dense
    if val == "w8a16":
        return val
    fp8_ok = _hw_supports_fp8() if supports_fp8 is None else bool(supports_fp8)
    if val == "fp8":
        return "fp8" if fp8_ok else dense
    if val != "auto":
        raise ValueError(f"VIT_WEIGHT_DTYPE={req!r}; use one of auto, fp8, bf16, fp16, w8a16")
    if fp8_ok:
        return "fp8"
    if total_vram_bytes is None:
        if not torch.cuda.is_available():
            return "w8a16"
        total_vram_bytes = int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)
    return dense if int(total_vram_bytes) >= VIT_BF16_AUTO_VRAM_BYTES else "w8a16"


W4A16_PREFILL_FP8_AUTO_VRAM_BYTES = 20_000_000_000


def resolve_w4a16_prefill_fp8_mode(
    requested: str | bool | None = None,
    *,
    total_vram_bytes: int | None = None,
    supports_fp8: bool | None = None,
    environ=None,
) -> str:
    """Resolve W4A16 prefill FP8 mode: ``'resident'``, ``'streaming'``, or ``'off'``."""
    fp8_ok = _hw_supports_fp8() if supports_fp8 is None else bool(supports_fp8)
    if isinstance(requested, bool):
        return "resident" if (requested and fp8_ok) else "off"
    raw = config.get_str("W4A16_PREFILL_FP8", environ=environ) if requested is None else str(requested)
    val = ("auto" if raw is None else str(raw)).strip().lower()
    if val in _TRUE_VALUES or val == "resident":
        return "resident" if fp8_ok else "off"
    if val in _FALSE_VALUES:
        return "off"
    if val in ("streaming", "stream"):
        return "streaming" if fp8_ok else "off"
    if val != "auto":
        raise ValueError(f"W4A16_PREFILL_FP8={raw!r}; use auto, 1, 0, or streaming")
    if not fp8_ok:
        return "off"
    if total_vram_bytes is None:
        if not torch.cuda.is_available():
            return "off"
        total_vram_bytes = int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)
    return "resident" if int(total_vram_bytes) >= W4A16_PREFILL_FP8_AUTO_VRAM_BYTES else "streaming"


def resolve_w4a16_prefill_fp8(
    requested: str | bool | None = None,
    *,
    total_vram_bytes: int | None = None,
    supports_fp8: bool | None = None,
    environ=None,
) -> bool:
    """Resolve whether W4A16 caches resident FP8 weights for large-M prefill (``== 'resident'``)."""
    return (
        resolve_w4a16_prefill_fp8_mode(
            requested=requested,
            total_vram_bytes=total_vram_bytes,
            supports_fp8=supports_fp8,
            environ=environ,
        )
        == "resident"
    )


def embed_lookup(input_ids: torch.Tensor, embed_weight: torch.Tensor) -> torch.Tensor:
    """Lookup token embeddings on GPU or pinned CPU RAM (returning tensor on input_ids.device)."""
    if embed_weight.device.type == "cpu" and input_ids.device.type != "cpu":
        out_cpu = F.embedding(input_ids.to("cpu"), embed_weight)
        return out_cpu.to(device=input_ids.device)
    return F.embedding(input_ids, embed_weight)
