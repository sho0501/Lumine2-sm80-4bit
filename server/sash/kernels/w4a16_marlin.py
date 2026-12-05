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
    """Return (kind, ops_module) if a native BF16 Marlin CUDA kernel package is installed."""
    global _LAST_MARLIN_PROBE_ERROR
    errors: list[str] = []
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
) -> torch.Tensor:
    """Reference unpack of [N, K//8] int32 + [N, K//gs] scale -> [N, K] bfloat16."""
    n, k_pack = w_packed.shape
    k = k_pack * 8
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=w_packed.device)
    # [N, K//8, 8] -> [N, K]
    nibbles = ((w_packed.unsqueeze(-1) >> shifts) & 0xF).reshape(n, k)
    signed = (nibbles - zero_point).to(torch.bfloat16)
    scales_exp = w_scale.to(torch.bfloat16).repeat_interleave(group_size, dim=1)
    return signed * scales_exp


def unpack_int4_nk_to_bf16_fast(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Fast CUDA Triton unpack (zp=8) -> [N, K] BF16, falling back to reference unpack on CPU."""
    if _HAS_TRITON and w_packed.is_cuda and group_size in (32, 64, 128):
        n, k_pack = w_packed.shape
        k = k_pack * 8
        out = torch.empty((n, k), dtype=torch.bfloat16, device=w_packed.device)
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
    return unpack_int4_nk_to_bf16(w_packed, w_scale, group_size=group_size)


def _dequant_cublas_w4a16(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Unpack INT4->BF16 on the fly and run native cuBLAS BF16 linear (fast for large-M Prefill)."""
    w_bf16 = unpack_int4_nk_to_bf16_fast(w_packed, w_scale, group_size=group_size)
    return F.linear(x, w_bf16)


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
    ):
        if w_packed.dtype != torch.int32 or w_packed.ndim != 2:
            raise ValueError(f"Expected 2D int32 w_packed, got {w_packed.dtype} {tuple(w_packed.shape)}")
        self.out_features = int(w_packed.shape[0])
        self.in_features = int(w_packed.shape[1]) * 8
        self.group_size = int(group_size)
        self.zero_point = int(zero_point)
        self.w_packed = w_packed.contiguous()
        self.w_scale = w_scale.to(torch.bfloat16).contiguous()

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

        if self.backend == "marlin":
            self._init_marlin_state()

    def _init_marlin_state(self) -> None:
        kind, ops = _probe_external_marlin()
        if ops is None:
            raise RuntimeError("Marlin CUDA ops unavailable")
        self._marlin_kind = kind
        dev = self.w_packed.device
        qweight_gptq = _nk_to_gptq_qweight(self.w_packed)
        perm = torch.empty(0, dtype=torch.int32, device=dev)
        self._marlin_w = ops.gptq_marlin_repack(
            qweight_gptq, perm, self.in_features, self.out_features, 4
        )
        scales_kn = self.w_scale.t().contiguous()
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
        # Release raw packed weights after repacking so Marlin does not double VRAM usage.
        self.w_packed = None
        self.w_scale = None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.backend == "marlin":
            orig = x.shape
            x2d = x.reshape(-1, self.in_features).contiguous()
            if self._marlin_kind == "sgl_kernel":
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
        w_bf16 = unpack_int4_nk_to_bf16(
            self.w_packed, self.w_scale, group_size=self.group_size, zero_point=self.zero_point
        )
        return F.linear(x, w_bf16)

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
            return BF16Linear(w.contiguous().to(torch.bfloat16).to(device))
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
        self.backend = "bf16"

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
    """Resolve effective ViT linear weight mode ('fp8', 'bf16', or 'w8a16') for 8-bit ViT checkpoints."""
    req = config.get_str("VIT_WEIGHT_DTYPE", environ=environ) if requested is None else str(requested)
    val = ("auto" if req is None else str(req)).strip().lower()
    if val in ("bf16", "w8a16"):
        return val
    fp8_ok = _hw_supports_fp8() if supports_fp8 is None else bool(supports_fp8)
    if val == "fp8":
        return "fp8" if fp8_ok else "bf16"
    if val != "auto":
        raise ValueError(f"VIT_WEIGHT_DTYPE={req!r}; use one of auto, fp8, bf16, w8a16")
    if fp8_ok:
        return "fp8"
    if total_vram_bytes is None:
        if not torch.cuda.is_available():
            return "w8a16"
        total_vram_bytes = int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)
    return "bf16" if int(total_vram_bytes) >= VIT_BF16_AUTO_VRAM_BYTES else "w8a16"


def embed_lookup(input_ids: torch.Tensor, embed_weight: torch.Tensor) -> torch.Tensor:
    """Lookup token embeddings on GPU or pinned CPU RAM (returning tensor on input_ids.device)."""
    if embed_weight.device.type == "cpu" and input_ids.device.type != "cpu":
        out_cpu = F.embedding(input_ids.to("cpu"), embed_weight)
        return out_cpu.to(device=input_ids.device)
    return F.embedding(input_ids, embed_weight)
