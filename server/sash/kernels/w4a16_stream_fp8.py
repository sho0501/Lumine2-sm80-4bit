"""Streaming 1-layer FP8 weight materialization from Marlin INT4 weights for <20GB SM89+ GPUs."""
from __future__ import annotations

import sys
from typing import Callable

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU environments without triton
    triton = None
    tl = None
    _HAS_TRITON = False

PROBE_K = 128
PROBE_N = 64
_FP8MAX = 448.0

_INVERSE_MAP_CACHE: dict[tuple[str, str], torch.Tensor | None] = {}
_MAP_INVALID: set[str] = set()
_CHECKED: set[tuple[str, int, int]] = set()
_SCRATCH: dict[str, torch.Tensor] = {}


def _device_key(device: torch.device | str) -> str:
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        d = torch.device("cuda", idx)
    return str(d)


def pack_nk_int4(values_nk_uint4: torch.Tensor) -> torch.Tensor:
    """Pack ``[N, K]`` unsigned 4-bit integers (0..15) into ``[N, K//8]`` int32."""
    n, k = values_nk_uint4.shape
    u = values_nk_uint4.to(torch.int32).reshape(n, k // 8, 8)
    packed = torch.zeros((n, k // 8), dtype=torch.int32, device=values_nk_uint4.device)
    for i in range(8):
        packed |= (u[:, :, i] & 0xF) << (4 * i)
    return packed.contiguous()


def build_marlin_inverse_map(
    repack_fn: Callable[[torch.Tensor, int, int], torch.Tensor],
    device: torch.device | str,
) -> torch.Tensor | None:
    """Probe ``repack_fn`` on a 128x64 tile to recover the ``[64, 128]`` inverse nibble map."""
    from sash.kernels.w4a16_marlin import _nk_to_gptq_qweight

    dev = torch.device(device)
    idx_kn = torch.arange(PROBE_K * PROBE_N, dtype=torch.int32, device=dev).reshape(PROBE_K, PROBE_N)
    shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=dev)

    src = torch.zeros((PROBE_K // 16, 2 * PROBE_N, 8), dtype=torch.int64, device=dev)
    for p in range(4):
        vals_kn = (idx_kn >> (4 * p)) & 0xF
        w_nk = pack_nk_int4(vals_kn.t())
        q = _nk_to_gptq_qweight(w_nk)
        out_p = repack_fn(q, PROBE_K, PROBE_N)
        if tuple(out_p.shape) != (PROBE_K // 16, 2 * PROBE_N):
            return None
        nibs = (out_p.to(torch.int64).unsqueeze(-1) >> shifts) & 0xF
        src |= nibs << (4 * p)

    src_flat = src.reshape(-1)
    total = PROBE_K * PROBE_N
    if src_flat.numel() != total:
        return None
    if bool((src_flat < 0).any()) or bool((src_flat >= total).any()):
        return None
    if not bool((torch.bincount(src_flat, minlength=total) == 1).all()):
        return None

    r_idx = torch.arange(PROBE_K // 16, dtype=torch.int32, device=dev)[:, None, None]
    c_idx = torch.arange(2 * PROBE_N, dtype=torch.int32, device=dev)[None, :, None]
    j_idx = torch.arange(8, dtype=torch.int32, device=dev)[None, None, :]
    rcj = ((r_idx << 10) | (c_idx << 3) | j_idx).reshape(-1)

    code_flat = torch.empty(total, dtype=torch.int32, device=dev)
    code_flat[src_flat] = rcj
    code_kn = code_flat.reshape(PROBE_K, PROBE_N)
    return code_kn.t().contiguous()


def get_marlin_inverse_map(
    kind_key: str,
    repack_fn: Callable[[torch.Tensor, int, int], torch.Tensor],
    device: torch.device | str,
) -> torch.Tensor | None:
    """Return cached ``[64, 128]`` inverse nibble map for ``kind_key``, or ``None``."""
    if kind_key in _MAP_INVALID:
        return None
    key = (str(kind_key), _device_key(device))
    if key not in _INVERSE_MAP_CACHE:
        _INVERSE_MAP_CACHE[key] = build_marlin_inverse_map(repack_fn, device)
    return _INVERSE_MAP_CACHE[key]


def marlin_int4_to_fp8_reference(
    marlin_w: torch.Tensor,
    map_nk: torch.Tensor,
    scales_kn: torch.Tensor,
    inv_scale: torch.Tensor,
    N: int,
    K: int,
    group_size: int,
) -> torch.Tensor:
    """Pure PyTorch reference: unpack Marlin INT4 + BF16 scales -> ``[N, K]`` FP8."""
    dev = marlin_w.device
    n_idx = torch.arange(N, dtype=torch.long, device=dev)
    k_idx = torch.arange(K, dtype=torch.long, device=dev)
    code = map_nk[(n_idx % PROBE_N)[:, None], (k_idx % PROBE_K)[None, :]].to(torch.long)
    row = (k_idx[None, :] // PROBE_K) * 8 + (code >> 10)
    col = (n_idx[:, None] // PROBE_N) * 128 + ((code >> 3) & 127)
    j = code & 7
    word = marlin_w[row, col].to(torch.int64)
    q = ((word >> (4 * j)) & 0xF) - 8
    s = scales_kn[(k_idx // group_size)[None, :], n_idx[:, None]].float()
    w = (q.float() * s).to(torch.bfloat16).float()
    inv = inv_scale.float().reshape(())
    return (w * inv).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)


if _HAS_TRITON:

    @triton.jit
    def _marlin_int4_to_fp8_kernel(
        MW,
        MAP,
        SC,
        INV,
        OUT,
        K,
        MW_COLS,
        SC_STRIDE,
        GROUP: tl.constexpr,
        BN: tl.constexpr = 64,
        BK: tl.constexpr = 128,
    ):
        nb = tl.program_id(0)
        kb = tl.program_id(1)
        nl = tl.arange(0, BN)
        kl = tl.arange(0, BK)

        code = tl.load(MAP + nl[:, None] * BK + kl[None, :]).to(tl.int32)
        r = code >> 10
        c = (code >> 3) & 127
        j = code & 7

        word = tl.load(MW + (kb * 8 + r).to(tl.int64) * MW_COLS + (nb * 128 + c).to(tl.int64))
        q = ((word >> (j * 4)) & 15).to(tl.int32) - 8

        kg = kb * BK + kl
        ng = nb * BN + nl
        s = tl.load(SC + (kg // GROUP)[None, :].to(tl.int64) * SC_STRIDE + ng[:, None].to(tl.int64)).to(tl.float32)
        w = (q.to(tl.float32) * s).to(tl.bfloat16).to(tl.float32)
        inv = tl.load(INV).to(tl.float32)
        v = tl.clamp(w * inv, -448.0, 448.0)
        tl.store(OUT + ng[:, None].to(tl.int64) * K + kg[None, :], v.to(tl.float8e4nv))


def marlin_int4_to_fp8(
    marlin_w: torch.Tensor,
    map_nk: torch.Tensor,
    scales_kn: torch.Tensor,
    inv_scale: torch.Tensor,
    N: int,
    K: int,
    group_size: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Materialize ``[N, K]`` FP8 E4M3 weights into ``out`` from Marlin INT4 weights."""
    if _HAS_TRITON and marlin_w.is_cuda:
        grid = (N // PROBE_N, K // PROBE_K)
        _marlin_int4_to_fp8_kernel[grid](
            marlin_w,
            map_nk,
            scales_kn,
            inv_scale,
            out,
            K,
            marlin_w.shape[1],
            scales_kn.stride(0),
            GROUP=group_size,
            BN=PROBE_N,
            BK=PROBE_K,
            num_warps=4,
        )
        return out
    out.copy_(
        marlin_int4_to_fp8_reference(marlin_w, map_nk, scales_kn, inv_scale, N, K, group_size)
    )
    return out


def reserve_stream_scratch(device: torch.device | str, numel: int) -> torch.Tensor:
    """Ensure the shared 1-layer FP8 scratch buffer holds at least ``numel`` elements."""
    key = _device_key(device)
    buf = _SCRATCH.get(key)
    if buf is None or buf.numel() < numel:
        _SCRATCH.pop(key, None)
        buf = torch.empty(numel, dtype=torch.float8_e4m3fn, device=device)
        _SCRATCH[key] = buf
    return buf


def get_stream_scratch(device: torch.device | str, N: int, K: int) -> torch.Tensor:
    """Return an ``[N, K]`` FP8 view into the shared 1-layer scratch buffer."""
    numel = N * K
    key = _device_key(device)
    buf = _SCRATCH.get(key)
    if buf is None or buf.numel() < numel:
        buf = reserve_stream_scratch(device, numel)
    return buf[:numel].view(N, K)


def stream_scratch_bytes(device: torch.device | str) -> int:
    """Return size in bytes of the shared streaming FP8 scratch buffer on ``device``."""
    buf = _SCRATCH.get(_device_key(device))
    return int(buf.numel() * buf.element_size()) if buf is not None else 0


class StreamFP8Weight:
    """Descriptor holding scalar scale and layout metadata to stream FP8 weights on the fly."""

    def __init__(
        self,
        *,
        marlin_w: torch.Tensor,
        map_nk: torch.Tensor,
        scales_kn: torch.Tensor,
        w_scale: torch.Tensor,
        inv_scale: torch.Tensor,
        N: int,
        K: int,
        group_size: int,
        device: torch.device,
    ):
        self.marlin_w = marlin_w
        self.map_nk = map_nk
        self.scales_kn = scales_kn
        self.w_scale = w_scale
        self.inv_scale = inv_scale
        self.N = int(N)
        self.K = int(K)
        self.group_size = int(group_size)
        self.device = device

    def materialize(self) -> torch.Tensor:
        """Unpack Marlin INT4 weights into the shared 1-layer FP8 scratch buffer."""
        out = get_stream_scratch(self.device, self.N, self.K)
        return marlin_int4_to_fp8(
            self.marlin_w,
            self.map_nk,
            self.scales_kn,
            self.inv_scale,
            self.N,
            self.K,
            self.group_size,
            out,
        )

    @classmethod
    def build(
        cls,
        *,
        kind_key: str,
        repack_fn: Callable[[torch.Tensor, int, int], torch.Tensor],
        marlin_w: torch.Tensor,
        scales_kn: torch.Tensor,
        w_packed: torch.Tensor,
        w_scale: torch.Tensor,
        group_size: int,
    ) -> "StreamFP8Weight | None":
        """Build and self-check a ``StreamFP8Weight`` descriptor, returning ``None`` on mismatch."""
        from sash.kernels.w4a16_marlin import fp8_quant_w_tensor_1d, unpack_int4_nk_to_bf16_fast

        dev = marlin_w.device
        map_nk = get_marlin_inverse_map(kind_key, repack_fn, dev)
        if map_nk is None or kind_key in _MAP_INVALID:
            return None

        N = int(w_packed.shape[0])
        K = int(w_packed.shape[1]) * 8
        w_bf16 = unpack_int4_nk_to_bf16_fast(w_packed, w_scale, group_size)
        amax = w_bf16.detach().float().abs().max().clamp(min=1e-12)
        inv = (_FP8MAX / amax).to(torch.float32).reshape(1).contiguous()
        ws = (amax / _FP8MAX).to(torch.float32).reshape(1).contiguous()

        reserve_stream_scratch(dev, N * K)
        inst = cls(
            marlin_w=marlin_w,
            map_nk=map_nk,
            scales_kn=scales_kn.contiguous(),
            w_scale=ws,
            inv_scale=inv,
            N=N,
            K=K,
            group_size=group_size,
            device=dev,
        )

        check_key = (str(kind_key), N, K)
        if check_key not in _CHECKED:
            _CHECKED.add(check_key)
            ref, _ = fp8_quant_w_tensor_1d(w_bf16)
            got = inst.materialize()
            mismatch = (got.view(torch.uint8) != ref.view(torch.uint8)).float().mean().item()
            if mismatch > 1e-3:
                _MAP_INVALID.add(kind_key)
                print(
                    f"[w4a16] streaming FP8 self-check failed (mismatch={mismatch:.4f}); falling back to Marlin BF16 prefill",
                    file=sys.stderr,
                )
                del w_bf16
                return None

        del w_bf16
        return inst
