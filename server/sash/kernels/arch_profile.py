"""Centralized GPU architecture profile and hardware-trait resolution.

Single source of truth for SM90 (Hopper / H100 NVL) vs SM120 (Blackwell / RTX 5090)
capability checks, kernel dispatch gates, and per-architecture tuning constants.
Replaces scattered `_is_sm90_device`, `_IS_SM90`, and ad-hoc capability caches.
"""
from __future__ import annotations

from dataclasses import dataclass
from sash import config
import torch


_CAP_CACHE: dict[int, tuple[int, int]] = {}
_SM_COUNT_CACHE: dict[int, int] = {}


def _resolve_device_index(device=None) -> int | None:
    if not torch.cuda.is_available():
        return None
    if device is None:
        return torch.cuda.current_device()
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    return dev.index if dev.index is not None else torch.cuda.current_device()


def get_device_capability_cached(device=None) -> tuple[int, int] | None:
    idx = _resolve_device_index(device)
    if idx is None:
        return None
    cap = _CAP_CACHE.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(idx)
        _CAP_CACHE[idx] = cap
    return cap


def get_sm_count_cached(device=None) -> int:
    idx = _resolve_device_index(device)
    if idx is None:
        return 0
    cnt = _SM_COUNT_CACHE.get(idx)
    if cnt is None:
        cnt = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = cnt
    return cnt


def is_sm90_gpu(device=None) -> bool:
    """Return True iff the active CUDA device is Hopper SM90 (9.0)."""
    return get_device_capability_cached(device) == (9, 0)


@dataclass(frozen=True)
class ArchProfile:
    """Immutable per-device hardware & tuning profile."""

    arch_name: str               # "sm80" | "sm86" | "sm89" | "sm90" | "sm120" | "generic"
    capability: tuple[int, int]  # e.g. (8, 9), (9, 0), or (12, 0)
    sm_count: int
    use_fast_accum: bool         # True on SM90 (Hopper FP8 WGMMA), False elsewhere
    kv_backend_kind: str         # "sm90_contig_fp8_vt" | "paged_fp8" | "contig_bf16"
    decode_nsplit: int           # 33 on 132-SM H100 NVL, 32 on SM120/SM80+/generic
    gdn_bv: int                  # 8 on SM90, 16 on SM120/SM80+/generic
    draft_block_h: int           # 256 on SM90, 128 on SM120/SM80+/generic
    draft_use_fp16: bool         # True on SM90 (cvt.rn.f16x2.e4m3x2), False elsewhere
    vit_attn_mode: str           # "sm90_split96_wgmma" on SM90 | "fa_varlen" elsewhere
    unified_decode_graph: bool   # Default True on SM90; env-overridable via UNIFIED_DECODE_GRAPH
    fused_fp8_decode: bool       # Default True on SM90; disabled when not supports_fp8
    vit_fp8_opt: bool            # Default True on SM90; disabled when not supports_fp8
    tp_size: int = 1             # 1 (single GPU) or 2 (SM90 NV12 Fused P2P TP2)
    supports_fp8: bool = True    # False on SM80/SM86 (no hardware FP8 Tensor Cores)
    default_kv_cache_dtype: str = "fp8"  # "bf16" on SM80/SM86/SM89, "fp8" on SM90/SM120

    @property
    def is_sm75(self) -> bool:
        return self.capability == (7, 5)

    @property
    def is_pre_ampere(self) -> bool:
        return is_pre_ampere(self.capability)

    @property
    def is_sm80(self) -> bool:
        return self.capability == (8, 0)

    @property
    def is_sm86(self) -> bool:
        return self.capability == (8, 6)

    @property
    def is_sm89(self) -> bool:
        return self.capability == (8, 9)

    @property
    def is_sm80_family(self) -> bool:
        return self.capability in ((8, 0), (8, 6), (8, 9))

    @property
    def is_sm90(self) -> bool:
        return self.capability == (9, 0)

    @property
    def is_sm120(self) -> bool:
        return self.capability == (12, 0)


_SM_ARCH_NAMES = {
    (7, 5): "sm75",
    (8, 0): "sm80",
    (8, 6): "sm86",
    (8, 9): "sm89",
    (9, 0): "sm90",
    (12, 0): "sm120",
}


def is_pre_ampere(capability: tuple[int, int] | None) -> bool:
    """True for Turing-class GPUs (SM < 8.0, e.g. T4 / RTX 20 series).

    Pre-Ampere hardware has no BF16 or FP8 tensor cores, no cp.async and
    no FlashAttention build, so it needs the FP16 fallback paths.  The
    (0, 0) "no CUDA device" sentinel is not pre-Ampere.
    """
    return capability is not None and capability != (0, 0) and capability < (8, 0)


def resolve_arch_profile(
    capability: tuple[int, int] | None,
    sm_count: int = 0,
    kv_heads: int = 4,
    env: dict[str, str] | None = None,
) -> ArchProfile:
    """Pure resolver for an explicit (capability, sm_count, env) tuple (unit-testable on CPU)."""
    cap = capability if capability is not None else (0, 0)
    is_90 = cap == (9, 0)
    is_80_family = cap in ((8, 0), (8, 6), (8, 9))
    pre_ampere = is_pre_ampere(cap)
    supports_fp8 = cap not in ((8, 0), (8, 6)) and not pre_ampere

    arch_name = _SM_ARCH_NAMES.get(cap, "generic")
    tp_size = config.get_int("TP_SIZE", environ=env)
    if tp_size not in (1, 2):
        raise ValueError(f"TP_SIZE must be 1 or 2, got {tp_size}")
    use_sm90_kv = is_90 and config.get_bool("SM90_FA3_KV", environ=env)
    if pre_ampere:
        default_kv_dtype = "fp16"
    else:
        default_kv_dtype = "bf16" if is_80_family else "fp8"
    if use_sm90_kv:
        kv_backend_kind = "sm90_contig_fp8_vt"
    elif default_kv_dtype in ("bf16", "fp16"):
        kv_backend_kind = "contig_bf16"
    else:
        kv_backend_kind = "paged_fp8"

    if use_sm90_kv:
        default_nsplit = max(32, sm_count // max(kv_heads, 1)) if sm_count else (66 if tp_size == 2 else 33)
        decode_nsplit = config.get_int("SM90_FP8_NSPLIT", default_nsplit, environ=env)
    else:
        decode_nsplit = config.get_int("FUSED_DECODE_NSPLIT", environ=env)

    return ArchProfile(
        arch_name=arch_name,
        capability=cap,
        sm_count=sm_count,
        use_fast_accum=is_90,
        kv_backend_kind=kv_backend_kind,
        decode_nsplit=decode_nsplit,
        gdn_bv=8 if is_90 else 16,
        draft_block_h=256 if is_90 else 128,
        draft_use_fp16=is_90,
        vit_attn_mode="sm90_split96_wgmma" if is_90 else "fa_varlen",
        unified_decode_graph=config.get_bool("UNIFIED_DECODE_GRAPH", is_90, environ=env),
        fused_fp8_decode=supports_fp8 and config.get_bool("FUSED_FP8_DECODE", is_90, environ=env),
        vit_fp8_opt=supports_fp8 and config.get_bool("VIT_FP8_OPT", is_90, environ=env),
        tp_size=tp_size,
        supports_fp8=supports_fp8,
        default_kv_cache_dtype=default_kv_dtype,
    )


def get_arch_profile(device=None, kv_heads: int = 4) -> ArchProfile:
    """Resolve the active ArchProfile for `device` honoring live environment overrides."""
    cap = get_device_capability_cached(device)
    sm_count = get_sm_count_cached(device)
    return resolve_arch_profile(cap, sm_count=sm_count, kv_heads=kv_heads)
