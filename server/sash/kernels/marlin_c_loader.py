"""PyTorch-independent ctypes loader for prebuilt Marlin C-ABI shared libraries (.dll / .so)."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import sys

import torch

from sash import config


EXPECTED_API_VERSION = 1
DTYPE_FLAG_FP16 = 0
DTYPE_FLAG_BF16 = 1

_KERNELS_DIR = Path(__file__).resolve().parent
_DLL_DIR_HANDLES: list[object] = []
_REGISTERED_DLL_DIRS: set[str] = set()
_LAST_DLL_ERROR: str | None = None
_SHARED_WORKSPACES: dict[int, torch.Tensor] = {}


def default_library_filename(platform: str | None = None) -> str:
    """Return the expected shared library filename for the host platform."""
    plat = sys.platform if platform is None else platform
    return "lumine2_marlin_win64.dll" if plat == "win32" else "liblumine2_marlin.so"


def candidate_library_paths(
    *,
    env: dict[str, str] | None = None,
    platform: str | None = None,
) -> list[Path]:
    """Return candidate paths searched for the prebuilt Marlin C-ABI shared library."""
    filename = default_library_filename(platform=platform)
    paths: list[Path] = []
    override = (config.get_str("MARLIN_DLL_PATH", environ=env) or "").strip()
    if override:
        paths.append(Path(override))
    paths.append(_KERNELS_DIR / "prebuilt" / filename)
    paths.append(_KERNELS_DIR / "marlin_csrc" / filename)
    paths.append(_KERNELS_DIR / filename)
    return paths


def find_marlin_library(*, env: dict[str, str] | None = None) -> Path | None:
    """Return the first existing prebuilt Marlin shared library path, or None."""
    for cand in candidate_library_paths(env=env):
        if cand.is_file():
            return cand
    return None


def _torch_lib_dir() -> Path | None:
    """Locate PyTorch's bundled shared library directory (``torch/lib``) containing ``cudart64_*.dll``."""
    torch_file = getattr(torch, "__file__", None)
    if not torch_file:
        return None
    lib_dir = Path(torch_file).resolve().parent / "lib"
    return lib_dir if lib_dir.is_dir() else None


def configure_windows_dll_dirs(dll_path: Path | None = None) -> list[str]:
    """Register ``torch/lib`` and ``dll_path.parent`` with ``os.add_dll_directory`` on Windows.

    Calling this before ``ctypes.CDLL`` ensures the Marlin DLL binds to PyTorch's
    bundled ``cudart64_*.dll`` (preventing missing DLL or duplicate CUDA context issues).
    """
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return []
    added: list[str] = []
    dirs: list[Path] = []
    tlib = _torch_lib_dir()
    if tlib is not None:
        dirs.append(tlib)
    if dll_path is not None:
        parent = Path(dll_path).resolve().parent
        if parent.is_dir():
            dirs.append(parent)
    for d in dirs:
        key = str(d).casefold()
        if key in _REGISTERED_DLL_DIRS:
            continue
        handle = os.add_dll_directory(str(d))
        _DLL_DIR_HANDLES.append(handle)
        _REGISTERED_DLL_DIRS.add(key)
        added.append(str(d))
    return added


def _dtype_to_flag(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return DTYPE_FLAG_FP16
    if dtype == torch.bfloat16:
        return DTYPE_FLAG_BF16
    raise ValueError(f"Unsupported Marlin activation/scale dtype {dtype}; expected float16 or bfloat16")


def _bind_c_api(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.marlin_c_api_version.argtypes = []
    lib.marlin_c_api_version.restype = ctypes.c_int

    lib.marlin_last_error_string.argtypes = [ctypes.c_int]
    lib.marlin_last_error_string.restype = ctypes.c_char_p

    lib.marlin_recommended_workspace_bytes.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.marlin_recommended_workspace_bytes.restype = ctypes.c_int

    lib.marlin_repack_gptq_int4.argtypes = [
        ctypes.c_void_p,  # qweight_kn
        ctypes.c_void_p,  # out_marlin
        ctypes.c_int,     # size_k
        ctypes.c_int,     # size_n
        ctypes.c_void_p,  # cuda_stream
    ]
    lib.marlin_repack_gptq_int4.restype = ctypes.c_int

    lib.marlin_w4a16_gemm.argtypes = [
        ctypes.c_void_p,  # A
        ctypes.c_void_p,  # B
        ctypes.c_void_p,  # C
        ctypes.c_void_p,  # scales
        ctypes.c_void_p,  # workspace
        ctypes.c_int,     # M
        ctypes.c_int,     # N
        ctypes.c_int,     # K
        ctypes.c_int,     # group_size
        ctypes.c_int,     # dtype_flag
        ctypes.c_void_p,  # cuda_stream
    ]
    lib.marlin_w4a16_gemm.restype = ctypes.c_int
    return lib


class MarlinCDLL:
    """Thin CUDA-Graph-safe wrapper around ``lumine2_marlin_win64.dll`` / ``liblumine2_marlin.so``."""

    def __init__(self, path: str | Path, lib: ctypes.CDLL | None = None):
        self.path = Path(path)
        if lib is None:
            configure_windows_dll_dirs(self.path)
            raw = ctypes.CDLL(str(self.path))
        else:
            raw = lib
        self.lib = _bind_c_api(raw)
        ver = int(self.lib.marlin_c_api_version())
        if ver != EXPECTED_API_VERSION:
            raise RuntimeError(
                f"Marlin DLL ABI version mismatch at {self.path}: expected {EXPECTED_API_VERSION}, got {ver}"
            )

    def _error_message(self, rc: int) -> str:
        raw = self.lib.marlin_last_error_string(int(rc))
        if isinstance(raw, (bytes, bytearray)):
            return raw.decode("utf-8", errors="replace")
        return str(raw)

    def get_shared_workspace(self, device: torch.device, max_m: int = 32, max_n: int = 16384, max_k: int = 8192) -> torch.Tensor:
        """Return a persistent zero-initialized CUDA scratch tensor safe for CUDA Graph capture."""
        dev = torch.device(device)
        dev_idx = 0 if dev.index is None else int(dev.index)
        ws = _SHARED_WORKSPACES.get(dev_idx)
        needed_bytes = max(4096, int(self.lib.marlin_recommended_workspace_bytes(max_m, max_n, max_k)))
        needed_i32 = (needed_bytes + 3) // 4
        if ws is None or ws.numel() < needed_i32:
            ws = torch.zeros(needed_i32, dtype=torch.int32, device=dev)
            _SHARED_WORKSPACES[dev_idx] = ws
        return ws

    def repack_gptq_int4(
        self,
        qweight_kn: torch.Tensor,
        size_k: int,
        size_n: int,
    ) -> torch.Tensor:
        """Repack GPTQ ``[K//8, N]`` int32 weight into MMA-native Marlin layout."""
        q_contig = qweight_kn.contiguous()
        out = torch.empty((size_k // 16, size_n * 2), dtype=torch.int32, device=q_contig.device)
        stream_ptr = int(torch.cuda.current_stream(q_contig.device).cuda_stream) if q_contig.is_cuda else 0
        rc = int(
            self.lib.marlin_repack_gptq_int4(
                ctypes.c_void_p(q_contig.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                int(size_k),
                int(size_n),
                ctypes.c_void_p(stream_ptr),
            )
        )
        if rc != 0:
            raise RuntimeError(f"marlin_repack_gptq_int4 failed ({rc}): {self._error_message(rc)}")
        return out

    def gemm(
        self,
        a: torch.Tensor,
        b_marlin: torch.Tensor,
        scales_kn: torch.Tensor,
        workspace: torch.Tensor | None,
        size_m: int,
        size_n: int,
        size_k: int,
        group_size: int,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run W4A16 Marlin GEMM on the current CUDA stream (zero host sync, CUDA-Graph safe)."""
        dtype_flag = _dtype_to_flag(a.dtype)
        a_contig = a if a.is_contiguous() else a.contiguous()
        s_contig = scales_kn if scales_kn.is_contiguous() else scales_kn.contiguous()
        if out is None:
            out = torch.empty((size_m, size_n), dtype=a_contig.dtype, device=a_contig.device)
        ws_ptr = 0 if workspace is None else int(workspace.data_ptr())
        stream_ptr = int(torch.cuda.current_stream(a_contig.device).cuda_stream) if a_contig.is_cuda else 0
        rc = int(
            self.lib.marlin_w4a16_gemm(
                ctypes.c_void_p(a_contig.data_ptr()),
                ctypes.c_void_p(b_marlin.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(s_contig.data_ptr()),
                ctypes.c_void_p(ws_ptr),
                int(size_m),
                int(size_n),
                int(size_k),
                int(group_size),
                int(dtype_flag),
                ctypes.c_void_p(stream_ptr),
            )
        )
        if rc != 0:
            raise RuntimeError(f"marlin_w4a16_gemm failed ({rc}): {self._error_message(rc)}")
        return out


@lru_cache(maxsize=1)
def load_marlin_library() -> MarlinCDLL | None:
    """Locate and load the prebuilt Marlin C-ABI shared library if present."""
    global _LAST_DLL_ERROR
    path = find_marlin_library()
    if path is None:
        _LAST_DLL_ERROR = f"prebuilt {default_library_filename()} not found"
        return None
    try:
        dll = MarlinCDLL(path)
        _LAST_DLL_ERROR = None
        return dll
    except Exception as exc:
        _LAST_DLL_ERROR = f"{type(exc).__name__}: {exc}"
        return None


def get_last_dll_error() -> str | None:
    """Return the most recent diagnostic error from :func:`load_marlin_library`."""
    return _LAST_DLL_ERROR
