"""Build the PyTorch-independent C-ABI Marlin shared library (.dll on Windows, .so on Linux)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


SRC_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = SRC_DIR / ("lumine2_marlin_win64.dll" if sys.platform == "win32" else "liblumine2_marlin.so")


def detect_nvcc_version(nvcc: str) -> tuple[int, int]:
    """Return (major, minor) CUDA compiler version reported by `nvcc --version`."""
    try:
        out = subprocess.check_output([nvcc, "--version"], text=True, stderr=subprocess.STDOUT)
        m = re.search(r"release\s+(\d+)\.(\d+)", out)
        if m:
            return (int(m.group(1)), int(m.group(2)))
    except Exception:
        pass
    return (12, 0)


def build_gencode_flags(arches: list[str], nvcc_ver: tuple[int, int]) -> list[str]:
    """Build multi-architecture fatbin `-gencode` flags plus forward-compatible PTX."""
    flags: list[str] = []
    highest = 89
    for raw in arches:
        arch = raw.strip().lstrip("sm_").lstrip("SM_")
        if not arch.isdigit():
            raise ValueError(f"Invalid CUDA arch {raw!r}; expected numeric SM such as 80, 86, 89, 120")
        num = int(arch)
        if num >= 100 and nvcc_ver < (12, 8):
            print(f"[build_marlin] Skipping sm_{num} (requires nvcc >= 12.8; found {nvcc_ver[0]}.{nvcc_ver[1]})",
                  flush=True)
            continue
        flags.extend(["-gencode", f"arch=compute_{num},code=sm_{num}"])
        highest = max(highest, num)
    ptx_arch = min(highest, 89) if nvcc_ver < (12, 8) else highest
    flags.extend(["-gencode", f"arch=compute_{ptx_arch},code=compute_{ptx_arch}"])
    return flags


def build_library(output: Path, arches: list[str], nvcc: str | None = None) -> Path:
    nvcc_bin = nvcc or shutil.which("nvcc")
    if not nvcc_bin:
        cuda_home = os.getenv("CUDA_PATH") or os.getenv("CUDA_HOME")
        if cuda_home:
            cand = Path(cuda_home) / "bin" / ("nvcc.exe" if sys.platform == "win32" else "nvcc")
            if cand.is_file():
                nvcc_bin = str(cand)
    if not nvcc_bin:
        raise FileNotFoundError("nvcc not found in PATH or CUDA_PATH/CUDA_HOME")

    nvcc_ver = detect_nvcc_version(nvcc_bin)
    gencodes = build_gencode_flags(arches, nvcc_ver)
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        nvcc_bin,
        str(SRC_DIR / "marlin_c_api.cu"),
        "-I", str(SRC_DIR),
        "-std=c++17",
        "-O3",
        "--use_fast_math",
        "-cudart", "shared",
        "--shared",
        *gencodes,
        "-o", str(output),
    ]
    if sys.platform == "win32":
        cmd.extend(["-allow-unsupported-compiler", "-Xcompiler", "/O2,/MD"])
    else:
        cmd.extend(["-Xcompiler", "-fPIC,-O3"])

    print(f"[build_marlin] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    if not output.is_file():
        raise RuntimeError(f"nvcc exited cleanly but output was missing: {output}")
    print(f"[build_marlin] Built {output} ({output.stat().st_size:,} bytes)", flush=True)
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compile standalone Marlin C-ABI CUDA shared library.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Output .dll / .so path")
    parser.add_argument("--arches", default="80,86,89,120", help="Comma-separated SM targets (e.g. 80,86,89,120)")
    parser.add_argument("--nvcc", default=None, help="Optional path to nvcc executable")
    args = parser.parse_args(argv)
    build_library(args.output, args.arches.split(","), nvcc=args.nvcc)


if __name__ == "__main__":
    main()
