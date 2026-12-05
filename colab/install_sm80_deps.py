#!/usr/bin/env python3
"""Fast SM80+ dependency installer for Google Colab (L4 / A100) and Linux.

Features:
1. Creates or reuses an isolated Python 3.12 ``uv venv`` (avoiding Python 3.13
   ABI misses where prebuilt wheels are unavailable).
2. Pins a PyTorch + CUDA combination (default ``torch==2.8.0``, ``cu128``) that
   has verified official prebuilt ``cp312`` wheels on GitHub Releases for both
   ``Dao-AILab/causal-conv1d`` and ``Dao-AILab/flash-attention``, and locks
   ``torch`` / ``torchvision`` with a ``uv pip install -c constraints.txt`` file
   so subsequent dependency resolution never upgrades or overwrites PyTorch.
3. Caches downloaded or source-built ``.whl`` files under Google Drive
   (default ``/content/drive/MyDrive/lumine2/wheels``) for near-instant reuse.
4. On source-build fallback, restricts compilation to the active GPU arch only
   (``TORCH_CUDA_ARCH_LIST``, ``FLASH_ATTN_CUDA_ARCHS``), picks a safe
   ``MAX_JOBS``, uses ``ninja``, and streams build output live.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

try:
    from packaging.version import InvalidVersion, Version
except ImportError:  # pragma: no cover - fallback before packaging is installed
    InvalidVersion = ValueError  # type: ignore[misc, assignment]
    Version = None  # type: ignore[misc, assignment]


CAUSAL_CONV1D_REPO = "Dao-AILab/causal-conv1d"
FLASH_ATTN_REPO = "Dao-AILab/flash-attention"
SGL_KERNEL_TORCH28_CU128_WHL_URL = (
    "https://github.com/sgl-project/whl/releases/download/v0.3.14.post1/"
    "sgl_kernel-0.3.14.post1+cu128-cp310-abi3-manylinux2014_x86_64.whl"
)
DEFAULT_WHEEL_CACHE = "/content/drive/MyDrive/lumine2/wheels"

# Verified cp312 official release binaries that avoid GitHub API rate-limits
# and skip source builds completely.
PINNED_PREBUILT_WHEELS: dict[tuple[str, str, str, str, str], dict[str, str]] = {
    ("causal_conv1d", "cp312", "cu12", "2.8", "TRUE"): {
        "name": "causal_conv1d-1.7.0+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
        "browser_download_url": (
            "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/"
            "causal_conv1d-1.7.0+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
        ),
    },
    ("flash_attn", "cp312", "cu12", "2.8", "TRUE"): {
        "name": "flash_attn-2.8.3.post2+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
        "browser_download_url": (
            "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/"
            "flash_attn-2.8.3.post2+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
        ),
    },
}

_LOCAL_TAG_RE = re.compile(
    r"^(cu\d+)torch(\d+\.\d+)(?:cxx11abi(TRUE|FALSE))?$",
    re.IGNORECASE,
)


def _log(msg: str) -> None:
    print(msg, flush=True)


def _parse_version(ver_str: str):
    if Version is not None:
        return Version(ver_str)
    parts = [int(x) for x in re.findall(r"\d+", ver_str)]
    return tuple(parts)


def _normalize_cu_major(cu_tag: str | None) -> str | None:
    if not cu_tag:
        return None
    m = re.match(r"^cu(\d+)$", cu_tag.lower())
    if not m:
        return None
    digits = m.group(1)
    if len(digits) <= 2:
        return f"cu{digits}"
    return f"cu{digits[:2]}"


def parse_wheel_tags(filename: str, dist_prefix: str) -> dict | None:
    """Parse PEP 427 wheel filename and Dao-AILab CUDA/PyTorch/ABI local tags."""
    name = os.path.basename(filename)
    if not name.endswith(".whl"):
        return None
    stem = name[:-4]
    parts = stem.split("-")
    if len(parts) == 5:
        dist, full_ver, py_tag, abi_tag, plat_tag = parts
    elif len(parts) == 6:
        dist, full_ver, _build, py_tag, abi_tag, plat_tag = parts
    else:
        return None

    expected_dist = dist_prefix.lower().replace("-", "_")
    if dist.lower().replace("-", "_") != expected_dist:
        return None

    if "+" in full_ver:
        base_ver, local_tag = full_ver.split("+", 1)
    else:
        base_ver, local_tag = full_ver, ""

    cu_tag = None
    cu_major = None
    torch_mm = None
    cxx11abi = None
    if local_tag:
        m = _LOCAL_TAG_RE.match(local_tag)
        if m:
            cu_tag = m.group(1).lower()
            cu_major = _normalize_cu_major(cu_tag)
            torch_mm = m.group(2)
            cxx11abi = m.group(3).upper() if m.group(3) else None

    return {
        "filename": name,
        "dist": dist.lower(),
        "base_ver": base_ver,
        "cu_tag": cu_tag,
        "cu_major": cu_major,
        "torch_mm": torch_mm,
        "cxx11abi": cxx11abi,
        "py_tag": py_tag,
        "abi_tag": abi_tag,
        "plat_tag": plat_tag,
    }


def get_pinned_prebuilt_wheel(
    dist_prefix: str,
    py_tag: str,
    cu_major: str | None,
    torch_mm: str | None,
    cxx11abi: str | None,
    plat_tag: str = "linux_x86_64",
) -> dict[str, str] | None:
    """Return a verified pinned GitHub release wheel if exact tags match."""
    if plat_tag != "linux_x86_64" or not cu_major or not torch_mm or not cxx11abi:
        return None
    key = (
        dist_prefix.lower().replace("-", "_"),
        py_tag,
        _normalize_cu_major(cu_major) or cu_major,
        torch_mm,
        cxx11abi.upper(),
    )
    entry = PINNED_PREBUILT_WHEELS.get(key)
    return dict(entry) if entry is not None else None


def _py_compatible(tags: dict, py_tag: str) -> bool:
    return tags["py_tag"] == py_tag or tags["abi_tag"] == "abi3"


def select_best_wheel(
    assets: list[dict],
    dist_prefix: str,
    py_tag: str,
    torch_mm: str,
    cu_major: str,
    cu_mm: str | None = None,
    cxx11abi: str = "TRUE",
    plat_tag: str = "linux_x86_64",
) -> dict | None:
    """Select the newest compatible prebuilt release asset for this environment."""
    target_cu_major = _normalize_cu_major(cu_major)
    target_abi = cxx11abi.upper()
    candidates: list[tuple[tuple, dict]] = []

    for asset in assets:
        name = asset.get("name") or ""
        tags = parse_wheel_tags(name, dist_prefix)
        if tags is None:
            continue
        if tags["plat_tag"] != plat_tag:
            continue
        if not _py_compatible(tags, py_tag):
            continue
        if tags["torch_mm"] != torch_mm:
            continue
        if tags["cu_major"] != target_cu_major:
            continue
        if tags["cxx11abi"] != target_abi:
            continue

        try:
            parsed_ver = _parse_version(tags["base_ver"])
        except InvalidVersion:
            continue

        is_stable = 0 if getattr(parsed_ver, "is_prerelease", False) else 1
        exact_cu_mm = 1 if (cu_mm and tags["cu_tag"] == cu_mm.lower()) else 0
        exact_py = 1 if tags["py_tag"] == py_tag else 0
        score = (is_stable, parsed_ver, exact_cu_mm, exact_py)
        candidates.append((score, asset))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def find_best_common_torch_version(
    cc_assets: list[dict],
    fa_assets: list[dict],
    py_tag: str,
    cu_major: str,
    plat_tag: str = "linux_x86_64",
) -> str | None:
    """Return the highest ``torch_mm`` (e.g. '2.8') with wheels in both repos."""
    target_cu_major = _normalize_cu_major(cu_major)

    def _supported_torch_set(assets: list[dict], dist_prefix: str) -> set[str]:
        found: set[str] = set()
        for asset in assets:
            tags = parse_wheel_tags(asset.get("name") or "", dist_prefix)
            if tags is None:
                continue
            if tags["plat_tag"] != plat_tag or not _py_compatible(tags, py_tag):
                continue
            if tags["cu_major"] != target_cu_major or not tags["torch_mm"]:
                continue
            found.add(tags["torch_mm"])
        return found

    common = _supported_torch_set(cc_assets, "causal_conv1d") & _supported_torch_set(
        fa_assets, "flash_attn"
    )
    if not common:
        return None
    return max(common, key=_parse_version)


def arch_env_for_capability(cap: tuple[int, int]) -> dict[str, str]:
    """Return single-architecture CUDA compile flags for nvcc / flash-attn."""
    major, minor = int(cap[0]), int(cap[1])
    return {
        "TORCH_CUDA_ARCH_LIST": f"{major}.{minor}",
        "FLASH_ATTN_CUDA_ARCHS": f"{major}{minor}",
    }


def validate_gpu_capability(cap: tuple[int, int] | None, gpu_name: str | None = None) -> None:
    """Fail fast with an actionable message on pre-Ampere GPUs such as Colab T4 (SM75)."""
    if cap is None:
        return
    major, minor = int(cap[0]), int(cap[1])
    if (major, minor) < (8, 0):
        raise RuntimeError(
            f"Unsupported GPU {gpu_name or 'unknown'} (SM{major}{minor}). "
            "Lumine 2 SM80+ requires NVIDIA Ampere/Ada or newer (SM80+, e.g. L4 or A100). "
            "On Google Colab, please switch Runtime -> Change runtime type to L4 or A100."
        )


def probe_host_gpu_nvidia_smi() -> tuple[tuple[int, int] | None, str | None]:
    """Read (compute_cap, gpu_name) from nvidia-smi before installing Python packages."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None, None
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return None, None
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.rsplit(",", 1)]
        if len(parts) != 2 or "." not in parts[1]:
            return None, parts[0] if parts else None
        gpu_name = parts[0]
        maj_s, min_s = parts[1].split(".", 1)
        return (int(maj_s), int(min_s)), gpu_name
    except Exception:
        return None, None


def compute_safe_max_jobs(
    cpu_count: int,
    total_ram_gb: float | None,
    env_override: str | None = None,
) -> int:
    """Choose a safe parallel compile count based on CPUs and host RAM (~3 GB/job)."""
    if env_override is not None and str(env_override).strip():
        try:
            return max(1, int(str(env_override).strip()))
        except ValueError:
            pass
    cpus = max(1, int(cpu_count))
    cpu_jobs = max(1, cpus - 1) if cpus > 2 else cpus
    if total_ram_gb is not None and total_ram_gb > 0:
        ram_jobs = max(1, int(total_ram_gb // 3.0))
        return max(1, min(cpu_jobs, ram_jobs, 8))
    return max(1, min(cpu_jobs, 4))


def _total_ram_gb() -> float | None:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) / (1024.0 * 1024.0)
    return None


def _uv_executable() -> list[str]:
    uv_bin = shutil.which("uv")
    if uv_bin:
        return [uv_bin]
    return [sys.executable, "-m", "uv"]


def _in_virtualenv() -> bool:
    return (
        sys.prefix != getattr(sys, "base_prefix", sys.prefix)
        or bool(os.environ.get("VIRTUAL_ENV"))
        or bool(os.environ.get("CONDA_PREFIX"))
    )


def _run_stream(cmd: list[str], env: dict[str, str] | None = None, cwd: str | None = None) -> None:
    _log(f"+ {' '.join(cmd)}")
    subprocess.run(cmd, check=True, env=env, cwd=cwd)


def ensure_uv() -> None:
    if shutil.which("uv"):
        return
    try:
        subprocess.run(
            [sys.executable, "-m", "uv", "--version"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    except Exception:
        pass
    _log("[setup] Installing uv via pip ...")
    _run_stream([sys.executable, "-m", "pip", "install", "uv"])


def venv_python_path(venv_dir: Path) -> Path:
    posix_py = venv_dir / "bin" / "python"
    win_py = venv_dir / "Scripts" / "python.exe"
    if win_py.is_file():
        return win_py
    if os.name == "nt" and not posix_py.is_file():
        return win_py
    return posix_py


def ensure_venv(venv_dir: Path, python_version: str) -> Path:
    """Create (or reuse) a uv virtualenv pinned to ``python_version`` (e.g. 3.12)."""
    py_bin = venv_python_path(venv_dir)
    if py_bin.is_file():
        try:
            ver = subprocess.check_output(
                [str(py_bin), "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
                text=True,
            ).strip()
            if ver == python_version:
                _log(f"[venv] Reusing existing Python {ver} virtualenv at {venv_dir}")
                return py_bin
            _log(f"[venv] Recreating virtualenv at {venv_dir} (found Python {ver}, want {python_version})")
        except Exception:
            pass
    else:
        _log(f"[venv] Creating Python {python_version} virtualenv at {venv_dir} ...")

    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    _run_stream([*_uv_executable(), "venv", "--clear", "--seed", "--python", python_version, str(venv_dir)])
    py_bin = venv_python_path(venv_dir)
    if not py_bin.is_file():
        raise RuntimeError(f"Expected python binary missing after uv venv creation: {py_bin}")
    return py_bin


def uv_pip_install(
    args: list[str],
    python_bin: Path | None = None,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
) -> None:
    cmd = [*_uv_executable(), "pip", "install"]
    if python_bin is not None:
        cmd.extend(["--python", str(python_bin)])
    elif _in_virtualenv():
        cmd.extend(["--python", sys.executable])
    else:
        cmd.append("--system")
    cmd.extend(args)
    _run_stream(cmd, env=env, cwd=cwd)


def probe_environment(python_bin: Path | None = None) -> dict:
    """Inspect target Python/Torch/CUDA/GPU/CPU/RAM details using a fresh probe."""
    probe_code = """
import json, sys
info = {
    "py_tag": f"cp{sys.version_info.major}{sys.version_info.minor}",
    "py_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    "torch_version": None,
    "torchvision_version": None,
    "torch_mm": None,
    "cuda_version": None,
    "cu_major": None,
    "cu_mm": None,
    "cxx11abi": "TRUE",
    "gpu_cap": None,
    "gpu_name": None,
}
try:
    import torch
    info["torch_version"] = torch.__version__
    m = torch.__version__.split("+", 1)[0].split(".")
    if len(m) >= 2:
        info["torch_mm"] = f"{m[0]}.{m[1]}"
    info["cxx11abi"] = "TRUE" if getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", True) else "FALSE"
    cuda_ver = getattr(torch.version, "cuda", None)
    info["cuda_version"] = cuda_ver
    if cuda_ver:
        cparts = cuda_ver.split(".")
        if len(cparts) >= 2:
            info["cu_major"] = f"cu{cparts[0]}"
            info["cu_mm"] = f"cu{cparts[0]}{cparts[1]}"
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        info["gpu_cap"] = [int(cap[0]), int(cap[1])]
        info["gpu_name"] = torch.cuda.get_device_name(0)
except Exception as exc:
    info["torch_error"] = str(exc)
try:
    import torchvision
    info["torchvision_version"] = torchvision.__version__
except Exception:
    pass
print(json.dumps(info))
"""
    target = str(python_bin) if python_bin is not None else sys.executable
    raw = subprocess.check_output([target, "-c", probe_code], text=True)
    info = json.loads(raw.strip().splitlines()[-1])
    info["cpu_count"] = os.cpu_count() or 2
    info["total_ram_gb"] = _total_ram_gb()
    return info


def is_module_importable(module_name: str, python_bin: Path | None = None) -> bool:
    target = str(python_bin) if python_bin is not None else sys.executable
    proc = subprocess.run(
        [target, "-c", f"import torch, {module_name}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def write_torch_constraints(env_info: dict, path: Path) -> Path:
    """Write exact torch/torchvision version constraints so uv cannot overwrite them."""
    lines: list[str] = []
    if env_info.get("torch_version"):
        lines.append(f"torch=={env_info['torch_version']}")
    if env_info.get("torchvision_version"):
        lines.append(f"torchvision=={env_info['torchvision_version']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def verify_torch_match(before: dict, after: dict) -> None:
    """Fail loudly if dependency installation altered PyTorch / CUDA / C++11 ABI."""
    keys = ("torch_mm", "cu_major", "cxx11abi")
    diffs = {
        k: (before.get(k), after.get(k))
        for k in keys
        if before.get(k) != after.get(k)
    }
    if diffs:
        raise RuntimeError(
            "PyTorch environment drifted during dependency installation! "
            f"before=(torch={before.get('torch_version')}, cuda={before.get('cuda_version')}, abi={before.get('cxx11abi')}) vs "
            f"after=(torch={after.get('torch_version')}, cuda={after.get('cuda_version')}, abi={after.get('cxx11abi')}); "
            f"diffs={diffs}"
        )


def fetch_github_release_assets(repo: str, per_page: int = 100) -> list[dict]:
    url = f"https://api.github.com/repos/{repo}/releases?per_page={per_page}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "Lumine2-SM80-Colab-Installer",
    }
    gh_token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            releases = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        _log(f"[warn] Could not query GitHub releases for {repo}: {exc}")
        return []

    assets: list[dict] = []
    for rel in releases:
        if rel.get("draft"):
            continue
        for asset in rel.get("assets", []):
            if (asset.get("name") or "").endswith(".whl"):
                assets.append(
                    {
                        "name": asset["name"],
                        "browser_download_url": asset["browser_download_url"],
                        "size": asset.get("size", 0),
                    }
                )
    return assets


def cache_subdirs(cache_root: Path, env_info: dict) -> tuple[Path, Path]:
    py_tag = env_info["py_tag"]
    torch_mm = env_info.get("torch_mm") or "unknown"
    cu_major = env_info.get("cu_major") or "nocuda"
    abi = env_info.get("cxx11abi") or "TRUE"
    cap = env_info.get("gpu_cap")
    sm_tag = f"{cap[0]}{cap[1]}" if cap else "nosm"

    base_key = f"{py_tag}_torch{torch_mm}_{cu_major}_abi{abi}"
    prebuilt_dir = cache_root / "prebuilt" / base_key
    built_dir = cache_root / "built" / f"{base_key}_sm{sm_tag}"
    return prebuilt_dir, built_dir


def find_cached_wheel(
    cache_root: Path | None,
    dist_prefix: str,
    env_info: dict,
    plat_tag: str = "linux_x86_64",
) -> Path | None:
    """Look up a matching cached wheel in prebuilt/, built/, then root cache_dir."""
    if cache_root is None or not cache_root.exists():
        return None

    py_tag = env_info["py_tag"]
    torch_mm = env_info.get("torch_mm") or ""
    cu_major = env_info.get("cu_major") or ""
    cxx11abi = env_info.get("cxx11abi") or "TRUE"
    prebuilt_dir, built_dir = cache_subdirs(cache_root, env_info)

    for folder in (prebuilt_dir, built_dir):
        if not folder.is_dir():
            continue
        matches: list[tuple[tuple, Path]] = []
        for whl in folder.glob("*.whl"):
            tags = parse_wheel_tags(whl.name, dist_prefix)
            if tags is None:
                continue
            if tags["plat_tag"] != plat_tag or not _py_compatible(tags, py_tag):
                continue
            if not zipfile.is_zipfile(whl):
                continue
            matches.append(((_parse_version(tags["base_ver"]),), whl))
        if matches:
            matches.sort(key=lambda item: item[0], reverse=True)
            return matches[0][1]

    flat_assets = [{"name": p.name, "_path": p} for p in cache_root.glob("*.whl") if zipfile.is_zipfile(p)]
    best = select_best_wheel(
        flat_assets,
        dist_prefix=dist_prefix,
        py_tag=py_tag,
        torch_mm=torch_mm,
        cu_major=cu_major,
        cu_mm=env_info.get("cu_mm"),
        cxx11abi=cxx11abi,
        plat_tag=plat_tag,
    )
    return best["_path"] if best is not None else None


def download_wheel(url: str, dest_path: Path) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".whl.part")
    _log(f"[download] {url} -> {dest_path}")
    req = urllib.request.Request(url, headers={"User-Agent": "Lumine2-SM80-Colab-Installer"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out_f:
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total and total.isdigit() else None
        downloaded = 0
        last_pct = -10
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
            downloaded += len(chunk)
            if total_bytes:
                pct = int(downloaded * 100 / total_bytes)
                if pct >= last_pct + 20 or downloaded == total_bytes:
                    last_pct = pct
                    _log(
                        f"  ... {downloaded / (1024**2):.1f} / {total_bytes / (1024**2):.1f} MB ({pct}%)"
                    )
    if not zipfile.is_zipfile(tmp_path):
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file is not a valid wheel zip: {url}")
    os.replace(tmp_path, dest_path)
    return dest_path


def _torch_wheel_index(cu_major: str, target_torch_mm: str) -> str:
    if cu_major == "cu13":
        return "cu130"
    if cu_major == "cu12":
        ver = _parse_version(target_torch_mm)
        if ver <= _parse_version("2.5"):
            return "cu124"
        return "cu126"
    return cu_major


def install_pinned_pytorch(
    python_bin: Path | None,
    torch_version: str,
    torchvision_version: str,
    cuda_index: str,
    force_reinstall: bool = False,
) -> dict:
    """Install pinned torch + torchvision CUDA wheels if missing or mismatched."""
    env_info = probe_environment(python_bin)
    target_mm = ".".join(torch_version.split(".")[:2])
    current_mm = env_info.get("torch_mm")
    current_cuda = env_info.get("cu_major")
    target_cu_major = _normalize_cu_major(cuda_index)

    if (
        not force_reinstall
        and current_mm == target_mm
        and (target_cu_major is None or current_cuda == target_cu_major)
    ):
        _log(
            f"[torch] Keeping compatible PyTorch {env_info.get('torch_version')} "
            f"(CUDA={env_info.get('cuda_version')}, abi={env_info.get('cxx11abi')})"
        )
        return env_info

    _log(
        f"[torch] Installing pinned torch=={torch_version} torchvision=={torchvision_version} "
        f"from {cuda_index} ..."
    )
    uv_pip_install(
        [
            "--index-url",
            f"https://download.pytorch.org/whl/{cuda_index}",
            f"torch=={torch_version}",
            f"torchvision=={torchvision_version}",
        ],
        python_bin=python_bin,
    )
    new_info = probe_environment(python_bin)
    _log(
        f"[torch] Active environment: py={new_info['py_tag']} torch={new_info.get('torch_version')} "
        f"cuda={new_info.get('cuda_version')} abi={new_info.get('cxx11abi')} gpu={new_info.get('gpu_name')}"
    )
    return new_info


def install_cuda_package(
    pkg_spec: str,
    mod_name: str,
    dist_prefix: str,
    env_info: dict,
    cache_root: Path | None,
    python_bin: Path | None = None,
    release_repo: str | None = None,
    force_source: bool = False,
) -> None:
    if not force_source and is_module_importable(mod_name, python_bin=python_bin):
        _log(f"[ok] {mod_name} is already importable.")
        return

    # 1. Google Drive / local wheel cache
    if not force_source:
        cached = find_cached_wheel(cache_root, dist_prefix, env_info)
        if cached is not None:
            _log(f"[cache hit] Installing {pkg_spec} from cached wheel: {cached}")
            uv_pip_install(["--no-deps", str(cached)], python_bin=python_bin)
            return

    # 2. Verified pinned prebuilt wheel table (no GitHub API call needed)
    if not force_source:
        pinned = get_pinned_prebuilt_wheel(
            dist_prefix=dist_prefix,
            py_tag=env_info["py_tag"],
            cu_major=env_info.get("cu_major"),
            torch_mm=env_info.get("torch_mm"),
            cxx11abi=env_info.get("cxx11abi"),
        )
        if pinned is None and release_repo:
            assets = fetch_github_release_assets(release_repo, per_page=100)
            if env_info.get("torch_mm") and env_info.get("cu_major"):
                pinned = select_best_wheel(
                    assets,
                    dist_prefix=dist_prefix,
                    py_tag=env_info["py_tag"],
                    torch_mm=env_info["torch_mm"],
                    cu_major=env_info["cu_major"],
                    cu_mm=env_info.get("cu_mm"),
                    cxx11abi=env_info.get("cxx11abi", "TRUE"),
                )

        if pinned is not None:
            prebuilt_dir, _ = (
                cache_subdirs(cache_root, env_info)
                if cache_root is not None
                else (Path(tempfile.mkdtemp(prefix="lumine2_whl_")), Path())
            )
            dest_whl = prebuilt_dir / pinned["name"]
            if not (dest_whl.is_file() and zipfile.is_zipfile(dest_whl)):
                download_wheel(pinned["browser_download_url"], dest_whl)
            _log(f"[prebuilt] Installing {pkg_spec} from {dest_whl.name}")
            uv_pip_install(["--no-deps", str(dest_whl)], python_bin=python_bin)
            return

    # 3. Single-arch source build fallback + save built wheel to cache
    cap = env_info.get("gpu_cap")
    build_env = os.environ.copy()
    build_env["PYTHONUNBUFFERED"] = "1"
    if cap:
        build_env.update(arch_env_for_capability((cap[0], cap[1])))
    max_jobs = compute_safe_max_jobs(
        env_info["cpu_count"],
        env_info.get("total_ram_gb"),
        os.environ.get("MAX_JOBS"),
    )
    build_env["MAX_JOBS"] = str(max_jobs)
    if dist_prefix == "causal_conv1d":
        build_env["CAUSAL_CONV1D_FORCE_BUILD"] = "TRUE"

    _log(
        f"[source-build] Building {pkg_spec} for GPU={env_info.get('gpu_name')} "
        f"(TORCH_CUDA_ARCH_LIST={build_env.get('TORCH_CUDA_ARCH_LIST')}, MAX_JOBS={max_jobs}) ..."
    )
    target_py = str(python_bin) if python_bin is not None else sys.executable
    with tempfile.TemporaryDirectory(prefix=f"build_{dist_prefix}_") as tmp_dir:
        _run_stream(
            [
                target_py,
                "-m",
                "pip",
                "wheel",
                "--no-build-isolation",
                "--no-deps",
                "-v",
                "--wheel-dir",
                tmp_dir,
                pkg_spec,
            ],
            env=build_env,
        )
        built_whls = list(Path(tmp_dir).glob("*.whl"))
        if not built_whls:
            raise RuntimeError(f"pip wheel produced no .whl for {pkg_spec}")
        whl_to_install = built_whls[0]
        if cache_root is not None:
            _, built_dir = cache_subdirs(cache_root, env_info)
            built_dir.mkdir(parents=True, exist_ok=True)
            cached_dest = built_dir / whl_to_install.name
            shutil.copy2(whl_to_install, cached_dest)
            _log(f"[cache save] Saved source-built wheel to {cached_dest}")
            whl_to_install = cached_dest
        uv_pip_install(["--no-deps", str(whl_to_install)], python_bin=python_bin)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fast SM80+ dependency installer for Lumine2 Server")
    parser.add_argument(
        "--server-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "server",
        help="Path to server/ directory containing requirements-sm80.txt",
    )
    parser.add_argument(
        "--venv-dir",
        type=str,
        default="",
        help="Optional virtualenv path (e.g. /content/Lumine2/server/.venv) managed via uv venv.",
    )
    parser.add_argument(
        "--python-version",
        type=str,
        default="3.12",
        help="Python version for --venv-dir (default: 3.12 so cp312 prebuilt wheels match).",
    )
    parser.add_argument(
        "--torch-version",
        type=str,
        default="2.8.0",
        help="Pinned PyTorch version to install if missing/realigned (default: 2.8.0).",
    )
    parser.add_argument(
        "--torchvision-version",
        type=str,
        default="0.23.0",
        help="Pinned torchvision version paired with --torch-version (default: 0.23.0).",
    )
    parser.add_argument(
        "--cuda-index",
        type=str,
        default="cu128",
        help="PyTorch CUDA wheel index tag (default: cu128).",
    )
    parser.add_argument(
        "--triton-version",
        type=str,
        default="3.7.0",
        help="Pinned Triton version for flash-linear-attention gluon ops (default: 3.7.0; '' to skip).",
    )
    parser.add_argument(
        "--allow-non-sm80",
        action="store_true",
        help="Skip the pre-install SM80+ GPU check (for debugging only).",
    )
    parser.add_argument(
        "--pin-torch",
        action="store_true",
        help="Force installing --torch-version even if another torch version is already present.",
    )
    parser.add_argument(
        "--wheel-cache-dir",
        type=str,
        default=DEFAULT_WHEEL_CACHE,
        help="Directory (e.g. Google Drive) to cache/read .whl binaries. Pass '' to disable.",
    )
    parser.add_argument(
        "--force-source-build",
        action="store_true",
        help="Bypass cache/prebuilt wheels and run single-arch source build.",
    )
    args = parser.parse_args(argv)

    server_dir = args.server_dir.resolve()
    req_file = server_dir / "requirements-sm80.txt"
    if not req_file.is_file():
        raise FileNotFoundError(f"Missing {req_file}")

    cache_root = Path(args.wheel_cache_dir) if args.wheel_cache_dir else None

    os.environ["PYTHONUNBUFFERED"] = "1"
    if not args.allow_non_sm80:
        host_cap, host_gpu = probe_host_gpu_nvidia_smi()
        if host_cap is not None:
            _log(f"[gpu-check] Detected {host_gpu} (SM{host_cap[0]}{host_cap[1]})")
            validate_gpu_capability(host_cap, host_gpu)

    ensure_uv()

    python_bin: Path | None = None
    if args.venv_dir:
        python_bin = ensure_venv(Path(args.venv_dir), python_version=args.python_version)

    _log("[step 1/6] Ensuring pinned PyTorch + CUDA wheels ...")
    env_info = install_pinned_pytorch(
        python_bin=python_bin,
        torch_version=args.torch_version,
        torchvision_version=args.torchvision_version,
        cuda_index=args.cuda_index,
        force_reinstall=args.pin_torch,
    )

    with tempfile.TemporaryDirectory(prefix="lumine2_constraints_") as tmp_cdir:
        constraints_file = write_torch_constraints(env_info, Path(tmp_cdir) / "torch-constraints.txt")
        _log(f"[constraints] Locked PyTorch packages:\n{constraints_file.read_text(encoding='utf-8').strip()}")
        constraint_args = [
            "-c",
            str(constraints_file),
            "--extra-index-url",
            f"https://download.pytorch.org/whl/{args.cuda_index}",
            "--index-strategy",
            "unsafe-best-match",
        ]

        _log("[step 2/6] Installing build helpers (packaging, ninja, wheel, setuptools, pip) with uv ...")
        uv_pip_install(
            [*constraint_args, "--upgrade", "pip", "packaging", "ninja", "wheel", "setuptools"],
            python_bin=python_bin,
        )

        _log("[step 3/6] Installing requirements-sm80.txt with uv (torch constraints enforced) ...")
        uv_pip_install([*constraint_args, "-r", str(req_file)], python_bin=python_bin)

    if args.triton_version:
        _log(f"[triton] Installing pinned triton=={args.triton_version} (--no-deps) ...")
        uv_pip_install(["--no-deps", f"triton=={args.triton_version}"], python_bin=python_bin)

    _log("[re-probe] Inspecting actual .venv torch/CUDA/ABI after dependency installation ...")
    post_env_info = probe_environment(python_bin)
    _log(
        f"[env-post] py={post_env_info['py_tag']} torch={post_env_info.get('torch_version')} "
        f"cuda={post_env_info.get('cuda_version')} abi={post_env_info.get('cxx11abi')} "
        f"gpu={post_env_info.get('gpu_name')}"
    )
    verify_torch_match(env_info, post_env_info)
    if not args.allow_non_sm80 and post_env_info.get("gpu_cap") is not None:
        validate_gpu_capability(tuple(post_env_info["gpu_cap"]), post_env_info.get("gpu_name"))

    _log("[step 4/6] Installing causal-conv1d and flash-attn (cache -> pinned wheel -> fallback) ...")
    install_cuda_package(
        pkg_spec="causal-conv1d>=1.4.0",
        mod_name="causal_conv1d",
        dist_prefix="causal_conv1d",
        env_info=post_env_info,
        cache_root=cache_root,
        python_bin=python_bin,
        release_repo=CAUSAL_CONV1D_REPO,
        force_source=args.force_source_build,
    )
    install_cuda_package(
        pkg_spec="flash-attn>=2.6.3",
        mod_name="flash_attn",
        dist_prefix="flash_attn",
        env_info=post_env_info,
        cache_root=cache_root,
        python_bin=python_bin,
        release_repo=FLASH_ATTN_REPO,
        force_source=args.force_source_build,
    )

    if post_env_info.get("torch_mm") == "2.8":
        import ctypes.util
        has_numa = (
            ctypes.util.find_library("numa") is not None
            or Path("/usr/lib/x86_64-linux-gnu/libnuma.so.1").is_file()
        )
        if not has_numa and sys.platform.startswith("linux"):
            if shutil.which("apt-get") and getattr(os, "geteuid", lambda: -1)() == 0:
                _log("[marlin] Installing libnuma1 via apt-get (required by sgl-kernel) ...")
                try:
                    subprocess.run(["apt-get", "update", "-qq"], check=True)
                    subprocess.run(
                        ["apt-get", "install", "-y", "-qq", "--no-install-recommends", "libnuma1"],
                        check=True,
                    )
                except Exception as exc:
                    _log(f"[marlin] Warning: failed to install libnuma1 ({exc}); install manually with `apt-get install -y libnuma1`.")
            else:
                _log("[marlin] Warning: libnuma.so.1 not found; if sgl_kernel fails to import, install `libnuma1` (apt-get install -y libnuma1).")
        _log("[marlin] Installing prebuilt sgl-kernel==0.3.14.post1+cu128 (--no-deps) for torch 2.8 CUDA Marlin W4A16 ...")
        try:
            uv_pip_install(["--no-deps", SGL_KERNEL_TORCH28_CU128_WHL_URL], python_bin=python_bin)
        except Exception as exc:
            _log(f"[marlin] Warning: sgl-kernel install failed ({exc}); falling back to Triton W4A16 backend.")

    _log("[step 5/6] Installing Lumine2 server package (editable, --no-deps) ...")
    uv_pip_install(["--no-deps", "-e", str(server_dir)], python_bin=python_bin)

    _log("[step 6/6] Verifying core imports in target Python ...")
    target_py = str(python_bin) if python_bin is not None else sys.executable
    _run_stream(
        [
            target_py,
            "-c",
            (
                "import sys, torch, triton, triton.experimental.gluon.language.extra, "
                "causal_conv1d, flash_attn, fla, sash; "
                "print('PYTHON:', sys.version.split()[0], '| TORCH:', torch.__version__, "
                "'| TRITON:', triton.__version__, '| FLASH_ATTN:', flash_attn.__version__, "
                "'| CAUSAL_CONV1D:', causal_conv1d.__version__, '| FLA:', fla.__version__)"
            ),
        ]
    )
    _log("[done] SM80+ dependencies installed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
