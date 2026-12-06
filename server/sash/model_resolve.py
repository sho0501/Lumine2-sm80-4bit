"""Resolve local model directories or Hugging Face repo IDs (with HF_HUB_DISABLE_XET=1)."""
from __future__ import annotations

import os
from pathlib import Path


def resolve_model_path(model_spec: str | None) -> str:
    """Resolve ``model_spec`` to a local directory path.

    - Existing local directory -> resolved absolute path string.
    - Non-existing ``owner/repo`` Hugging Face repo ID -> downloads via
      ``huggingface_hub.snapshot_download`` with ``HF_HUB_DISABLE_XET=1``.
    - Empty/None -> returns ``""``.
    """
    raw = (model_spec or "").strip()
    if not raw:
        return ""
    local = Path(raw)
    if local.is_dir():
        return str(local.resolve())
    if "/" in raw and not raw.startswith(("/", "\\", ".")) and ":" not in raw:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import snapshot_download

        print(f"[model_resolve] Downloading {raw} via Hugging Face Hub (HF_HUB_DISABLE_XET=1) ...", flush=True)
        return str(Path(snapshot_download(repo_id=raw)).resolve())
    raise FileNotFoundError(
        f"MODEL_PATH={raw!r} is neither an existing directory nor a valid Hugging Face repo ID (e.g. sho0501/Lumine2-EN-4bit-W4A16)"
    )
