"""STC-Cacher: temporal patch caching for the ViT forward (CVPR-2026 style).

The ViT is the remaining fixed cost after vision-token pruning (~74 ms of
every prefill).  Consecutive game frames at 5 Hz overlap heavily, so most
patches do not need the full ViT stack every frame:

* the first ``split_layer`` blocks (early layers) always run on all
  patches -- they are cheap and produce the change signal;
* per-patch change = cosine distance between the current early features
  and the previous frame's early features at the same position;
* a frame whose mean change is below ``static_thresh`` is *static*: the
  remaining blocks are skipped entirely and the previous frame's final
  (pre-merge) ViT features are reused as-is;
* otherwise only the top ``active_ratio`` most-changed patches run through
  the remaining blocks (with their original 2D RoPE rows), and the final
  features are composited as ``new[active]`` over ``prev_final``;
* the first frame, any shape/resolution change, a reset, and every
  ``refresh_every``-th step run the full stack to bound drift.

Everything is behind ``STC_CACHER_ENABLE`` (default ``0`` = OFF).  When
disabled, :func:`get_stc_cacher` returns ``None`` and ``vit_forward`` uses
the existing CUDA-graph path completely untouched (zero effect).
"""

from __future__ import annotations

import math
import os

import torch

ENV_ENABLE = "STC_CACHER_ENABLE"
ENV_SPLIT_LAYER = "STC_CACHER_SPLIT_LAYER"
ENV_ACTIVE_RATIO = "STC_CACHER_ACTIVE_RATIO"
ENV_STATIC_THRESH = "STC_CACHER_STATIC_THRESH"
ENV_REFRESH_EVERY = "STC_CACHER_REFRESH_EVERY"

DEFAULT_SPLIT_LAYER = 3
DEFAULT_ACTIVE_RATIO = 0.60
DEFAULT_STATIC_THRESH = 0.002
DEFAULT_REFRESH_EVERY = 15


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return float(default)
    return float(raw)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def stc_cacher_enabled() -> bool:
    return _env_flag(ENV_ENABLE)


class STCCacher:
    """Per-segment temporal cache over ViT block outputs.

    ``run_blocks`` supplied by the caller executes blocks ``[start, end)``
    on a (possibly subset) feature matrix with matching RoPE rows:
    ``run_blocks(x_sub, start, end, cos_sub, sin_sub) -> x_sub'``.
    """

    def __init__(self, split_layer: int | None = None,
                 active_ratio: float | None = None,
                 static_thresh: float | None = None,
                 refresh_every: int | None = None):
        if split_layer is None:
            split_layer = int(_env_float(ENV_SPLIT_LAYER, DEFAULT_SPLIT_LAYER))
        if active_ratio is None:
            active_ratio = _env_float(ENV_ACTIVE_RATIO, DEFAULT_ACTIVE_RATIO)
        if static_thresh is None:
            static_thresh = _env_float(ENV_STATIC_THRESH, DEFAULT_STATIC_THRESH)
        if refresh_every is None:
            refresh_every = int(_env_float(ENV_REFRESH_EVERY, DEFAULT_REFRESH_EVERY))
        if split_layer < 0:
            raise ValueError(f"{ENV_SPLIT_LAYER} must be >= 0, got {split_layer}")
        if not (0.0 < float(active_ratio) <= 1.0):
            raise ValueError(f"{ENV_ACTIVE_RATIO} must be in (0, 1], got {active_ratio}")
        if float(static_thresh) < 0.0:
            raise ValueError(f"{ENV_STATIC_THRESH} must be >= 0, got {static_thresh}")
        if refresh_every < 1:
            raise ValueError(f"{ENV_REFRESH_EVERY} must be >= 1, got {refresh_every}")
        self.split_layer = int(split_layer)
        self.active_ratio = float(active_ratio)
        self.static_thresh = float(static_thresh)
        self.refresh_every = int(refresh_every)
        self._state: dict[int, dict] = {}
        self.last_info: dict = {}

    # Long-running servers see one segment per image slot of a turn; the
    # state dict is capped so a pathological turn cannot grow it without
    # bound between resets (each entry is ~2 frame-sized feature tensors).
    _MAX_SEGMENTS = 8

    def reset(self) -> None:
        self._state.clear()
        self.last_info = {}

    def run(self, x: torch.Tensor, n_blocks: int, run_blocks,
            cos: torch.Tensor, sin: torch.Tensor,
            segment: int = 0) -> torch.Tensor:
        """Return final (pre-merge) ViT features for patch features ``x``.

        ``x`` is ``[N, D]`` (patch embedding + positional embedding already
        applied).  ``run_blocks(x, a, b, cos, sin)`` runs blocks ``a..b-1``.
        """
        n = x.shape[0]
        split = min(self.split_layer, n_blocks)

        def _call(x_, a, b, cos_, sin_, resume_h=None, emit_h=False):
            if b <= a:
                return x_, None
            out = run_blocks(x_, a, b, cos_, sin_,
                             resume_h=resume_h, emit_h=emit_h)
            if emit_h and isinstance(out, tuple):
                return out
            return out, None

        st = self._state.get(segment)
        if st is None and len(self._state) >= self._MAX_SEGMENTS:
            self._state.pop(next(iter(self._state)))  # evict oldest slot
            st = None
        if st is not None and st["shape"] == tuple(x.shape):
            st["steps"] += 1  # frames since the last full compute
        full = (
            st is None
            or st["shape"] != tuple(x.shape)
            or st["steps"] >= self.refresh_every
        )
        if full:
            early, h = _call(x, 0, split, cos, sin, emit_h=True) \
                if split else (x, None)
            final = _call(early, split, n_blocks, cos, sin,
                          resume_h=h)[0] if n_blocks > split else early
            self._state[segment] = {
                "shape": tuple(x.shape),
                "early": early.detach().clone(),
                "final": final.detach().clone(),
                "steps": 0,
            }
            self.last_info = {"mode": "full", "active": n, "segment": segment}
            return final

        early, h = _call(x, 0, split, cos, sin, emit_h=True) \
            if split else (x, None)
        # Per-patch change vs the previous frame's early features.
        a = early.detach().float()
        b = st["early"].float()
        denom = a.norm(dim=1) * b.norm(dim=1)
        cos_sim = torch.zeros(n, dtype=torch.float32, device=x.device)
        nz = denom > 0
        if bool(nz.any()):
            cos_sim[nz] = (a[nz] * b[nz]).sum(dim=1) / denom[nz]
        change = 1.0 - cos_sim.clamp(-1.0, 1.0)
        mean_change = float(change.mean())

        if mean_change < self.static_thresh:
            # Static frame: skip the remaining blocks entirely.
            st["early"] = early.detach().clone()
            self.last_info = {"mode": "static", "active": 0,
                              "mean_change": mean_change, "segment": segment}
            return st["final"]

        k = max(1, min(n, int(math.ceil(n * self.active_ratio))))
        active = torch.topk(change, k).indices
        active_sorted = active.sort().values
        resume_h = None
        if h is not None:
            resume_h = (h[0][active_sorted],
                        h[1][active_sorted] if h[1] is not None else None)
        new_part = _call(early[active_sorted], split, n_blocks,
                         cos[active_sorted], sin[active_sorted],
                         resume_h=resume_h)[0] \
            if n_blocks > split else early[active_sorted]
        final = st["final"].clone()
        final[active_sorted] = new_part.to(final.dtype)
        st["early"] = early.detach().clone()
        st["final"] = final.detach().clone()
        self.last_info = {"mode": "partial", "active": int(k),
                          "mean_change": mean_change, "segment": segment}
        return final


_CACHER: STCCacher | None = None
_CACHER_READY = False


def get_stc_cacher() -> STCCacher | None:
    """Process-wide cacher, or ``None`` when STC_CACHER_ENABLE is off."""
    global _CACHER, _CACHER_READY
    if not _CACHER_READY:
        _CACHER = STCCacher() if stc_cacher_enabled() else None
        _CACHER_READY = True
    return _CACHER
