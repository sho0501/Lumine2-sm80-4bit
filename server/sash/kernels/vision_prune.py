"""Hybrid vision-token pruning: GeoPrune + STC-Pruner + DriveSink-style sink.

Inserted between the ViT and the 32-layer LLM prefill.  Three 2026-era ideas
are combined:

* **GeoPrune (spatial importance)** -- remove the mean and the dominant
  principal component (top-1 SVD direction) from the ViT features ``V`` and
  score each token by the L2 norm of its residual.  Tokens that are just
  "more of the dominant background" score low; tokens carrying unique
  spatial information score high.
* **STC-Pruner (temporal importance)** -- score each token by the cosine
  distance ``1 - cos(V_i, V_prev_i)`` against the previous frame's ViT
  output at the same spatial position.  Static regions score low, changed
  regions score high.  Spatial and temporal scores are z-standardised and
  blended with ``VISION_PRUNE_TEMPORAL_WEIGHT``.
* **DriveSink-style sink compensation** -- kept tokens retain their original
  ascending (spatial) order and their original 3D M-RoPE ``(t, h, w)``
  coordinates; the mean feature of the dropped tokens is added, weighted by
  ``VISION_PRUNE_SINK_ALPHA``, into the embedding of the preceding
  ``<|vision_start|>`` token, so the dropped mass is not silently lost.

Configuration is read directly from the environment (not the ``sash.config``
registry, so enabling this module never changes any existing setting):

* ``VISION_PRUNE_KEEP_RATIO``    float in (0, 1], default ``1.0``.
  ``1.0`` is a complete bypass: the input tensors are returned untouched
  (bit-identical) and no state is recorded.
* ``VISION_PRUNE_TEMPORAL_WEIGHT`` float in [0, 1], default ``0.35``.
* ``VISION_PRUNE_SINK_ALPHA``    float >= 0, default ``0.15`` (``0.0`` off).

State: the pruner remembers the previous frame's ViT output per image
segment.  ``reset()`` (wired to ``Executor.reset``) clears it; the first
frame after a reset, a shape/resolution change, or a segment-count change
falls back to spatial scores only.
"""
from __future__ import annotations

import math
import os

import torch

ENV_KEEP_RATIO = "VISION_PRUNE_KEEP_RATIO"
ENV_TEMPORAL_WEIGHT = "VISION_PRUNE_TEMPORAL_WEIGHT"
ENV_SINK_ALPHA = "VISION_PRUNE_SINK_ALPHA"
ENV_COVERAGE_BLOCK = "VISION_PRUNE_COVERAGE_BLOCK"

DEFAULT_KEEP_RATIO = 1.0
DEFAULT_TEMPORAL_WEIGHT = 0.35
DEFAULT_SINK_ALPHA = 0.15


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _top_pc_power_iteration(centered: torch.Tensor, steps: int = 3) -> torch.Tensor:
    """Top right singular vector of ``centered`` via power iteration.

    Replaces a full SVD (tens of ms at ViT sizes, and a host synchronisation
    magnet) with 3 unrolled matvec steps in float32 and no synchronisation:
    ``v = normalize(X^T (X v))`` x3.  The initial vector is the centred row
    with the largest norm (data-driven, deterministic), which already
    carries a large component along the dominant direction, so 3 steps are
    ample when the top singular value is separated -- the usual case for
    ViT features with a dominant background direction.
    """
    import torch.nn.functional as F
    norms = centered.norm(dim=1)
    v = centered[norms.argmax()]  # tensor index: no host synchronisation
    # No float()/item() on the hot path: that would synchronise the GPU.
    # A zero row stays zero through F.normalize's clamped denominator and
    # simply yields a zero component (residual = centred features).
    v = v / v.norm().clamp_min(1e-12)
    for _ in range(steps):
        v = F.normalize(centered.T @ (centered @ v), dim=0)
    return v


def spatial_scores(vis: torch.Tensor) -> torch.Tensor:
    """GeoPrune residual norms for ``vis`` of shape ``[N, D]`` -> ``[N]`` float32."""
    v = vis.detach().float()
    n = v.shape[0]
    if n <= 1:
        return torch.zeros(n, dtype=torch.float32, device=v.device)
    centered = v - v.mean(dim=0, keepdim=True)
    top = _top_pc_power_iteration(centered)           # [D]
    proj = centered @ top                             # [N]
    residual = centered - proj.unsqueeze(1) * top.unsqueeze(0)
    return residual.norm(dim=1)


def temporal_scores(vis: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """Per-token cosine distance ``1 - cos(V_i, V_prev_i)`` -> ``[N]`` float32."""
    v = vis.detach().float()
    p = prev.detach().float()
    denom = v.norm(dim=1) * p.norm(dim=1)
    cos = torch.zeros(v.shape[0], dtype=torch.float32, device=v.device)
    nz = denom > 0
    if bool(nz.any()):
        cos[nz] = (v[nz] * p[nz]).sum(dim=1) / denom[nz]
    return (1.0 - cos.clamp(-1.0, 1.0))


def _standardise(x: torch.Tensor) -> torch.Tensor:
    std = x.std()
    if not torch.isfinite(std) or float(std) <= 0.0:
        return torch.zeros_like(x)
    return (x - x.mean()) / std


def combined_scores(vis: torch.Tensor, prev: torch.Tensor | None,
                    temporal_weight: float) -> torch.Tensor:
    """Blended importance score per token; spatial-only when ``prev`` is unusable."""
    s_spatial = _standardise(spatial_scores(vis))
    if prev is None or prev.shape != vis.shape or temporal_weight <= 0.0:
        return s_spatial
    s_temporal = _standardise(temporal_scores(vis, prev))
    w = min(1.0, max(0.0, float(temporal_weight)))
    return (1.0 - w) * s_spatial + w * s_temporal


def keep_count(n: int, keep_ratio: float) -> int:
    if n <= 0:
        return 0
    if keep_ratio >= 1.0:
        return n
    return max(1, min(n, int(math.ceil(n * keep_ratio))))


class VisionTokenPruner:
    """Stateful per-segment pruner; one instance per ``Executor``."""

    def __init__(self, keep_ratio: float | None = None,
                 temporal_weight: float | None = None,
                 sink_alpha: float | None = None,
                 coverage_block: int | None = None):
        if keep_ratio is None:
            keep_ratio = _env_float(ENV_KEEP_RATIO, DEFAULT_KEEP_RATIO)
        if temporal_weight is None:
            temporal_weight = _env_float(ENV_TEMPORAL_WEIGHT, DEFAULT_TEMPORAL_WEIGHT)
        if sink_alpha is None:
            sink_alpha = _env_float(ENV_SINK_ALPHA, DEFAULT_SINK_ALPHA)
        if coverage_block is None:
            coverage_block = int(_env_float(ENV_COVERAGE_BLOCK, 0.0))
        if not (0.0 < float(keep_ratio) <= 1.0):
            raise ValueError(f"{ENV_KEEP_RATIO} must be in (0, 1], got {keep_ratio}")
        if not (0.0 <= float(temporal_weight) <= 1.0):
            raise ValueError(f"{ENV_TEMPORAL_WEIGHT} must be in [0, 1], got {temporal_weight}")
        if float(sink_alpha) < 0.0:
            raise ValueError(f"{ENV_SINK_ALPHA} must be >= 0, got {sink_alpha}")
        self.keep_ratio = float(keep_ratio)
        self.temporal_weight = float(temporal_weight)
        self.sink_alpha = float(sink_alpha)
        self.coverage_block = int(coverage_block)
        self._prev: dict[int, torch.Tensor] = {}
        self.last_info: dict = {}

    @classmethod
    def from_env(cls) -> "VisionTokenPruner":
        return cls()

    @property
    def enabled(self) -> bool:
        return self.keep_ratio < 1.0

    def reset(self) -> None:
        self._prev.clear()
        self.last_info = {}

    def keep_indices(self, vis: torch.Tensor, segment: int = 0,
                     hw: torch.Tensor | None = None) -> torch.Tensor:
        """Ascending (spatial-order) indices of the tokens to keep for one image.

        ``vis`` is ``[N, D]``.  Always records ``vis`` as the new previous
        frame for this segment (unless bypassed at ``keep_ratio == 1.0``).

        When ``coverage_block`` > 1 and per-token ``hw`` ([N, 2] M-RoPE
        h/w coordinates) is given, the highest-scoring token of every
        ``coverage_block`` x ``coverage_block`` spatial block is protected
        (always kept) and the remaining budget is filled by score -- this
        guarantees no screen region is fully pruned away.
        """
        n = vis.shape[0]
        if not self.enabled or n == 0:
            return torch.arange(n, device=vis.device)
        prev = self._prev.get(segment)
        if prev is not None and prev.shape != vis.shape:
            prev = None  # resolution / token-count change: spatial only
        scores = combined_scores(vis, prev, self.temporal_weight)
        if segment not in self._prev and len(self._prev) >= 8:
            self._prev.pop(next(iter(self._prev)))  # bound long-run state
        self._prev[segment] = vis.detach().clone()
        k = keep_count(n, self.keep_ratio)
        if k >= n:
            return torch.arange(n, device=vis.device)
        forced = None
        if self.coverage_block > 1 and hw is not None and hw.shape[0] == n:
            b = self.coverage_block
            block_ids = (hw[:, 0].long() // b) * 4096 + (hw[:, 1].long() // b)
            n_blocks = int(block_ids.max()) + 1  # one small sync, coverage only
            block_max = torch.full((n_blocks,), float("-inf"),
                                   dtype=scores.dtype, device=scores.device)
            block_max.index_reduce_(0, block_ids, scores, "amax",
                                    include_self=True)
            forced = (scores >= block_max[block_ids]).nonzero(as_tuple=True)[0]
            if forced.shape[0] >= k:
                top = forced[torch.topk(scores[forced], k).indices]
                return top.sort().values
        if forced is not None and forced.shape[0] > 0:
            rest_mask = torch.ones(n, dtype=torch.bool, device=vis.device)
            rest_mask[forced] = False
            rest = rest_mask.nonzero(as_tuple=True)[0]
            top_rest = rest[torch.topk(scores[rest],
                                        k - forced.shape[0]).indices]
            return torch.cat([forced, top_rest]).sort().values
        top = torch.topk(scores, k).indices
        return top.sort().values


def apply_vision_prune(x: torch.Tensor, input_ids: torch.Tensor,
                       pos_ids: torch.Tensor | None, pruner: VisionTokenPruner,
                       *, vision_start_id: int, image_pad_id: int):
    """Compact a prefill sequence in-place semantics; returns new tensors.

    ``x`` is ``[1, T, D]`` with vision features already inserted at the
    ``image_pad_id`` positions, ``input_ids`` is ``[1, T]`` and ``pos_ids``
    is ``[3, T]`` (or ``None``).  For every contiguous image-pad segment:

    * tokens are selected with :meth:`VisionTokenPruner.keep_indices`,
    * dropped tokens' mean feature, scaled by ``sink_alpha``, is added to
      the embedding of the token immediately before the segment when that
      token is ``vision_start_id`` (DriveSink-style sink compensation),
    * kept tokens stay in ascending spatial order and keep their original
      ``pos_ids`` columns (original 3D M-RoPE coordinates).

    Returns ``(x, input_ids, pos_ids, info)``.  When the pruner is disabled
    the original objects are returned unchanged (bit-identical bypass).
    ``pos_ids._next_rope`` (set by the CPU layout) is preserved, so the
    caller's ``req.rope_pos`` still advances past the *original* image
    extent while ``kv_seq`` / ``req.pos`` advance by the compacted length.
    """
    import time
    _t0 = time.perf_counter()
    info = {"kept_vis": 0, "dropped_vis": 0, "segments": 0, "prune_ms": 0.0}
    if pruner is None or not pruner.enabled:
        return x, input_ids, pos_ids, info
    tokens = input_ids[0].tolist()
    t_len = len(tokens)
    keep_mask = torch.ones(t_len, dtype=torch.bool, device=x.device)
    x = x.clone()  # sink compensation writes into x; never mutate the caller's copy
    segment = 0
    i = 0
    while i < t_len:
        if tokens[i] != image_pad_id:
            i += 1
            continue
        j = i + 1
        while j < t_len and tokens[j] == image_pad_id:
            j += 1
        vis = x[0, i:j].detach()  # inserted ViT features for this segment
        hw = None
        if pruner.coverage_block > 1 and pos_ids is not None:
            pos_slice = pos_ids[:, i:j]
            hw = torch.stack([pos_slice[1], pos_slice[2]], dim=1)
        idx = pruner.keep_indices(vis, segment=segment, hw=hw)
        n_seg = j - i
        info["segments"] += 1
        info["kept_vis"] += int(idx.shape[0])
        info["dropped_vis"] += int(n_seg - idx.shape[0])
        if idx.shape[0] < n_seg:
            dropped_mask = torch.ones(n_seg, dtype=torch.bool, device=x.device)
            dropped_mask[idx] = False
            if pruner.sink_alpha > 0.0 and i > 0 and tokens[i - 1] == vision_start_id:
                dropped_mean = vis[dropped_mask].float().mean(dim=0).to(x.dtype)
                x[0, i - 1] += pruner.sink_alpha * dropped_mean
            seg_keep = torch.zeros(n_seg, dtype=torch.bool, device=x.device)
            seg_keep[idx] = True
            keep_mask[i:j] = seg_keep
        segment += 1
        i = j
    if info["dropped_vis"] == 0:
        # CPU-side dispatch time (no GPU synchronisation, by design).
        info["prune_ms"] = (time.perf_counter() - _t0) * 1000.0
        pruner.last_info = info
        return x, input_ids, pos_ids, info
    new_x = x[:, keep_mask]
    new_ids = input_ids[:, keep_mask]
    new_pos = None
    if pos_ids is not None:
        new_pos = pos_ids[:, keep_mask]
        next_rope = getattr(pos_ids, "_next_rope", None)
        if next_rope is not None:
            new_pos._next_rope = next_rope
    info["prune_ms"] = (time.perf_counter() - _t0) * 1000.0
    pruner.last_info = info
    return new_x, new_ids, new_pos, info
