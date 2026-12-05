"""Unit tests for the GeoPrune + STC-Pruner + sink-compensation module.

Pure-torch tests: no model weights, no CUDA required.
"""
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sash.kernels.vision_prune import (
    VisionTokenPruner,
    apply_vision_prune,
    combined_scores,
    keep_count,
    spatial_scores,
    temporal_scores,
)

from sash.special_tokens import IMAGE_PAD_ID, VISION_START_ID

D = 16


def _seq(n_vis=20, d=D, seed=0, n_prefix=3, n_suffix=2):
    g = torch.Generator().manual_seed(seed)
    ids = torch.full((1, n_prefix + 1 + n_vis + n_suffix), 7, dtype=torch.long)
    ids[0, n_prefix] = VISION_START_ID
    ids[0, n_prefix + 1:n_prefix + 1 + n_vis] = IMAGE_PAD_ID
    x = torch.randn((1, ids.shape[1], d), generator=g)
    # Distinctive vision rows: one strong outlier that must survive pruning.
    vis = torch.randn((n_vis, d), generator=g) * 0.1
    vis[5] += 10.0
    x[0, n_prefix + 1:n_prefix + 1 + n_vis] = vis
    pos = torch.zeros(3, ids.shape[1], dtype=torch.long)
    for c in range(ids.shape[1]):
        pos[:, c] = c
    # M-RoPE-like coordinates for the vision block: t constant, h/w grid.
    side = int(n_vis ** 0.5)
    for k in range(n_vis):
        pos[0, n_prefix + 1 + k] = 100
        pos[1, n_prefix + 1 + k] = 100 + k // side
        pos[2, n_prefix + 1 + k] = 100 + k % side
    pos._next_rope = 999
    return x, ids, pos, n_prefix


def test_keep_ratio_1_is_bit_identical_bypass():
    x, ids, pos, _ = _seq()
    pruner = VisionTokenPruner(keep_ratio=1.0)
    x2, ids2, pos2, info = apply_vision_prune(
        x, ids, pos, pruner,
        vision_start_id=VISION_START_ID, image_pad_id=IMAGE_PAD_ID)
    assert x2 is x and ids2 is ids and pos2 is pos
    assert info["dropped_vis"] == 0
    assert not pruner.enabled
    assert pruner._prev == {}  # bypass records no temporal state


def test_spatial_order_and_mrope_coords_preserved():
    x, ids, pos, n_prefix = _seq(n_vis=20)
    pruner = VisionTokenPruner(keep_ratio=0.5, sink_alpha=0.0)
    x2, ids2, pos2, info = apply_vision_prune(
        x.clone(), ids, pos, pruner,
        vision_start_id=VISION_START_ID, image_pad_id=IMAGE_PAD_ID)
    assert info["kept_vis"] == 10 and info["dropped_vis"] == 10
    assert x2.shape[1] == x.shape[1] - 10
    kept_pad = (ids2[0] == IMAGE_PAD_ID).nonzero(as_tuple=True)[0]
    assert kept_pad.shape[0] == 10
    # Ascending spatial order + M-RoPE preservation: the kept vision columns
    # of pos2 must appear as a subsequence, in order, of the original vision
    # columns of pos (compacted indices differ from original indices).
    orig_cols = [tuple(pos[:, n_prefix + 1 + k].tolist()) for k in range(20)]
    kept_cols = [tuple(pos2[:, int(p)].tolist()) for p in kept_pad]
    it = iter(orig_cols)
    assert all(any(col == nxt for nxt in it) for col in kept_cols)
    # Non-vision tokens are all retained, in order.
    assert torch.equal(ids2[0][ids2[0] != IMAGE_PAD_ID],
                       ids[0][ids[0] != IMAGE_PAD_ID])
    assert pos2._next_rope == 999  # rope cursor still past the original image


def test_outlier_token_survives_spatial_pruning():
    x, ids, pos, n_prefix = _seq(n_vis=20)
    # Dominant background lives in dim 0 (removed as PC1); the outlier's
    # spike is orthogonal to it, so its GeoPrune residual must dominate.
    vis = torch.zeros(20, D)
    vis[:, 0] = torch.linspace(0.0, 10.0, 20)  # high-variance background = PC1
    vis += torch.randn(vis.shape, generator=torch.Generator().manual_seed(3)) * 0.05
    vis[5, 1] += 10.0
    x[0, n_prefix + 1:n_prefix + 1 + 20] = vis
    pruner = VisionTokenPruner(keep_ratio=0.25, sink_alpha=0.0)
    x2, ids2, pos2, _ = apply_vision_prune(
        x.clone(), ids, pos, pruner,
        vision_start_id=VISION_START_ID, image_pad_id=IMAGE_PAD_ID)
    kept_rows = x2[0][(ids2[0] == IMAGE_PAD_ID)]
    outlier_row = x[0, n_prefix + 1 + 5]
    assert any(torch.equal(r, outlier_row) for r in kept_rows)


def test_sink_compensation_adds_dropped_mean_to_vision_start():
    x, ids, pos, n_prefix = _seq(n_vis=10)
    alpha = 0.15
    pruner = VisionTokenPruner(keep_ratio=0.5, sink_alpha=alpha)
    before = x.clone()
    x2, ids2, _, info = apply_vision_prune(
        x.clone(), ids, pos, pruner,
        vision_start_id=VISION_START_ID, image_pad_id=IMAGE_PAD_ID)
    # Recompute the expected sink: a fresh pruner on the same first frame
    # (spatial-only, deterministic) selects the same kept set.
    fresh = VisionTokenPruner(keep_ratio=0.5, sink_alpha=alpha)
    kept_local = fresh.keep_indices(before[0, n_prefix + 1:n_prefix + 1 + 10].clone()).tolist()
    dropped = [n_prefix + 1 + k for k in range(10) if k not in kept_local]
    assert dropped
    expected = before[0, n_prefix] + alpha * before[0, dropped].float().mean(0).to(x.dtype)
    assert torch.allclose(x2[0, n_prefix], expected, atol=1e-5)


def test_sink_alpha_zero_disables_compensation():
    x, ids, pos, n_prefix = _seq(n_vis=10)
    pruner = VisionTokenPruner(keep_ratio=0.5, sink_alpha=0.0)
    x2, *_ = apply_vision_prune(
        x.clone(), ids, pos, pruner,
        vision_start_id=VISION_START_ID, image_pad_id=IMAGE_PAD_ID)
    assert torch.equal(x2[0, n_prefix], x[0, n_prefix])


def test_temporal_scores_and_reset_fallback():
    g = torch.Generator().manual_seed(1)
    v1 = torch.randn((12, D), generator=g)
    pruner = VisionTokenPruner(keep_ratio=0.5, temporal_weight=1.0, sink_alpha=0.0)
    idx1 = pruner.keep_indices(v1.clone(), segment=0)  # first frame: spatial only
    assert idx1.shape[0] == 6
    # Second frame identical except token 3 changes drastically -> with
    # temporal weight 1.0 that token must be kept.
    v2 = v1.clone()
    v2[3] += 20.0
    idx2 = pruner.keep_indices(v2, segment=0)
    assert 3 in idx2.tolist()
    # After reset, the changed-token advantage disappears (spatial only).
    pruner.reset()
    assert pruner._prev == {}
    idx3 = pruner.keep_indices(v2.clone(), segment=0)
    assert idx3.shape[0] == 6


def test_resolution_change_falls_back_to_spatial():
    g = torch.Generator().manual_seed(2)
    pruner = VisionTokenPruner(keep_ratio=0.5, temporal_weight=1.0)
    pruner.keep_indices(torch.randn((10, D), generator=g), segment=0)
    # Different N (resolution change): must not raise and must not use prev.
    idx = pruner.keep_indices(torch.randn((14, D), generator=g), segment=0)
    assert idx.shape[0] == keep_count(14, 0.5)


def test_score_helpers():
    v = torch.eye(4, 8)
    s = spatial_scores(v)
    assert s.shape == (4,)
    t = temporal_scores(v, v)
    assert torch.allclose(t, torch.zeros(4), atol=1e-6)
    c = combined_scores(v, None, 0.35)
    assert c.shape == (4,)
    assert keep_count(880, 0.5) == 440
    assert keep_count(880, 0.35) == 308
    assert keep_count(3, 0.01) == 1


def test_power_iteration_matches_svd_reference():
    # Well-separated spectrum: dim0 variance dominates.  The 3-step power
    # iteration's residual scores must closely track the exact SVD scores.
    g = torch.Generator().manual_seed(7)
    v = torch.randn((64, 32), generator=g) * 0.1
    v[:, 0] = torch.linspace(0.0, 20.0, 64)
    v[10, 5] += 8.0
    centered = v - v.mean(0, keepdim=True)
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    ref = (centered - (centered @ vh[0]).unsqueeze(1) * vh[0].unsqueeze(0)).norm(dim=1)
    got = spatial_scores(v)
    corr = torch.corrcoef(torch.stack([ref, got]))[0, 1]
    assert float(corr) > 0.99
    assert int(got.argmax()) == 10  # the orthogonal spike keeps the top score


def test_prune_ms_reported_in_info():
    x, ids, pos, _ = _seq(n_vis=20)
    pruner = VisionTokenPruner(keep_ratio=0.5)
    *_rest, info = apply_vision_prune(
        x.clone(), ids, pos, pruner,
        vision_start_id=VISION_START_ID, image_pad_id=IMAGE_PAD_ID)
    assert info["segments"] == 1 and info["prune_ms"] >= 0.0


def test_coverage_protects_every_block():
    # 4x6 grid, 2x2 blocks -> 6 blocks; keep_ratio forces heavy pruning but
    # every block's best token must survive.
    g = torch.Generator().manual_seed(3)
    H, W = 4, 6
    vis = torch.randn((H * W, 16), generator=g) * 0.05
    hw = torch.tensor([[r, c] for r in range(H) for c in range(W)])
    pruner = VisionTokenPruner(keep_ratio=0.30, temporal_weight=0.0,
                               sink_alpha=0.0, coverage_block=2)
    idx = pruner.keep_indices(vis, hw=hw)
    kept = set(idx.tolist())
    assert len(kept) == keep_count(H * W, 0.30)
    scores = combined_scores(vis, None, 0.0)
    for br in range(0, H, 2):
        for bc in range(0, W, 2):
            block = [r * W + c for r in range(br, br + 2)
                     for c in range(bc, bc + 2)]
            best = max(block, key=lambda t: float(scores[t]))
            assert best in kept, f"block ({br},{bc}) best token {best} pruned"
    assert idx.tolist() == sorted(idx.tolist())  # ascending spatial order


def test_coverage_off_by_default():
    pruner = VisionTokenPruner(keep_ratio=0.5)
    assert pruner.coverage_block == 0


def test_env_defaults(monkeypatch=None):
    for k in ("VISION_PRUNE_KEEP_RATIO", "VISION_PRUNE_TEMPORAL_WEIGHT",
              "VISION_PRUNE_SINK_ALPHA"):
        os.environ.pop(k, None)
    p = VisionTokenPruner.from_env()
    assert p.keep_ratio == 1.0 and p.temporal_weight == 0.35 and p.sink_alpha == 0.15
    os.environ["VISION_PRUNE_KEEP_RATIO"] = "0.5"
    try:
        p2 = VisionTokenPruner.from_env()
        assert p2.enabled and p2.keep_ratio == 0.5
    finally:
        os.environ.pop("VISION_PRUNE_KEEP_RATIO", None)
