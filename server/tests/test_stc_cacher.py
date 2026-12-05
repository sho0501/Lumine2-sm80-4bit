"""Unit tests for STC-Cacher (temporal ViT patch caching).

Uses a toy row-wise ``run_blocks``: each block scales/shifts rows and adds
the row's RoPE cos sum, so a subset run must reproduce the full run's rows
exactly for the active patches -- this is what makes the position
consistency test meaningful without a GPU or flash-attention.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from sash.kernels.stc_cacher import STCCacher, stc_cacher_enabled


def _run_blocks(x, a, b, cos, sin, resume_h=None, emit_h=False):
    out = x.clone()
    for i in range(a, b):
        out = out * 1.05 + 0.01 * i + cos.sum(dim=1, keepdim=True) * 0.001
    if emit_h:
        # Toy h-state: the exact float residual, so a resume must reproduce
        # the full run bit-for-bit (the toy has no LN/FP8 boundary).
        return out, (out.clone(), None)
    return out


def _rope(n, d=8):
    g = torch.Generator().manual_seed(0)
    return torch.randn((n, d), generator=g), torch.randn((n, d), generator=g)


def _cacher(**kw):
    kw.setdefault("split_layer", 1)
    kw.setdefault("active_ratio", 0.5)
    kw.setdefault("static_thresh", 0.002)
    kw.setdefault("refresh_every", 15)
    return STCCacher(**kw)


def test_first_call_is_full_and_matches_direct():
    torch.manual_seed(0)
    x = torch.randn((16, 8))
    cos, sin = _rope(16)
    c = _cacher()
    out = c.run(x, 4, _run_blocks, cos, sin)
    assert c.last_info["mode"] == "full"
    assert torch.equal(out, _run_blocks(x, 0, 4, cos, sin))


def test_static_frame_fully_reused():
    torch.manual_seed(0)
    x = torch.randn((16, 8))
    cos, sin = _rope(16)
    c = _cacher()
    out1 = c.run(x, 4, _run_blocks, cos, sin)
    out2 = c.run(x.clone(), 4, _run_blocks, cos, sin)
    assert c.last_info["mode"] == "static"
    assert c.last_info["active"] == 0
    assert torch.equal(out1, out2)  # bit-identical reuse


def test_partial_change_position_consistency():
    torch.manual_seed(0)
    x = torch.randn((16, 8))
    cos, sin = _rope(16)
    c = _cacher()
    out1 = c.run(x, 4, _run_blocks, cos, sin)
    x2 = x.clone()
    x2[3] += 5.0   # one strongly changed patch
    x2[9] -= 5.0
    out2 = c.run(x2, 4, _run_blocks, cos, sin)
    assert c.last_info["mode"] == "partial"
    full2 = _run_blocks(x2, 0, 4, cos, sin)
    # Changed patches were recomputed: their rows match the full run.
    assert torch.allclose(out2[3], full2[3])
    assert torch.allclose(out2[9], full2[9])
    # At least the unchanged majority rows are the cached previous output.
    reused = sum(1 for i in range(16) if torch.equal(out2[i], out1[i]))
    assert reused >= 16 - c.last_info["active"]


def test_refresh_every_forces_full():
    torch.manual_seed(0)
    x = torch.randn((16, 8))
    cos, sin = _rope(16)
    c = _cacher(refresh_every=2)
    c.run(x, 4, _run_blocks, cos, sin)
    assert c.last_info["mode"] == "full"
    c.run(x, 4, _run_blocks, cos, sin)
    assert c.last_info["mode"] == "static"
    c.run(x, 4, _run_blocks, cos, sin)  # 2 frames since full -> refresh
    assert c.last_info["mode"] == "full"


def test_reset_and_shape_change_force_full():
    torch.manual_seed(0)
    x = torch.randn((16, 8))
    cos, sin = _rope(16)
    c = _cacher()
    c.run(x, 4, _run_blocks, cos, sin)
    c.reset()
    c.run(x, 4, _run_blocks, cos, sin)
    assert c.last_info["mode"] == "full"
    x_big = torch.randn((24, 8))
    cos_big, sin_big = _rope(24)
    c.run(x_big, 4, _run_blocks, cos_big, sin_big)
    assert c.last_info["mode"] == "full"  # resolution change


def test_disabled_by_default(monkeypatch=None):
    # No env set in the test environment: the cacher must be OFF so the
    # existing ViT CUDA-graph path stays bit-identical.
    if "STC_CACHER_ENABLE" not in os.environ:
        assert stc_cacher_enabled() is False


def test_env_defaults():
    c = STCCacher()
    assert c.split_layer >= 0 and 0.0 < c.active_ratio <= 1.0
    assert c.refresh_every >= 1
