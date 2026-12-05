"""Unit, bit-exactness, VRAM scratch, and CUDA parity tests for streaming 1-layer FP8 prefill."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from unittest import mock

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from sash.kernels import w4a16_marlin as w4m
from sash.kernels import w4a16_stream_fp8 as stream_fp8


def _fake_repack_dll(qweight_kn: torch.Tensor, size_k: int, size_n: int) -> torch.Tensor:
    """Vectorized Python port of ``marlin_c_api.cu::repack_gptq_int4_kernel`` (16x16 tiles)."""
    k_tiles = size_k // 16
    n_tiles = size_n // 16
    lanes = torch.arange(32, dtype=torch.int64, device=qweight_kn.device)
    group_id = lanes >> 2
    t = lanes & 3

    kt = torch.arange(k_tiles, dtype=torch.int64, device=qweight_kn.device)[:, None, None]
    nt = torch.arange(n_tiles, dtype=torch.int64, device=qweight_kn.device)[None, :, None]
    ln = lanes[None, None, :]

    k_base = kt * 16
    col0 = nt * 16 + group_id[None, None, :]
    col1 = col0 + 8
    k0_e = k_base + t[None, None, :] * 2
    k0_o = k0_e + 1
    k1_e = k0_e + 8
    k1_o = k1_e + 1

    def _ext(k_idx: torch.Tensor, c_idx: torch.Tensor) -> torch.Tensor:
        return (qweight_kn[k_idx // 8, c_idx].to(torch.int64) >> ((k_idx & 7) * 4)) & 0xF

    packed = (
        (_ext(k0_e, col0) << 0)
        | (_ext(k1_e, col0) << 4)
        | (_ext(k0_e, col1) << 8)
        | (_ext(k1_e, col1) << 12)
        | (_ext(k0_o, col0) << 16)
        | (_ext(k1_o, col0) << 20)
        | (_ext(k0_o, col1) << 24)
        | (_ext(k1_o, col1) << 28)
    )
    out = packed.reshape(k_tiles, n_tiles * 32).contiguous()
    return (out & 0xFFFFFFFF).to(torch.int32)


def _vllm_marlin_perm_4bit() -> torch.Tensor:
    perm: list[int] = []
    for i in range(32):
        perm1: list[int] = []
        col = i // 4
        for block in (0, 1):
            for row in (
                2 * (i % 4),
                2 * (i % 4) + 1,
                2 * (i % 4 + 4),
                2 * (i % 4 + 4) + 1,
            ):
                perm1.append(16 * row + col + 8 * block)
        for j in range(4):
            perm.extend([p + 256 * j for p in perm1])
    p_tensor = torch.tensor(perm, dtype=torch.int64)
    interleave = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], dtype=torch.int64)
    return p_tensor.reshape(-1, 8)[:, interleave].reshape(-1)


_VLLM_PERM_4BIT = _vllm_marlin_perm_4bit()


def _fake_repack_vllm(qweight_kn: torch.Tensor, size_k: int, size_n: int) -> torch.Tensor:
    """vLLM ``marlin_permute_weights`` 4-bit reference pack (16x64 tiles -> [K//16, 2*N] int32)."""
    shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=qweight_kn.device)[:, None]
    unpacked_kn = ((qweight_kn.to(torch.int64).unsqueeze(1) >> shifts) & 0xF).reshape(size_k, size_n)
    tiles = unpacked_kn.reshape(size_k // 16, 16, size_n // 64, 4, 16)
    tiles = tiles.permute(0, 2, 3, 1, 4).reshape(size_k // 16, size_n // 64, 1024)
    gathered = tiles[:, :, _VLLM_PERM_4BIT.to(qweight_kn.device)].reshape(size_k // 16, size_n // 64, 128, 8)
    packed = torch.zeros((size_k // 16, size_n // 64, 128), dtype=torch.int64, device=qweight_kn.device)
    for i in range(8):
        packed |= (gathered[:, :, :, i] & 0xF) << (4 * i)
    out = packed.reshape(size_k // 16, size_n * 2).contiguous()
    return (out & 0xFFFFFFFF).to(torch.int32)


class StreamingFP8Tests(unittest.TestCase):
    def test_resolve_w4a16_prefill_fp8_mode(self):
        env = {"W4A16_PREFILL_FP8": "auto"}
        self.assertEqual(
            w4m.resolve_w4a16_prefill_fp8_mode(total_vram_bytes=12 * 1024**3, supports_fp8=True, environ=env),
            "streaming",
        )
        self.assertEqual(
            w4m.resolve_w4a16_prefill_fp8_mode(total_vram_bytes=24 * 1024**3, supports_fp8=True, environ=env),
            "resident",
        )
        self.assertEqual(
            w4m.resolve_w4a16_prefill_fp8_mode(total_vram_bytes=12 * 1024**3, supports_fp8=False, environ=env),
            "off",
        )
        self.assertEqual(
            w4m.resolve_w4a16_prefill_fp8_mode("streaming", total_vram_bytes=24 * 1024**3, supports_fp8=True),
            "streaming",
        )
        self.assertEqual(
            w4m.resolve_w4a16_prefill_fp8_mode("0", total_vram_bytes=24 * 1024**3, supports_fp8=True),
            "off",
        )
        self.assertEqual(
            w4m.resolve_w4a16_prefill_fp8_mode("1", total_vram_bytes=12 * 1024**3, supports_fp8=True),
            "resident",
        )
        with self.assertRaises(ValueError):
            w4m.resolve_w4a16_prefill_fp8_mode("bogus", supports_fp8=True)
        # Preserve bool helper semantics for 16 GB auto.
        self.assertFalse(
            w4m.resolve_w4a16_prefill_fp8(total_vram_bytes=16 * 1024**3, supports_fp8=True, environ=env)
        )

    def test_inverse_map_and_unit_scale_unpack_for_dll_and_vllm(self):
        torch.manual_seed(7)
        n, k, gs = 192, 256, 128
        vals_nk = torch.randint(0, 16, (n, k), dtype=torch.int32)
        w_packed = stream_fp8.pack_nk_int4(vals_nk)
        q_gptq = w4m._nk_to_gptq_qweight(w_packed)
        scales_kn = torch.ones((k // gs, n), dtype=torch.bfloat16)
        inv_scale = torch.tensor([1.0], dtype=torch.float32)

        for name, repack_fn in (("dll", _fake_repack_dll), ("vllm", _fake_repack_vllm)):
            with self.subTest(layout=name):
                inv_map = stream_fp8.build_marlin_inverse_map(repack_fn, "cpu")
                self.assertIsNotNone(inv_map)
                self.assertEqual(tuple(inv_map.shape), (stream_fp8.PROBE_N, stream_fp8.PROBE_K))
                marlin_w = repack_fn(q_gptq, k, n)
                got_fp8 = stream_fp8.marlin_int4_to_fp8_reference(
                    marlin_w, inv_map, scales_kn, inv_scale, n, k, gs
                )
                self.assertTrue(torch.equal(got_fp8.float(), (vals_nk - 8).float()))

    def test_bit_exact_with_random_scales_vs_fp8_quant_w_tensor_1d(self):
        torch.manual_seed(19)
        n, k, gs = 192, 256, 128
        vals_nk = torch.randint(0, 16, (n, k), dtype=torch.int32)
        w_packed = stream_fp8.pack_nk_int4(vals_nk)
        scales_nk = (torch.randn(n, k // gs) * 0.05).to(torch.bfloat16)
        scales_kn = scales_nk.t().contiguous()

        w_bf16 = w4m.unpack_int4_nk_to_bf16(w_packed, scales_nk, group_size=gs, zero_point=8)
        ref_fp8, _ = w4m.fp8_quant_w_tensor_1d(w_bf16)
        amax = w_bf16.detach().float().abs().max().clamp(min=1e-12)
        inv_scale = (448.0 / amax).to(torch.float32).reshape(1)

        q_gptq = w4m._nk_to_gptq_qweight(w_packed)
        for name, repack_fn in (("dll", _fake_repack_dll), ("vllm", _fake_repack_vllm)):
            with self.subTest(layout=name):
                inv_map = stream_fp8.build_marlin_inverse_map(repack_fn, "cpu")
                marlin_w = repack_fn(q_gptq, k, n)
                got_fp8 = stream_fp8.marlin_int4_to_fp8_reference(
                    marlin_w, inv_map, scales_kn, inv_scale, n, k, gs
                )
                self.assertTrue(torch.equal(got_fp8.view(torch.uint8), ref_fp8.view(torch.uint8)))

    def test_numerical_accuracy_vs_bf16_prefill_emulation(self):
        torch.manual_seed(11)
        m, k, n, gs = 300, 256, 192, 128
        vals_nk = torch.randint(0, 16, (n, k), dtype=torch.int32)
        w_packed = stream_fp8.pack_nk_int4(vals_nk)
        scales_nk = (torch.rand(n, k // gs) * 0.03 + 0.01).to(torch.bfloat16)
        w_bf16 = w4m.unpack_int4_nk_to_bf16(w_packed, scales_nk, group_size=gs, zero_point=8)

        inv_map = stream_fp8.build_marlin_inverse_map(_fake_repack_dll, "cpu")
        marlin_w = _fake_repack_dll(w4m._nk_to_gptq_qweight(w_packed), k, n)
        amax = w_bf16.detach().float().abs().max().clamp(min=1e-12)
        inv_scale = (448.0 / amax).to(torch.float32).reshape(1)
        w_scale = (amax / 448.0).to(torch.float32).reshape(1)
        w_fp8 = stream_fp8.marlin_int4_to_fp8_reference(
            marlin_w, inv_map, scales_nk.t().contiguous(), inv_scale, n, k, gs
        )

        x = (torch.randn(m, k) * 0.5).to(torch.bfloat16)
        x_fp8, sa = w4m._fp8_quant_tensor_pad16(x)
        out_fp8 = ((x_fp8.float() * sa) @ (w_fp8.float() * w_scale).t())[:m]
        ref = x.float() @ w_bf16.float().t()

        diff = (out_fp8 - ref).abs()
        rel_max = (diff.max() / ref.abs().max()).item()
        rel_mean = (diff.mean() / ref.abs().mean()).item()
        cos_sim = F.cosine_similarity(out_fp8.reshape(-1), ref.reshape(-1), dim=0).item()
        print(f"[stream_fp8 parity] rel_max={rel_max:.4f}, rel_mean={rel_mean:.4f}, cos={cos_sim:.6f}")
        self.assertLess(rel_max, 0.08)
        self.assertLess(rel_mean, 0.05)
        self.assertGreater(cos_sim, 0.998)

    def test_shared_scratch_does_not_scale_with_layers(self):
        stream_fp8._SCRATCH.clear()
        shapes = [(384, 256), (256, 384), (768, 256)]
        for _layer in range(32):
            for n, k in shapes:
                stream_fp8.reserve_stream_scratch("cpu", n * k)
        expected_max = max(n * k for n, k in shapes)
        self.assertEqual(stream_fp8.stream_scratch_bytes("cpu"), expected_max)
        v = stream_fp8.get_stream_scratch("cpu", 384, 256)
        self.assertEqual(tuple(v.shape), (384, 256))
        self.assertEqual(v.dtype, torch.float8_e4m3fn)
        stream_fp8._SCRATCH.clear()

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9),
        "Requires SM89+ CUDA GPU",
    )
    def test_cuda_streaming_marlin_linear_parity_and_vram(self):
        torch.manual_seed(99)
        dev = torch.device("cuda")
        n, k, gs = 512, 1024, 128
        vals_nk = torch.randint(0, 16, (n, k), dtype=torch.int32, device=dev)
        w_packed = stream_fp8.pack_nk_int4(vals_nk)
        scales_nk = (torch.randn(n, k // gs, device=dev) * 0.03).to(torch.bfloat16)

        torch.cuda.synchronize()
        baseline_bytes = torch.cuda.memory_allocated(dev)
        try:
            lin = w4m.W4A16MarlinLinear(
                w_packed, scales_nk, group_size=gs, backend="marlin", prefill_fp8="streaming"
            )
        except RuntimeError as exc:
            self.skipTest(f"Marlin backend unavailable: {exc}")
        torch.cuda.synchronize()
        after_bytes = torch.cuda.memory_allocated(dev)

        self.assertIsNotNone(lin._stream_fp8)
        marlin_bytes = lin._marlin_w.numel() * lin._marlin_w.element_size()
        scale_bytes = lin._marlin_s.numel() * lin._marlin_s.element_size()
        scratch_bytes = n * k
        self.assertLessEqual(after_bytes - baseline_bytes, marlin_bytes + scale_bytes + scratch_bytes + 4 * 1024 * 1024)

        got_cuda = lin._stream_fp8.materialize()
        ref_cuda = stream_fp8.marlin_int4_to_fp8_reference(
            lin._marlin_w,
            lin._stream_fp8.map_nk,
            lin._stream_fp8.scales_kn,
            lin._stream_fp8.inv_scale,
            n,
            k,
            gs,
        )
        self.assertTrue(torch.equal(got_cuda.view(torch.uint8), ref_cuda.view(torch.uint8)))

        x = (torch.randn(512, k, device=dev) * 0.4).to(torch.bfloat16)
        with torch.no_grad():
            out = lin(x)
            w_bf16 = w4m.unpack_int4_nk_to_bf16(w_packed, scales_nk, group_size=gs, zero_point=8)
            ref = F.linear(x, w_bf16)
        rel_max = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
        self.assertLess(rel_max, 0.08)


if __name__ == "__main__":
    unittest.main()
