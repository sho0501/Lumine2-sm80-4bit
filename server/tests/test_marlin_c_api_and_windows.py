"""Unit & CUDA parity/graph tests for C-ABI Marlin DLL loader and Windows server compatibility."""
from __future__ import annotations

import ctypes
import importlib
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from sash.kernels import marlin_c_loader as mcl
from sash.kernels import sm120_fmha
from sash.kernels import w4a16_marlin as w4m
from sash.kernels.conv1d_fallback import causal_conv1d_fn_fallback
from sash.kernels.marlin_csrc import build_marlin

with mock.patch.dict(os.environ, {"ATTENTION_BACKEND": "sdpa"}):
    from sash.kernels import attention_backend as ab


def _pack_sym_int4_nk(q_signed: torch.Tensor) -> torch.Tensor:
    n, k = q_signed.shape
    u = (q_signed.to(torch.int32) + 8).clamp(0, 15).reshape(n, k // 8, 8)
    packed = torch.zeros((n, k // 8), dtype=torch.int32)
    for i in range(8):
        packed |= (u[:, :, i] & 0xF) << (4 * i)
    return packed


class MarlinCLoaderTests(unittest.TestCase):
    def test_configure_windows_dll_dirs_adds_torch_lib_and_dll_dir(self):
        added_calls: list[str] = []

        def fake_add_dir(path: str):
            added_calls.append(path)
            return object()

        with tempfile.TemporaryDirectory() as td:
            fake_torch_file = Path(td) / "torch" / "__init__.py"
            fake_torch_lib = Path(td) / "torch" / "lib"
            fake_dll = Path(td) / "prebuilt" / "lumine2_marlin_win64.dll"
            fake_torch_lib.mkdir(parents=True)
            fake_dll.parent.mkdir(parents=True)
            fake_torch_file.write_text("", encoding="utf-8")
            fake_dll.write_bytes(b"")

            with mock.patch.object(mcl.sys, "platform", "win32"), \
                 mock.patch.object(mcl.torch, "__file__", str(fake_torch_file)), \
                 mock.patch.object(mcl.os, "add_dll_directory", side_effect=fake_add_dir, create=True), \
                 mock.patch.object(mcl, "_REGISTERED_DLL_DIRS", set()), \
                 mock.patch.object(mcl, "_DLL_DIR_HANDLES", []):
                added = mcl.configure_windows_dll_dirs(fake_dll)

        self.assertEqual(len(added), 2)
        self.assertEqual(Path(added_calls[0]), fake_torch_lib.resolve())
        self.assertEqual(Path(added_calls[1]), fake_dll.parent.resolve())

    def test_marlin_cdll_marshals_ptrs_stream_and_priority_prefers_dll(self):
        calls: list[tuple[str, tuple]] = []

        class _FakeCFunc:
            def __init__(self, name, fn):
                self.name = name
                self.fn = fn
                self.argtypes = None
                self.restype = None

            def __call__(self, *args):
                calls.append((self.name, args))
                return self.fn(*args)

        class _FakeCDLL:
            def __init__(self):
                self.marlin_c_api_version = _FakeCFunc("marlin_c_api_version", lambda: 1)
                self.marlin_last_error_string = _FakeCFunc("marlin_last_error_string", lambda rc: b"err")
                self.marlin_recommended_workspace_bytes = _FakeCFunc(
                    "marlin_recommended_workspace_bytes", lambda m, n, k: 8192
                )
                self.marlin_repack_gptq_int4 = _FakeCFunc(
                    "marlin_repack_gptq_int4", lambda qw, out, k, n, st: 0
                )
                self.marlin_w4a16_gemm = _FakeCFunc(
                    "marlin_w4a16_gemm", lambda a, b, c, s, ws, m, n, k, gs, dt, st: 0
                )

        dll = mcl.MarlinCDLL("fake.dll", lib=_FakeCDLL())
        qw = torch.zeros((16, 64), dtype=torch.int32)
        out_m = dll.repack_gptq_int4(qw, 128, 64)
        self.assertEqual(tuple(out_m.shape), (8, 128))
        repack_call = [args for name, args in calls if name == "marlin_repack_gptq_int4"][0]
        self.assertEqual(repack_call[0].value, qw.data_ptr())
        self.assertEqual(repack_call[1].value, out_m.data_ptr())
        self.assertEqual((repack_call[2], repack_call[3]), (128, 64))

        a = torch.zeros((4, 128), dtype=torch.bfloat16)
        s = torch.ones((1, 64), dtype=torch.bfloat16)
        ws = torch.zeros(2048, dtype=torch.int32)
        c = dll.gemm(a, out_m, s, ws, 4, 64, 128, 128)
        self.assertEqual(tuple(c.shape), (4, 64))
        gemm_call = [args for name, args in calls if name == "marlin_w4a16_gemm"][0]
        self.assertEqual(gemm_call[0].value, a.data_ptr())
        self.assertEqual(gemm_call[1].value, out_m.data_ptr())
        self.assertEqual(gemm_call[2].value, c.data_ptr())
        self.assertEqual(gemm_call[3].value, s.data_ptr())
        self.assertEqual(gemm_call[4].value, ws.data_ptr())
        self.assertEqual((gemm_call[5], gemm_call[6], gemm_call[7], gemm_call[8], gemm_call[9]),
                         (4, 64, 128, 128, mcl.DTYPE_FLAG_BF16))

        # Priority order check: marlin_dll wins ahead of sgl_kernel / vllm
        w4m._probe_external_marlin.cache_clear()
        try:
            with mock.patch("sash.kernels.marlin_c_loader.load_marlin_library", return_value=dll):
                kind, ops = w4m._probe_external_marlin()
            self.assertEqual(kind, "marlin_dll")
            self.assertIs(ops, dll)
        finally:
            w4m._probe_external_marlin.cache_clear()

    @unittest.skipUnless(
        torch.cuda.is_available() and mcl.load_marlin_library() is not None,
        "Requires CUDA GPU and compiled Marlin C-ABI shared library",
    )
    def test_cuda_marlin_dll_parity_and_cuda_graph(self):
        dll = mcl.load_marlin_library()
        assert dll is not None
        torch.manual_seed(123)
        device = torch.device("cuda")
        for m_val, n_val, k_val, gs in ((1, 128, 256, 128), (4, 256, 512, 128), (72, 128, 256, 64)):
            q_signed = torch.randint(-8, 8, (n_val, k_val), dtype=torch.int32)
            wp = _pack_sym_int4_nk(q_signed).to(device)
            ws = (torch.randn((n_val, k_val // gs), dtype=torch.bfloat16) * 0.05).to(device)
            x = (torch.randn((m_val, k_val), dtype=torch.bfloat16) * 0.2).to(device)

            layer = w4m.W4A16MarlinLinear(wp, ws, group_size=gs, backend="marlin", prefill_fp8=False)
            self.assertEqual(layer._marlin_kind, "marlin_dll")
            y_dll = layer(x)
            w_ref = w4m.unpack_int4_nk_to_bf16(wp, ws, group_size=gs)
            y_ref = F.linear(x, w_ref)
            cos = F.cosine_similarity(y_dll.float().flatten(), y_ref.float().flatten(), dim=0).item()
            self.assertGreater(cos, 0.999)

        # Verify CUDA Graph capture & multiple deterministic replays (decode split-K & workspace reset)
        wp = _pack_sym_int4_nk(torch.randint(-8, 8, (128, 256), dtype=torch.int32)).to(device)
        ws = (torch.randn((128, 2), dtype=torch.bfloat16) * 0.05).to(device)
        layer = w4m.W4A16MarlinLinear(wp, ws, group_size=128, backend="marlin", prefill_fp8=False)
        static_x = torch.randn((1, 256), dtype=torch.bfloat16, device=device)
        static_out = torch.empty((1, 128), dtype=torch.bfloat16, device=device)
        # Warmup outside capture
        _ = dll.gemm(static_x, layer._marlin_w, layer._marlin_s, layer._marlin_ws, 1, 128, 256, 128, out=static_out)
        torch.cuda.synchronize()
        ref = static_out.clone()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dll.gemm(static_x, layer._marlin_w, layer._marlin_s, layer._marlin_ws, 1, 128, 256, 128, out=static_out)
        for _ in range(3):
            static_out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            self.assertEqual((static_out - ref).abs().max().item(), 0.0)


class WindowsCompatTests(unittest.TestCase):
    def test_sdpa_attention_parity_with_gqa_and_kvcache(self):
        torch.manual_seed(11)
        bsz, q_len, hq, hkv, d = 2, 5, 8, 2, 16
        q = torch.randn(bsz, q_len, hq, d, dtype=torch.float32)
        k = torch.randn(bsz, q_len, hkv, d, dtype=torch.float32)
        v = torch.randn(bsz, q_len, hkv, d, dtype=torch.float32)

        # 1. Non-causal flash_attn_func parity
        out_noncausal = ab.sdpa_flash_attn_func(q, k, v, causal=False)
        k_rep = k.repeat_interleave(hq // hkv, dim=2).transpose(1, 2)
        v_rep = v.repeat_interleave(hq // hkv, dim=2).transpose(1, 2)
        q_t = q.transpose(1, 2)
        scores = torch.matmul(q_t, k_rep.transpose(-1, -2)) * (d ** -0.5)
        ref_noncausal = torch.matmul(torch.softmax(scores, dim=-1), v_rep).transpose(1, 2)
        self.assertLess((out_noncausal - ref_noncausal).abs().max().item(), 1e-5)

        # 2. Causal flash_attn_with_kvcache bottom-right parity with non-zero cache prefix
        max_kv = 16
        k_cache = torch.zeros(bsz, max_kv, hkv, d, dtype=torch.float32)
        v_cache = torch.zeros(bsz, max_kv, hkv, d, dtype=torch.float32)
        k_prefix = torch.randn(bsz, 4, hkv, d, dtype=torch.float32)
        v_prefix = torch.randn(bsz, 4, hkv, d, dtype=torch.float32)
        k_cache[:, :4].copy_(k_prefix)
        v_cache[:, :4].copy_(v_prefix)
        seqlens = torch.tensor([4, 3], dtype=torch.int32)
        out_kv = ab.sdpa_flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k, v=v, cache_seqlens=seqlens, causal=True
        )
        # Verify per-batch element against explicit bottom-right causal attention
        for b, prefix_len in enumerate((4, 3)):
            k_full = torch.cat([k_prefix[b, :prefix_len], k[b]], dim=0).repeat_interleave(hq // hkv, dim=1)
            v_full = torch.cat([v_prefix[b, :prefix_len], v[b]], dim=0).repeat_interleave(hq // hkv, dim=1)
            kv_len = prefix_len + q_len
            sc = torch.matmul(q[b].transpose(0, 1), k_full.transpose(0, 1).transpose(-1, -2)) * (d ** -0.5)
            r_idx = torch.arange(q_len).unsqueeze(1)
            c_idx = torch.arange(kv_len).unsqueeze(0)
            sc = sc.masked_fill(c_idx > (r_idx + (kv_len - q_len)), float("-inf"))
            ref_b = torch.matmul(torch.softmax(sc, dim=-1), v_full.transpose(0, 1)).transpose(0, 1)
            self.assertLess((out_kv[b] - ref_b).abs().max().item(), 1e-5)

    def test_causal_conv1d_fallback_parity(self):
        torch.manual_seed(17)
        bsz, ch, seq, width = 2, 6, 7, 4
        x = torch.randn(bsz, ch, seq, dtype=torch.float32)
        w = torch.randn(ch, width, dtype=torch.float32)
        bias = torch.randn(ch, dtype=torch.float32)
        init = torch.randn(bsz, ch, width - 1, dtype=torch.float32)

        actual = causal_conv1d_fn_fallback(x, w, bias=bias, activation="silu", initial_states=init)
        x_hist = torch.cat([init, x], dim=-1)
        expected = torch.zeros_like(x)
        for t in range(seq):
            win = x_hist[:, :, t : t + width]
            expected[:, :, t] = (win * w.unsqueeze(0)).sum(dim=-1) + bias.unsqueeze(0)
        expected = F.silu(expected)
        self.assertLess((actual - expected).abs().max().item(), 1e-5)

    def test_exclusive_file_lock_and_build_flags_cross_platform(self):
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "test.lock"
            with sm120_fmha._exclusive_file_lock(lock_path):
                self.assertTrue(lock_path.exists())

        flags_128 = build_marlin.build_gencode_flags(["80", "86", "89", "120"], (12, 8))
        self.assertIn("arch=compute_80,code=sm_80", flags_128)
        self.assertIn("arch=compute_89,code=sm_89", flags_128)
        self.assertIn("arch=compute_120,code=sm_120", flags_128)
        flags_124 = build_marlin.build_gencode_flags(["80", "86", "89", "120"], (12, 4))
        self.assertNotIn("arch=compute_120,code=sm_120", flags_124)

    def test_github_workflow_exists_and_builds_marlin_win64(self):
        wf = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "build-marlin-windows.yml"
        self.assertTrue(wf.is_file())
        text = wf.read_text(encoding="utf-8")
        self.assertIn("windows-latest", text)
        self.assertIn("lumine2_marlin_win64.dll", text)
        self.assertIn("dumpbin /exports", text)
        self.assertIn("build_marlin.py", text)


if __name__ == "__main__":
    unittest.main()
