"""Unit & CUDA parity/graph tests for C-ABI Marlin DLL loader and Windows server compatibility."""
from __future__ import annotations

import ast
import ctypes
import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from sash import model_resolve
from sash.kernels import marlin_c_loader as mcl
from sash.kernels import sm120_fmha
from sash.kernels import w4a16_marlin as w4m
from sash.kernels.conv1d_fallback import causal_conv1d_fn_fallback
from sash.kernels import fp8_fallback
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
        self.assertIn("windows-2022", text)
        self.assertIn("lumine2_marlin_win64.dll", text)
        self.assertIn("dumpbin /exports", text)
        self.assertIn("build_marlin.py", text)

    def test_sdpa_kvcache_no_sync_avoids_host_copy_and_matches_reference(self):
        torch.manual_seed(23)
        bsz, q_len, hq, hkv, d, max_kv = 2, 4, 8, 2, 16, 16
        q = torch.randn(bsz, q_len, hq, d, dtype=torch.float32)
        k_new = torch.randn(bsz, q_len, hkv, d, dtype=torch.float32)
        v_new = torch.randn(bsz, q_len, hkv, d, dtype=torch.float32)
        k_cache = torch.zeros(bsz, max_kv, hkv, d, dtype=torch.float32)
        v_cache = torch.zeros(bsz, max_kv, hkv, d, dtype=torch.float32)
        k_prefix = torch.randn(bsz, 5, hkv, d, dtype=torch.float32)
        v_prefix = torch.randn(bsz, 5, hkv, d, dtype=torch.float32)
        k_cache[:, :5].copy_(k_prefix)
        v_cache[:, :5].copy_(v_prefix)

        k_cache_ref = k_cache.clone()
        v_cache_ref = v_cache.clone()
        seqlens = torch.tensor([5, 3], dtype=torch.int32)

        with mock.patch.object(torch.Tensor, "tolist", side_effect=AssertionError("tolist forbidden!")), \
             mock.patch.object(torch.Tensor, "item", side_effect=AssertionError("item forbidden!")):
            out_nosync = ab._sdpa_kvcache_no_sync(
                q, k_cache, v_cache, seqlens, k=k_new, v=v_new, softmax_scale=d ** -0.5, causal=True
            )
        out_ref = ab.sdpa_flash_attn_with_kvcache(
            q, k_cache_ref, v_cache_ref, k=k_new, v=v_new, cache_seqlens=seqlens, causal=True
        )
        self.assertLess((out_nosync - out_ref).abs().max().item(), 1e-5)
        self.assertLess((k_cache[:, :9] - k_cache_ref[:, :9]).abs().max().item(), 1e-6)
        self.assertLess((v_cache[:, :9] - v_cache_ref[:, :9]).abs().max().item(), 1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_sdpa_kvcache_cuda_graph_capture_and_dynamic_seqlens_replay(self):
        torch.manual_seed(31)
        device = torch.device("cuda")
        bsz, max_kv, hq, hkv, d = 1, 64, 16, 4, 256
        k_cache = torch.zeros(bsz, max_kv, hkv, d, dtype=torch.bfloat16, device=device)
        v_cache = torch.zeros(bsz, max_kv, hkv, d, dtype=torch.bfloat16, device=device)
        k_init = torch.randn(bsz, 4, hkv, d, dtype=torch.bfloat16, device=device)
        v_init = torch.randn(bsz, 4, hkv, d, dtype=torch.bfloat16, device=device)
        k_cache[:, :4].copy_(k_init)
        v_cache[:, :4].copy_(v_init)

        static_q = torch.randn(bsz, 2, hq, d, dtype=torch.bfloat16, device=device)
        static_k = torch.randn(bsz, 2, hkv, d, dtype=torch.bfloat16, device=device)
        static_v = torch.randn(bsz, 2, hkv, d, dtype=torch.bfloat16, device=device)
        static_seq = torch.tensor([4], dtype=torch.int32, device=device)

        # Warmup outside graph
        _ = ab.sdpa_flash_attn_with_kvcache(
            static_q, k_cache, v_cache, k=static_k, v=static_v, cache_seqlens=static_seq, causal=True
        )
        torch.cuda.synchronize()
        k_cache[:, :4].copy_(k_init)
        v_cache[:, :4].copy_(v_init)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = ab.sdpa_flash_attn_with_kvcache(
                static_q, k_cache, v_cache, k=static_k, v=static_v, cache_seqlens=static_seq, causal=True
            )

        for cur_seq in (4, 6, 8):
            k_step = torch.randn_like(static_k)
            v_step = torch.randn_like(static_v)
            q_step = torch.randn_like(static_q)
            static_seq.fill_(cur_seq)
            static_k.copy_(k_step)
            static_v.copy_(v_step)
            static_q.copy_(q_step)
            graph.replay()
            torch.cuda.synchronize()

            # Explicit float32 reference over [0 .. cur_seq + 2)
            k_full = k_cache[0, : cur_seq + 2].float().repeat_interleave(hq // hkv, dim=1)
            v_full = v_cache[0, : cur_seq + 2].float().repeat_interleave(hq // hkv, dim=1)
            sc = torch.matmul(q_step[0].float().transpose(0, 1), k_full.transpose(0, 1).transpose(-1, -2)) * (d ** -0.5)
            r_idx = torch.arange(2, device=device).unsqueeze(1)
            c_idx = torch.arange(cur_seq + 2, device=device).unsqueeze(0)
            sc = sc.masked_fill(c_idx > (r_idx + cur_seq), float("-inf"))
            ref = torch.matmul(torch.softmax(sc, dim=-1), v_full.transpose(0, 1)).transpose(0, 1)
            self.assertLess((static_out[0].float() - ref).abs().max().item(), 2e-2)

    def test_server_help_succeeds_without_model_path(self):
        server_root = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env.pop("MODEL_PATH", None)
        proc = subprocess.run(
            [sys.executable, "-m", "sash.server", "--help"],
            cwd=server_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--model", proc.stdout)
        self.assertIn("--host", proc.stdout)

    def test_resolve_model_path_local_and_hf_repo(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(model_resolve.resolve_model_path(td), str(Path(td).resolve()))

            fake_hf = types.ModuleType("huggingface_hub")
            calls: list[str] = []

            def fake_snapshot_download(repo_id: str) -> str:
                calls.append(repo_id)
                return td

            fake_hf.snapshot_download = fake_snapshot_download
            env = dict(os.environ)
            env.pop("HF_HUB_DISABLE_XET", None)
            with mock.patch.dict(os.environ, env, clear=True), \
                 mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
                resolved = model_resolve.resolve_model_path("sho0501/Lumine2-EN-4bit-W4A16")
                self.assertEqual(os.environ.get("HF_HUB_DISABLE_XET"), "1")
            self.assertEqual(calls, ["sho0501/Lumine2-EN-4bit-W4A16"])
            self.assertEqual(resolved, str(Path(td).resolve()))

    def test_start_windows_bat_ascii_crlf_and_uv_flow(self):
        bat_path = Path(__file__).resolve().parents[1] / "start_windows.bat"
        self.assertTrue(bat_path.is_file())
        raw = bat_path.read_bytes()
        text = raw.decode("ascii")
        self.assertIn(b"\r\n", raw)
        self.assertEqual(raw.count(b"\n"), raw.count(b"\r\n"))
        self.assertIn("uv venv --python 3.11 --python-preference only-managed .venv", text)
        self.assertIn("uv sync", text)
        self.assertIn("HF_HUB_DISABLE_XET=1", text)
        self.assertIn("KV_CACHE_DTYPE=fp8", text)
        self.assertIn("MAX_LEN=16384", text)
        self.assertIn("EMBED_TOKENS_CPU=1", text)
        self.assertIn("curl.exe", text)
        self.assertIn("releases/latest/download/lumine2_marlin_win64.dll", text)
        self.assertIn("sho0501/Lumine2-EN-4bit-W4A16", text)
        self.assertIn("lumine2_marlin_win64.dll", text)

    def test_triton_jit_kernels_have_no_del_statements(self):
        kernels_dir = Path(__file__).resolve().parents[1] / "sash" / "kernels"
        offenders: list[tuple[str, str, int]] = []
        for py_path in sorted(kernels_dir.glob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and any(
                    "jit" in ast.dump(dec) for dec in node.decorator_list
                ):
                    for inner in ast.walk(node):
                        if isinstance(inner, ast.Delete):
                            offenders.append((py_path.name, node.name, inner.lineno))
        self.assertEqual(offenders, [])

    def test_probe_scaled_mm_capabilities(self):
        def fake_scaled_mm_win(a, b_t, *, scale_a, scale_b, out_dtype, use_fast_accum=True):
            if scale_a.numel() > 1 or scale_b.numel() > 1:
                raise RuntimeError("Rowwise scaling is not currently supported on your device")
            return torch.zeros((a.shape[0], b_t.shape[1]), dtype=out_dtype)

        with mock.patch.object(torch, "_scaled_mm", side_effect=fake_scaled_mm_win, create=True):
            self.assertEqual(
                fp8_fallback.probe_scaled_mm_capabilities("cpu", out_dtype=torch.bfloat16),
                (False, True),
            )

        with mock.patch.object(
            torch,
            "_scaled_mm",
            side_effect=lambda a, b_t, **kw: torch.zeros((a.shape[0], b_t.shape[1]), dtype=kw["out_dtype"]),
            create=True,
        ):
            self.assertEqual(
                fp8_fallback.probe_scaled_mm_capabilities("cpu", out_dtype=torch.bfloat16),
                (True, True),
            )

    def test_fp8_linear_rowwise_fallback_fast_and_bf16_paths(self):
        torch.manual_seed(42)
        for m in (1, 5, 16):
            k, n = 32, 48
            x = (torch.randn(m, k) * 0.5).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
            w = (torch.randn(n, k) * 0.5).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
            sa = torch.rand(m, 1, dtype=torch.float32) + 0.25
            sb = torch.rand(1, n, dtype=torch.float32) + 0.25
            ref = (x.float() * sa) @ (w.float() * sb.t()).t()

            seen_rows: list[int] = []

            def fake_mm_raw(x_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
                seen_rows.append(x_in.shape[0])
                self.assertEqual(x_in.shape[0] % 16, 0)
                return x_in.float() @ w_in.float().t()

            def fake_epilogue(raw: torch.Tensor, s_a: torch.Tensor, s_b: torch.Tensor, *, out_dtype: torch.dtype):
                return (raw * s_a.reshape(-1, 1) * s_b.reshape(1, -1)).to(out_dtype)

            out_fast = fp8_fallback.fp8_linear_rowwise_fallback(
                x, sa, w, sb, (1, m, n),
                out_dtype=torch.bfloat16,
                supports_unit_fp32=True,
                mm_raw_fn=fake_mm_raw,
                epilogue_fn=fake_epilogue,
                raw_ok=False,
            )
            self.assertEqual(out_fast.shape, (1, m, n))
            self.assertEqual(out_fast.dtype, torch.bfloat16)
            self.assertLess((out_fast.reshape(m, n).float() - ref).abs().max().item(), 0.2)

            raw_res = fp8_fallback.fp8_linear_rowwise_fallback(
                x, sa, w, sb, (1, m, n),
                out_dtype=torch.bfloat16,
                supports_unit_fp32=True,
                mm_raw_fn=fake_mm_raw,
                epilogue_fn=fake_epilogue,
                raw_ok=True,
            )
            self.assertIsInstance(raw_res, tuple)
            raw_t, out_sa, out_sb = raw_res
            self.assertEqual(raw_t.shape, (m, n))
            self.assertTrue(raw_t.is_contiguous())
            self.assertLess((raw_t * out_sa * out_sb - ref).abs().max().item(), 1e-4)

            out_bf16 = fp8_fallback.fp8_linear_rowwise_fallback(
                x, sa, w, sb, (1, m, n),
                out_dtype=torch.bfloat16,
                supports_unit_fp32=False,
                raw_ok=False,
            )
            self.assertEqual(out_bf16.shape, (1, m, n))
            self.assertLess((out_bf16.reshape(m, n).float() - ref).abs().max().item(), 0.25)

            self.assertEqual(seen_rows[-1], ((m + 15) // 16) * 16)

    def test_bidirectional_attention_into_and_sdpa_lower_right_parity(self):
        torch.manual_seed(55)
        n, h, d = 37, 4, 72
        q = torch.randn(n, h, d, dtype=torch.float32)
        k = torch.randn(n, h, d, dtype=torch.float32)
        v = torch.randn(n, h, d, dtype=torch.float32)
        out = torch.empty(n, h, d, dtype=torch.float32)

        with mock.patch.object(ab, "flash_attn_func", ab.sdpa_flash_attn_func):
            res = ab.bidirectional_attention_into(q, k, v, out)
        self.assertIs(res, out)

        qh = q.transpose(0, 1)
        kh = k.transpose(0, 1)
        vh = v.transpose(0, 1)
        ref_h = torch.matmul(torch.softmax(torch.matmul(qh, kh.transpose(-1, -2)) * (d ** -0.5), dim=-1), vh)
        ref = ref_h.transpose(0, 1)
        self.assertLess((out - ref).abs().max().item(), 1e-5)

        q_c = torch.randn(1, h, 5, d, dtype=torch.float32)
        k_c = torch.randn(1, h, 12, d, dtype=torch.float32)
        v_c = torch.randn(1, h, 12, d, dtype=torch.float32)
        out_c = ab._sdpa(q_c, k_c, v_c, causal=True)
        r_idx = torch.arange(5).unsqueeze(1)
        c_idx = torch.arange(12).unsqueeze(0)
        mask = c_idx <= (r_idx + 7)
        ref_c = F.scaled_dot_product_attention(q_c, k_c, v_c, attn_mask=mask)
        self.assertLess((out_c - ref_c).abs().max().item(), 1e-5)

    def test_fp8_fallback_unit_bf16_probe_and_raw_ok_dispatch(self):
        with mock.patch.object(
            torch,
            "_scaled_mm",
            side_effect=lambda a, b_t, **kw: torch.zeros((a.shape[0], b_t.shape[1]), dtype=kw["out_dtype"]),
            create=True,
        ):
            self.assertTrue(fp8_fallback.probe_unit_bf16_scaled_mm("cpu", out_dtype=torch.bfloat16))

        with mock.patch.object(
            torch,
            "_scaled_mm",
            side_effect=RuntimeError("bf16 unit scaled_mm unsupported"),
            create=True,
        ):
            self.assertFalse(fp8_fallback.probe_unit_bf16_scaled_mm("cpu", out_dtype=torch.bfloat16))

        torch.manual_seed(77)
        m, k, n = 16, 32, 48
        x = (torch.randn(m, k) * 0.5).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
        w = (torch.randn(n, k) * 0.5).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
        sa = torch.rand(m, 1, dtype=torch.float32) + 0.25
        sb = torch.rand(1, n, dtype=torch.float32) + 0.25
        calls: list[str] = []

        def fake_mm_f32(x_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
            calls.append("f32")
            return x_in.float() @ w_in.float().t()

        def fake_mm_bf16(x_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
            calls.append("bf16")
            return (x_in.float() @ w_in.float().t()).to(torch.bfloat16)

        def fake_epilogue(raw: torch.Tensor, s_a: torch.Tensor, s_b: torch.Tensor, *, out_dtype: torch.dtype):
            return (raw.float() * s_a.reshape(-1, 1) * s_b.reshape(1, -1)).to(out_dtype)

        out = fp8_fallback.fp8_linear_rowwise_fallback(
            x, sa, w, sb, (1, m, n),
            out_dtype=torch.bfloat16,
            supports_unit_fp32=True,
            mm_raw_fn=fake_mm_f32,
            mm_raw_bf16_fn=fake_mm_bf16,
            epilogue_fn=fake_epilogue,
            raw_ok=False,
        )
        self.assertEqual(calls, ["bf16"])
        ref = (x.float() * sa) @ (w.float() * sb.t()).t()
        self.assertLess((out.reshape(m, n).float() - ref).abs().max().item(), 0.25)

        raw_out = fp8_fallback.fp8_linear_rowwise_fallback(
            x, sa, w, sb, (1, m, n),
            out_dtype=torch.bfloat16,
            supports_unit_fp32=True,
            mm_raw_fn=fake_mm_f32,
            mm_raw_bf16_fn=fake_mm_bf16,
            epilogue_fn=fake_epilogue,
            raw_ok=True,
        )
        self.assertEqual(calls, ["bf16", "f32"])
        self.assertEqual(raw_out[0].dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
