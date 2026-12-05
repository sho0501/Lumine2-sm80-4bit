"""CPU & mock unit tests for SM80/SM86/SM89 profiles, BF16 KV fallback, and W4A16 linear."""
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock
import warnings

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from sash import config
from sash.kernels import arch_profile as ap
from sash.kernels.kv_backend import ContigBF16Backend, PagedFP8Backend, make_kv_backend, resolve_kv_cache_dtype
from sash.kernels.w4a16_marlin import (
    BF16Linear,
    W4A16MarlinLinear,
    W8A16Linear,
    _dequant_cublas_w4a16,
    _fp8_quant_tensor_pad16,
    _probe_external_marlin,
    _select_w4a16_triton_config,
    detect_weight_quant,
    embed_lookup,
    fp8_quant_w_tensor_1d,
    fused_add_gemma_rms_norm_fp8_tensor_pad16,
    fused_rms_norm_gated_bf16,
    fused_rms_norm_gated_fp8_tensor_pad16,
    fused_sigmoid_mul_fp8_tensor_pad16,
    fused_silu_mul_fp8_tensor_pad16,
    gemma_rms_norm_fp8_tensor_pad16,
    marlin_permute_scales,
    resolve_embed_tokens_cpu,
    resolve_vit_weight_dtype,
    resolve_w4a16_prefill_fp8,
    unpack_int4_nk_to_bf16,
    unpack_int4_nk_to_bf16_fast,
)


def _pack_sym_int4_nk(q_signed: torch.Tensor) -> torch.Tensor:
    """Pack signed [-8, 7] tensor [N, K] into compressed-tensors [N, K//8] int32 (zp=8)."""
    n, k = q_signed.shape
    assert k % 8 == 0
    u = (q_signed.to(torch.int32) + 8).clamp(0, 15).reshape(n, k // 8, 8)
    packed = torch.zeros((n, k // 8), dtype=torch.int32)
    for i in range(8):
        packed |= (u[:, :, i] & 0xF) << (4 * i)
    return packed


class SM80ProfileTests(unittest.TestCase):
    def test_sm80_sm86_sm89_profiles_and_kv_fallback(self):
        for cap, name, supports_fp8 in (
            ((8, 0), "sm80", False),
            ((8, 6), "sm86", False),
            ((8, 9), "sm89", True),
        ):
            with self.subTest(cap=cap):
                # Even if FP8 flags are forced in env on SM80/SM86, hardware guard keeps them off.
                prof = ap.resolve_arch_profile(
                    cap,
                    sm_count=58,
                    kv_heads=4,
                    env={"FUSED_FP8_DECODE": "1", "VIT_FP8_OPT": "1"},
                )
                self.assertEqual(prof.arch_name, name)
                self.assertTrue(prof.is_sm80_family)
                self.assertEqual(prof.supports_fp8, supports_fp8)
                self.assertEqual(prof.default_kv_cache_dtype, "bf16")
                self.assertEqual(prof.vit_attn_mode, "fa_varlen")
                self.assertFalse(prof.unified_decode_graph)
                self.assertEqual(prof.fused_fp8_decode, supports_fp8)
                self.assertEqual(prof.vit_fp8_opt, supports_fp8)

                # auto KV_CACHE_DTYPE -> ContigBF16Backend on all SM80+ cards
                be_auto = make_kv_backend(prof, 16, 4, 256, torch.bfloat16, "auto")
                self.assertIsInstance(be_auto, ContigBF16Backend)

                if not supports_fp8:
                    with warnings.catch_warnings(record=True) as rec:
                        warnings.simplefilter("always")
                        resolved = resolve_kv_cache_dtype(prof, "fp8")
                    self.assertEqual(resolved, "bf16")
                    self.assertTrue(any("falling back to 'bf16'" in str(w.message) for w in rec))
                    be_fp8 = make_kv_backend(prof, 16, 4, 256, torch.bfloat16, "fp8")
                    self.assertIsInstance(be_fp8, ContigBF16Backend)
                else:
                    be_fp8 = make_kv_backend(prof, 16, 4, 256, torch.bfloat16, "fp8")
                    self.assertIsInstance(be_fp8, PagedFP8Backend)
                    self.assertFalse(be_fp8.uses_sm120_prefill)

    def test_recommended_backend_is_fa2_on_sm80_family(self):
        with unittest.mock.patch("torch.cuda.is_available", return_value=True), \
             unittest.mock.patch("torch.cuda.get_device_capability", return_value=(8, 9)):
            self.assertEqual(config.recommended_backend(), "fa2")


class W4A16LinearTests(unittest.TestCase):
    def test_detect_weight_quant_auto_and_override(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config.json").write_text("{}")
            self.assertEqual(detect_weight_quant(root, "auto"), "fp8")
            (root / "quant_config.json").write_text(
                json.dumps({"quant_method": "w4a16_marlin", "bits": 4, "group_size": 128})
            )
            self.assertEqual(detect_weight_quant(root, "auto"), "w4a16")
            self.assertEqual(detect_weight_quant(root, "fp8"), "fp8")
            self.assertEqual(detect_weight_quant(root, "w4a16"), "w4a16")

    def test_int4_pack_unpack_and_linear_parity(self):
        torch.manual_seed(7)
        n, k, gs = 64, 256, 128
        q_signed = torch.randint(-8, 8, (n, k), dtype=torch.int32)
        scales = (torch.rand((n, k // gs), dtype=torch.bfloat16) * 0.1 + 0.01)
        w_packed = _pack_sym_int4_nk(q_signed)

        w_ref = q_signed.to(torch.bfloat16) * scales.repeat_interleave(gs, dim=1)
        w_unpacked = unpack_int4_nk_to_bf16(w_packed, scales, group_size=gs)
        torch.testing.assert_close(w_unpacked, w_ref, rtol=0, atol=0)

        lin = W4A16MarlinLinear(w_packed, scales, group_size=gs, backend="torch")
        x = torch.randn((1, 4, k), dtype=torch.bfloat16)
        got = lin(x)
        expected = F.linear(x, w_ref)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_from_cat_concatenates_gateup_or_qkv(self):
        n1, n2, k, gs = 64, 128, 256, 128
        q1 = torch.randint(-8, 8, (n1, k), dtype=torch.int32)
        q2 = torch.randint(-8, 8, (n2, k), dtype=torch.int32)
        s1 = torch.ones((n1, k // gs), dtype=torch.bfloat16) * 0.05
        s2 = torch.ones((n2, k // gs), dtype=torch.bfloat16) * 0.08
        sd = {
            "p.gate_proj.weight_packed": _pack_sym_int4_nk(q1),
            "p.gate_proj.weight_scale": s1,
            "p.up_proj.weight_packed": _pack_sym_int4_nk(q2),
            "p.up_proj.weight_scale": s2,
        }
        lin = W4A16MarlinLinear.from_cat(sd, ["p.gate_proj", "p.up_proj"], "cpu", group_size=gs, backend="torch")
        self.assertEqual(lin.out_features, n1 + n2)
        self.assertEqual(lin.in_features, k)
        x = torch.randn((2, 3, k), dtype=torch.bfloat16)
        out = lin(x)
        ref1 = F.linear(x, q1.to(torch.bfloat16) * s1.repeat_interleave(gs, dim=1))
        ref2 = F.linear(x, q2.to(torch.bfloat16) * s2.repeat_interleave(gs, dim=1))
        torch.testing.assert_close(out, torch.cat([ref1, ref2], dim=-1), rtol=0, atol=0)

    def test_w4a16_triton_config_fits_sm86_sm89_smem_limit(self):
        sm86_sm89_smem_limit = 101376
        for m in (1, 4, 8, 16, 33, 64, 128, 893):
            for n in (4096, 12352, 24576):
                for gs in (32, 64, 128):
                    with self.subTest(m=m, n=n, group_size=gs):
                        bm, bn, bk, warps, stages = _select_w4a16_triton_config(m, n, gs)
                        self.assertEqual(bk % 8, 0)
                        self.assertEqual(gs % bk, 0)
                        self.assertGreaterEqual(bk, 16)
                        self.assertLessEqual(stages, 2)
                        self.assertGreaterEqual(warps, 1)
                        smem_upper = stages * (bm * bk * 2 + bn * bk * 4) + bm * bn * 4
                        self.assertLess(smem_upper, sm86_sm89_smem_limit)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_triton_w4a16_parity_and_cuda_graph(self):
        n, k, gs = 128, 256, 128
        q_signed = torch.randint(-8, 8, (n, k), dtype=torch.int32)
        scales = (torch.rand((n, k // gs), dtype=torch.bfloat16) * 0.1 + 0.01)
        w_packed = _pack_sym_int4_nk(q_signed)
        lin_triton = W4A16MarlinLinear(w_packed.cuda(), scales.cuda(), group_size=gs, backend="triton")
        lin_ref = W4A16MarlinLinear(w_packed.cuda(), scales.cuda(), group_size=gs, backend="torch")
        for m in (1, 4, 33, 128, 893):
            x = torch.randn((1, m, k), dtype=torch.bfloat16, device="cuda")
            got = lin_triton(x)
            ref = lin_ref(x)
            torch.testing.assert_close(got, ref, rtol=2e-2, atol=5e-2)
        # Verify CUDA Graph capture & replay safety
        x_g = torch.randn((1, 4, k), dtype=torch.bfloat16, device="cuda")
        lin_triton(x_g)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_g = lin_triton(x_g)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(y_g, lin_ref(x_g), rtol=2e-2, atol=5e-2)

    def test_bf16_protected_layer_and_w8a16_vit_and_embed_lookup(self):
        # 1. Protected edge layer in BF16 loads seamlessly via W4A16MarlinLinear.from_safetensors / from_cat
        torch.manual_seed(0)
        w1 = torch.randn((32, 64), dtype=torch.bfloat16)
        w2 = torch.randn((32, 64), dtype=torch.bfloat16)
        sd = {"layer0.gate_proj.weight": w1, "layer0.up_proj.weight": w2}
        cat_lin = W4A16MarlinLinear.from_cat(sd, ["layer0.gate_proj", "layer0.up_proj"], "cpu")
        self.assertIsInstance(cat_lin, BF16Linear)
        single_lin = W4A16MarlinLinear.from_safetensors(sd, "layer0.gate_proj", "cpu")
        self.assertIsInstance(single_lin, BF16Linear)
        x = torch.randn((2, 64), dtype=torch.bfloat16)
        torch.testing.assert_close(cat_lin(x), F.linear(x, torch.cat([w1, w2], dim=0)))

        # 2. W8A16Linear symmetric INT8 ViT parity
        scale = (w1.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0)
        w_q = (w1.float() / scale).round().clamp(-127, 127).to(torch.int8)
        bias = torch.randn((32,), dtype=torch.bfloat16)
        vit_sd = {
            "vit.proj.weight_int8": w_q,
            "vit.proj.weight_scale": scale.to(torch.bfloat16),
        }
        w8_lin = W8A16Linear.from_safetensors(vit_sd, "vit.proj", "cpu", bias=bias)
        w_dequant = w_q.to(torch.bfloat16) * scale.to(torch.bfloat16)
        torch.testing.assert_close(w8_lin(x), F.linear(x, w_dequant, bias), rtol=0, atol=0)
        torch.testing.assert_close(w8_lin(x), F.linear(x, w1, bias), rtol=0.15, atol=0.2)

        # 2b. Chunked W8A16Linear parity & shortlist dequantize_rows (lm_head path)
        w8_chunked = W8A16Linear(w_q, scale.to(torch.bfloat16), bias=bias, chunk_rows=12)
        torch.testing.assert_close(w8_chunked(x), F.linear(x, w_dequant, bias), rtol=0, atol=0)
        row_idx = torch.tensor([1, 5, 19], dtype=torch.long)
        torch.testing.assert_close(w8_chunked.dequantize_rows(row_idx), w_dequant[row_idx], rtol=0, atol=0)

        # 3. CPU embed_lookup helper
        emb = torch.randn((16, 8), dtype=torch.bfloat16)
        ids = torch.tensor([[1, 3, 5]], dtype=torch.long)
        torch.testing.assert_close(embed_lookup(ids, emb), F.embedding(ids, emb))

    def test_resolve_embed_tokens_cpu_auto_and_overrides(self):
        env = {}
        config.apply_defaults(env)
        self.assertEqual(env["EMBED_TOKENS_CPU"], "auto")

        # auto: offload only when total VRAM < 10 GB
        for low_vram in (8 * 1024**3, 7_600_000_000):
            self.assertTrue(resolve_embed_tokens_cpu(total_vram_bytes=low_vram, environ=env))
        for high_vram in (10_000_000_000, 10 * 1024**3, 12 * 1024**3, 24 * 1024**3, 40 * 1024**3):
            self.assertFalse(resolve_embed_tokens_cpu(total_vram_bytes=high_vram, environ=env))

        # Explicit overrides win regardless of VRAM
        for truthy in ("1", "true", "on"):
            self.assertTrue(
                resolve_embed_tokens_cpu(total_vram_bytes=24 * 1024**3, environ={"EMBED_TOKENS_CPU": truthy})
            )
        for falsy in ("0", "false", "off"):
            self.assertFalse(
                resolve_embed_tokens_cpu(total_vram_bytes=8 * 1024**3, environ={"EMBED_TOKENS_CPU": falsy})
            )

        with self.assertRaises(ValueError):
            resolve_embed_tokens_cpu("invalid", total_vram_bytes=24 * 1024**3)

    def test_resolve_vit_weight_dtype_auto_and_overrides(self):
        env = {}
        config.apply_defaults(env)
        self.assertEqual(env["VIT_WEIGHT_DTYPE"], "auto")

        # SM89+ (FP8 hardware Tensor Cores) prefers hardware FP8 under auto or fp8
        self.assertEqual(resolve_vit_weight_dtype(total_vram_bytes=22 * 1024**3, supports_fp8=True, environ=env), "fp8")
        self.assertEqual(resolve_vit_weight_dtype(total_vram_bytes=22 * 1024**3, supports_fp8=True, environ={"VIT_WEIGHT_DTYPE": "fp8"}), "fp8")
        # Non-FP8 GPUs (SM80/SM86) fall back to BF16 (>=14 GB) or W8A16 (<14 GB)
        self.assertEqual(resolve_vit_weight_dtype(total_vram_bytes=22 * 1024**3, supports_fp8=False, environ={"VIT_WEIGHT_DTYPE": "fp8"}), "bf16")
        self.assertEqual(resolve_vit_weight_dtype(total_vram_bytes=8 * 1024**3, supports_fp8=False, environ=env), "w8a16")
        self.assertEqual(resolve_vit_weight_dtype(total_vram_bytes=12 * 1024**3, supports_fp8=False, environ=env), "w8a16")
        self.assertEqual(resolve_vit_weight_dtype(total_vram_bytes=24 * 1024**3, supports_fp8=False, environ=env), "bf16")
        self.assertEqual(resolve_vit_weight_dtype(total_vram_bytes=40 * 1024**3, supports_fp8=False, environ=env), "bf16")

        self.assertEqual(
            resolve_vit_weight_dtype(total_vram_bytes=8 * 1024**3, supports_fp8=True, environ={"VIT_WEIGHT_DTYPE": "bf16"}),
            "bf16",
        )
        self.assertEqual(
            resolve_vit_weight_dtype(total_vram_bytes=24 * 1024**3, supports_fp8=True, environ={"VIT_WEIGHT_DTYPE": "w8a16"}),
            "w8a16",
        )

    def test_marlin_permute_scales_and_mocked_sgl_kernel_dispatch(self):
        # 1. marlin_permute_scales preserves multiset and shape for group_size < K and group_size == K
        s_grouped = torch.arange(2 * 128, dtype=torch.bfloat16).reshape(2, 128)
        p_grouped = marlin_permute_scales(s_grouped, size_k=256, size_n=128, group_size=128)
        self.assertEqual(tuple(p_grouped.shape), (2, 128))
        self.assertTrue(torch.equal(p_grouped.sort().values.flatten(), s_grouped.sort().values.flatten()))

        s_single = torch.arange(64, dtype=torch.bfloat16).reshape(1, 64)
        p_single = marlin_permute_scales(s_single, size_k=128, size_n=64, group_size=128)
        self.assertEqual(tuple(p_single.shape), (1, 64))
        self.assertTrue(torch.equal(p_single.sort().values.flatten(), s_single.sort().values.flatten()))

        # 2. Mocked sgl_kernel dispatch path (repack, permute_scales, gptq_marlin_gemm kwargs, raw tensor release)
        gemm_calls = []
        fake_uint4b8 = types.SimpleNamespace(id=6)
        fake_sgl = types.SimpleNamespace(
            scalar_type=types.SimpleNamespace(scalar_types=types.SimpleNamespace(uint4b8=fake_uint4b8)),
            gptq_marlin_repack=lambda qweight, perm, k, n, bits: torch.zeros((k // 16, n // 4), dtype=torch.int32),
            gptq_marlin_gemm=lambda **kw: (gemm_calls.append(kw), torch.ones((kw["size_m"], kw["size_n"]), dtype=torch.bfloat16))[1],
        )
        n, k, gs = 64, 256, 128
        wp = _pack_sym_int4_nk(torch.randint(-8, 8, (n, k), dtype=torch.int32))
        ws = torch.ones((n, k // gs), dtype=torch.bfloat16) * 0.05

        with mock.patch("sash.kernels.w4a16_marlin._probe_external_marlin", return_value=("sgl_kernel", fake_sgl)), \
             mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True):
            lin = W4A16MarlinLinear(wp, ws, group_size=gs, backend="auto")
            self.assertEqual(lin.backend, "marlin")
            self.assertEqual(lin._marlin_kind, "sgl_kernel")
            self.assertIsNone(lin.w_packed)
            self.assertIsNone(lin.w_scale)
            x = torch.randn((2, 3, k), dtype=torch.bfloat16)
            out = lin(x)
            self.assertEqual(tuple(out.shape), (2, 3, n))
            self.assertEqual(len(gemm_calls), 1)
            self.assertEqual(gemm_calls[0]["b_q_type"], fake_uint4b8)
            self.assertEqual(gemm_calls[0]["size_m"], 6)
            self.assertEqual(gemm_calls[0]["size_n"], n)
            self.assertEqual(gemm_calls[0]["size_k"], k)
            self.assertTrue(gemm_calls[0]["is_k_full"])

            # Non-Marlin-aligned shape (out_features=96 not divisible by 64) falls back cleanly on auto
            wp_odd = _pack_sym_int4_nk(torch.randint(-8, 8, (96, k), dtype=torch.int32))
            ws_odd = torch.ones((96, k // gs), dtype=torch.bfloat16) * 0.05
            lin_fallback = W4A16MarlinLinear(wp_odd, ws_odd, group_size=gs, backend="auto")
            self.assertIn(lin_fallback.backend, ("triton", "torch"))
            with self.assertRaises(ValueError):
                W4A16MarlinLinear(wp_odd, ws_odd, group_size=gs, backend="marlin")

    def test_dequant_cublas_prefill_and_sgl_kernel_submodule_probe(self):
        # 1. unpack_int4_nk_to_bf16_fast and _dequant_cublas_w4a16 parity for M=64 and M=893
        torch.manual_seed(11)
        n, k, gs = 64, 256, 128
        q_signed = torch.randint(-8, 8, (n, k), dtype=torch.int32)
        ws = (torch.rand((n, k // gs), dtype=torch.bfloat16) * 0.05 + 0.01)
        wp = _pack_sym_int4_nk(q_signed)
        w_ref = unpack_int4_nk_to_bf16(wp, ws, group_size=gs)
        w_fast = unpack_int4_nk_to_bf16_fast(wp, ws, group_size=gs)
        torch.testing.assert_close(w_fast, w_ref, rtol=0, atol=0)
        for m in (64, 893):
            x = torch.randn((1, m, k), dtype=torch.bfloat16)
            got = _dequant_cublas_w4a16(x, wp, ws, gs)
            expected = F.linear(x, w_ref)
            torch.testing.assert_close(got, expected, rtol=0, atol=0)

        # 2. Regression: sgl_kernel package where `scalar_type` is only a submodule (not in __init__.py)
        pkg = types.ModuleType("sgl_kernel")
        pkg.__path__ = []
        pkg.gptq_marlin_gemm = lambda *a, **k: None
        pkg.gptq_marlin_repack = lambda *a, **k: None
        sub = types.ModuleType("sgl_kernel.scalar_type")
        sub.scalar_types = types.SimpleNamespace(uint4b8=types.SimpleNamespace(id=6))
        _probe_external_marlin.cache_clear()
        try:
            with mock.patch.dict(sys.modules, {"sgl_kernel": pkg, "sgl_kernel.scalar_type": sub}):
                kind, ops = _probe_external_marlin()
                self.assertEqual(kind, "sgl_kernel")
                self.assertIs(ops, pkg)
        finally:
            _probe_external_marlin.cache_clear()

    def test_resolve_w4a16_prefill_fp8_and_helpers(self):
        env = {}
        config.apply_defaults(env)
        self.assertEqual(env["W4A16_PREFILL_FP8"], "auto")
        self.assertTrue(
            resolve_w4a16_prefill_fp8(total_vram_bytes=22 * 1024**3, supports_fp8=True, environ=env)
        )
        self.assertFalse(
            resolve_w4a16_prefill_fp8(total_vram_bytes=16 * 1024**3, supports_fp8=True, environ=env)
        )
        self.assertFalse(
            resolve_w4a16_prefill_fp8(total_vram_bytes=24 * 1024**3, supports_fp8=False, environ=env)
        )
        self.assertFalse(
            resolve_w4a16_prefill_fp8(total_vram_bytes=24 * 1024**3, supports_fp8=True, environ={"W4A16_PREFILL_FP8": "0"})
        )
        self.assertTrue(
            resolve_w4a16_prefill_fp8(total_vram_bytes=12 * 1024**3, supports_fp8=True, environ={"W4A16_PREFILL_FP8": "1"})
        )

        # CPU reference parity for fused_rms_norm_gated_bf16 and rowwise FP8 helpers
        torch.manual_seed(3)
        o = torch.randn((5, 4, 16), dtype=torch.bfloat16)
        z = torch.randn((5, 4, 16), dtype=torch.bfloat16)
        nw = torch.randn((16,), dtype=torch.bfloat16)
        got = fused_rms_norm_gated_bf16(o, z, nw)
        ref = ((o.float() * torch.rsqrt(o.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * nw) * F.silu(z.float()).to(torch.bfloat16)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

        x2d = torch.randn((19, 32), dtype=torch.bfloat16)
        xq, xs = _fp8_quant_tensor_pad16(x2d)
        self.assertEqual(tuple(xq.shape), (32, 32))
        self.assertEqual(tuple(xs.shape), (1,))
        wq, ws = fp8_quant_w_tensor_1d(torch.randn((64, 32), dtype=torch.bfloat16))
        self.assertEqual(tuple(wq.shape), (64, 32))
        self.assertEqual(tuple(ws.shape), (1,))

        # Fused pad-16 FP8 prefill helpers parity vs unfused FP8 reference on CPU (and CUDA when present)
        def _assert_fp8_close(got_q, got_s, ref_q, ref_s, m_rows):
            self.assertEqual(got_q.shape[0] % 16, 0)
            self.assertEqual(tuple(got_s.shape), (1,))
            g = got_q[:m_rows].float() * got_s.float()
            r = ref_q[:m_rows].float() * ref_s.float()
            cos = F.cosine_similarity(g.flatten(), r.flatten(), dim=0).item()
            self.assertGreater(cos, 0.999)
            self.assertLess((g - r).abs().max().item(), 1e-4)

        xr = torch.randn((1, 19, 32), dtype=torch.bfloat16)
        rr = torch.randn((1, 19, 32), dtype=torch.bfloat16)
        nw32 = torch.randn((32,), dtype=torch.bfloat16)
        fq, fs = gemma_rms_norm_fp8_tensor_pad16(xr, nw32)
        xf = xr.float()
        rm_ref = ((xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * (1.0 + nw32.float()).to(torch.bfloat16)).reshape(19, 32)
        rq, rs = _fp8_quant_tensor_pad16(rm_ref)
        _assert_fp8_close(fq, fs, rq, rs, 19)

        xr_a = xr.clone()
        fq, fs = fused_add_gemma_rms_norm_fp8_tensor_pad16(xr_a, rr, nw32)
        sum_ref = (xr + rr).float()
        add_rm_ref = ((sum_ref * torch.rsqrt(sum_ref.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * (1.0 + nw32.float()).to(torch.bfloat16)).reshape(19, 32)
        rq, rs = _fp8_quant_tensor_pad16(add_rm_ref)
        _assert_fp8_close(fq, fs, rq, rs, 19)

        gu = torch.randn((1, 19, 64), dtype=torch.bfloat16)
        g_v, u_v = gu.chunk(2, dim=-1)
        fq, fs = fused_silu_mul_fp8_tensor_pad16(g_v, u_v)
        rq, rs = _fp8_quant_tensor_pad16((F.silu(g_v.float()) * u_v.float()).to(torch.bfloat16).reshape(19, 32))
        _assert_fp8_close(fq, fs, rq, rs, 19)

        fq, fs = fused_sigmoid_mul_fp8_tensor_pad16(xr.reshape(19, 32), rr.reshape(19, 32))
        rq, rs = _fp8_quant_tensor_pad16((xr.reshape(19, 32).float() * torch.sigmoid(rr.reshape(19, 32).float())).to(torch.bfloat16))
        _assert_fp8_close(fq, fs, rq, rs, 19)

        fq, fs = fused_rms_norm_gated_fp8_tensor_pad16(o, z, nw)
        rq, rs = _fp8_quant_tensor_pad16(ref.reshape(5, 64))
        _assert_fp8_close(fq, fs, rq, rs, 5)


if __name__ == "__main__":
    unittest.main()
