"""SM75 (Turing / T4) fallback-path tests: arch profile, KV dtype, GDN
preprocess validation and the FP16 grammar-head projection."""
import unittest
import warnings

import torch

from sash.kernels.arch_profile import is_pre_ampere, resolve_arch_profile
from sash.kernels.kv_backend import (
    ContigBF16Backend,
    make_kv_backend,
    resolve_kv_cache_dtype,
)


class SM75ArchProfileTests(unittest.TestCase):
    def test_turing_profile(self):
        p = resolve_arch_profile((7, 5), sm_count=40)
        self.assertEqual(p.arch_name, "sm75")
        self.assertTrue(p.is_sm75)
        self.assertTrue(p.is_pre_ampere)
        self.assertFalse(p.supports_fp8)
        self.assertEqual(p.default_kv_cache_dtype, "fp16")
        self.assertEqual(p.kv_backend_kind, "contig_bf16")

    def test_existing_profiles_unchanged(self):
        p89 = resolve_arch_profile((8, 9), sm_count=128)
        self.assertTrue(p89.supports_fp8)
        self.assertEqual(p89.default_kv_cache_dtype, "bf16")
        p90 = resolve_arch_profile((9, 0), sm_count=132)
        self.assertTrue(p90.supports_fp8)
        self.assertEqual(p90.default_kv_cache_dtype, "fp8")
        p80 = resolve_arch_profile((8, 0), sm_count=108)
        self.assertFalse(p80.supports_fp8)
        self.assertEqual(p80.default_kv_cache_dtype, "bf16")

    def test_is_pre_ampere(self):
        self.assertTrue(is_pre_ampere((7, 5)))
        self.assertFalse(is_pre_ampere((8, 0)))
        self.assertFalse(is_pre_ampere((0, 0)))
        self.assertFalse(is_pre_ampere(None))

    def test_kv_resolution_sm75(self):
        p = resolve_arch_profile((7, 5), sm_count=40)
        self.assertEqual(resolve_kv_cache_dtype(p, "auto"), "fp16")
        self.assertEqual(resolve_kv_cache_dtype(p, "fp16"), "fp16")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(resolve_kv_cache_dtype(p, "fp8"), "bf16")
        backend = make_kv_backend(p, 16, 8, 128, torch.float16, "auto")
        self.assertIsInstance(backend, ContigBF16Backend)
        self.assertEqual(backend.kv_dtype_name, "fp16")


class DenseLinearLabelTests(unittest.TestCase):
    def test_backend_label_follows_weight_dtype(self):
        from sash.kernels.w4a16_marlin import BF16Linear
        w16 = torch.zeros(4, 8, dtype=torch.float16)
        wbf = torch.zeros(4, 8, dtype=torch.bfloat16)
        self.assertEqual(BF16Linear(w16).backend, "fp16")
        self.assertEqual(BF16Linear(wbf).backend, "bf16")


class GdnPreprocessDtypeTests(unittest.TestCase):
    def setUp(self):
        try:
            import triton  # noqa: F401
        except ImportError:
            self.skipTest("triton not installed")

    def test_validate_accepts_fp16(self):
        from sash.kernels.gdn_prefill_gva import validate_inputs
        q = torch.zeros(1, 4, 2, 128, dtype=torch.float16)
        b = torch.zeros(1, 4, 4, dtype=torch.float16)
        out = validate_inputs(q, q.clone(), b, b.clone(),
                              torch.zeros(4), torch.zeros(4), 2, 1e-6)
        self.assertEqual(out[3], 4)

    def test_validate_rejects_mixed(self):
        from sash.kernels.gdn_prefill_gva import validate_inputs
        q = torch.zeros(1, 4, 2, 128, dtype=torch.float16)
        k = torch.zeros(1, 4, 2, 128, dtype=torch.bfloat16)
        b = torch.zeros(1, 4, 4, dtype=torch.float16)
        with self.assertRaises(ValueError):
            validate_inputs(q, k, b, b.clone(),
                            torch.zeros(4), torch.zeros(4), 2, 1e-6)


class Fp16GrammarHeadTests(unittest.TestCase):
    def test_projection_matches_manual(self):
        try:
            import triton  # noqa: F401
        except ImportError:
            self.skipTest("triton not installed")
        from sash.kernels.action_grammar_gpu import _project_head_fp16_torch
        torch.manual_seed(0)
        hidden = torch.randn(2, 8, dtype=torch.float16)
        full_w = torch.randn(20, 8, dtype=torch.float16)
        short_w = torch.randn(3, 8, dtype=torch.float16)
        ids = torch.tensor([1, 5, 9])
        out = _project_head_fp16_torch(
            hidden, full_w, short_w, ids, torch.tensor(False))
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(out.shape, (2, 20))
        expect_short = (hidden.float() @ short_w.float().t())
        self.assertTrue(torch.allclose(out[:, ids], expect_short, atol=1e-3))
        mask = torch.ones(20, dtype=torch.bool)
        mask[ids] = False
        self.assertTrue((out[:, mask] < -1e29).all())
        out_full = _project_head_fp16_torch(
            hidden, full_w, short_w, ids, torch.tensor(True))
        self.assertTrue(torch.allclose(
            out_full, hidden.float() @ full_w.float().t(), atol=1e-3))


if __name__ == "__main__":
    unittest.main()
