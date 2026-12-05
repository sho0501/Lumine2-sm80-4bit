import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile


REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALLER_PATH = REPO_ROOT / "colab" / "install_sm80_deps.py"
SPEC = importlib.util.spec_from_file_location("install_sm80_deps", INSTALLER_PATH)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)

QUANTIZER_PATH = REPO_ROOT / "colab" / "quantize_lumine2_w4a16.py"
Q_SPEC = importlib.util.spec_from_file_location("quantize_lumine2_w4a16", QUANTIZER_PATH)
assert Q_SPEC is not None and Q_SPEC.loader is not None
QMOD = importlib.util.module_from_spec(Q_SPEC)
Q_SPEC.loader.exec_module(QMOD)


def _touch_valid_wheel(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("METADATA", "Name: dummy\n")
    return path


class TestColabInstaller(unittest.TestCase):
    def test_parse_wheel_tags_official(self):
        tags = MOD.parse_wheel_tags(
            "flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp312-cp312-linux_x86_64.whl",
            "flash_attn",
        )
        self.assertIsNotNone(tags)
        assert tags is not None
        self.assertEqual(tags["base_ver"], "2.7.4.post1")
        self.assertEqual(tags["cu_tag"], "cu12")
        self.assertEqual(tags["cu_major"], "cu12")
        self.assertEqual(tags["torch_mm"], "2.6")
        self.assertEqual(tags["cxx11abi"], "FALSE")
        self.assertEqual(tags["py_tag"], "cp312")
        self.assertEqual(tags["plat_tag"], "linux_x86_64")

    def test_parse_wheel_tags_source_built_no_local(self):
        tags = MOD.parse_wheel_tags(
            "causal_conv1d-1.5.0.post8-cp312-cp312-linux_x86_64.whl",
            "causal_conv1d",
        )
        self.assertIsNotNone(tags)
        assert tags is not None
        self.assertIsNone(tags["cu_major"])
        self.assertIsNone(tags["torch_mm"])
        self.assertIsNone(tags["cxx11abi"])

    def test_select_best_wheel_matches_and_orders_versions(self):
        assets = [
            {"name": "causal_conv1d-1.4.0+cu12torch2.6cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"},
            {"name": "causal_conv1d-1.5.0.post8+cu12torch2.6cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"},
            {"name": "causal_conv1d-1.6.0+cu12torch2.6cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"},
            {"name": "causal_conv1d-1.6.0+cu13torch2.6cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"},
            {"name": "causal_conv1d-1.6.0+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"},
            {"name": "causal_conv1d-1.6.0+cu12torch2.6cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"},
        ]
        best = MOD.select_best_wheel(
            assets,
            dist_prefix="causal_conv1d",
            py_tag="cp312",
            torch_mm="2.6",
            cu_major="cu12",
            cxx11abi="TRUE",
        )
        self.assertIsNotNone(best)
        assert best is not None
        self.assertEqual(
            best["name"],
            "causal_conv1d-1.5.0.post8+cu12torch2.6cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
        )

    def test_find_best_common_torch_version(self):
        cc_assets = [
            {"name": "causal_conv1d-1.5.0+cu12torch2.5cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"},
            {"name": "causal_conv1d-1.5.2+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"},
            {"name": "causal_conv1d-1.5.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"},
        ]
        fa_assets = [
            {"name": "flash_attn-2.7.2+cu12torch2.5cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"},
            {"name": "flash_attn-2.8.0+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"},
        ]
        best_torch = MOD.find_best_common_torch_version(
            cc_assets, fa_assets, py_tag="cp312", cu_major="cu12"
        )
        self.assertEqual(best_torch, "2.7")

    def test_arch_env_for_capability(self):
        self.assertEqual(
            MOD.arch_env_for_capability((8, 9)),
            {"TORCH_CUDA_ARCH_LIST": "8.9", "FLASH_ATTN_CUDA_ARCHS": "89"},
        )
        self.assertEqual(
            MOD.arch_env_for_capability((8, 0)),
            {"TORCH_CUDA_ARCH_LIST": "8.0", "FLASH_ATTN_CUDA_ARCHS": "80"},
        )

    def test_compute_safe_max_jobs(self):
        self.assertEqual(MOD.compute_safe_max_jobs(12, 53.0), 8)
        self.assertEqual(MOD.compute_safe_max_jobs(8, 12.0), 4)
        self.assertEqual(MOD.compute_safe_max_jobs(2, 12.0), 2)
        self.assertEqual(MOD.compute_safe_max_jobs(12, 53.0, env_override="3"), 3)

    def test_find_cached_wheel_structured_and_flat(self):
        env_info = {
            "py_tag": "cp312",
            "torch_mm": "2.7",
            "cu_major": "cu12",
            "cu_mm": "cu126",
            "cxx11abi": "TRUE",
            "gpu_cap": [8, 9],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prebuilt_dir, built_dir = MOD.cache_subdirs(root, env_info)
            built_whl = _touch_valid_wheel(
                built_dir / "causal_conv1d-1.5.0-cp312-cp312-linux_x86_64.whl"
            )
            self.assertEqual(MOD.find_cached_wheel(root, "causal_conv1d", env_info), built_whl)

            prebuilt_whl = _touch_valid_wheel(
                prebuilt_dir / "causal_conv1d-1.5.2+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
            )
            self.assertEqual(MOD.find_cached_wheel(root, "causal_conv1d", env_info), prebuilt_whl)

            # Wrong SM should not hit built_dir of sm89
            env_a100 = dict(env_info, gpu_cap=[8, 0])
            self.assertEqual(MOD.find_cached_wheel(root, "causal_conv1d", env_a100), prebuilt_whl)

            # Flat wheel without matching tags is ignored; matching tags hits
            _touch_valid_wheel(root / "flash_attn-2.7.0+cu12torch2.6cxx11abiTRUE-cp312-cp312-linux_x86_64.whl")
            self.assertIsNone(MOD.find_cached_wheel(root, "flash_attn", env_info))
            flat_ok = _touch_valid_wheel(
                root / "flash_attn-2.8.0+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
            )
            self.assertEqual(MOD.find_cached_wheel(root, "flash_attn", env_info), flat_ok)

            # Drifted runtime (e.g. torch 2.15 + cu13) must NOT hit torch2.7/2.8 cu12 cache
            env_drifted = dict(env_info, torch_mm="2.15", cu_major="cu13", cu_mm="cu132")
            self.assertIsNone(MOD.find_cached_wheel(root, "causal_conv1d", env_drifted))
            self.assertIsNone(MOD.find_cached_wheel(root, "flash_attn", env_drifted))

    def test_write_torch_constraints_and_verify_match(self):
        before = {
            "torch_version": "2.8.0+cu128",
            "torchvision_version": "0.23.0+cu128",
            "torch_mm": "2.8",
            "cuda_version": "12.8",
            "cu_major": "cu12",
            "cxx11abi": "TRUE",
        }
        with tempfile.TemporaryDirectory() as tmp:
            cpath = MOD.write_torch_constraints(before, Path(tmp) / "c.txt")
            content = cpath.read_text(encoding="utf-8")
            self.assertIn("torch==2.8.0+cu128", content)
            self.assertIn("torchvision==0.23.0+cu128", content)

        MOD.verify_torch_match(before, dict(before))

        drifted = dict(before, torch_version="2.15.0+cu132", torch_mm="2.15", cu_major="cu13")
        with self.assertRaises(RuntimeError):
            MOD.verify_torch_match(before, drifted)

        abi_drifted = dict(before, cxx11abi="FALSE")
        with self.assertRaises(RuntimeError):
            MOD.verify_torch_match(before, abi_drifted)

    def test_validate_gpu_capability_rejects_t4_and_accepts_sm80_plus(self):
        MOD.validate_gpu_capability(None, None)
        MOD.validate_gpu_capability((8, 0), "NVIDIA A100")
        MOD.validate_gpu_capability((8, 9), "NVIDIA L4")
        with self.assertRaises(RuntimeError) as ctx:
            MOD.validate_gpu_capability((7, 5), "Tesla T4")
        self.assertIn("L4 or A100", str(ctx.exception))

    def test_quantizer_edge_layer_protection_and_gameplay_calibration(self):
        patterns, protected = QMOD.build_ignore_patterns(num_hidden_layers=36, protect_edge_layers=2)
        self.assertEqual(protected, [0, 1, 34, 35])
        self.assertTrue(any("layers\\.35\\." in p for p in patterns))
        self.assertTrue(QMOD._is_protected_tensor_key("model.language_model.layers.1.mlp.down_proj.weight", protected))
        self.assertFalse(QMOD._is_protected_tensor_key("model.language_model.layers.10.mlp.down_proj.weight", protected))

        texts = QMOD._build_lumine2_gameplay_texts(num_samples=4, max_seq_len=2048)
        self.assertEqual(len(texts), 4)
        self.assertTrue(all("<|action_start|>" in t and "<|action_end|>" in t for t in texts))
        self.assertTrue(any("<|thought_start|>" in t for t in texts))

    def test_ultra_light_preset_and_w8a16_post_quant(self):
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file

        args = QMOD.parse_args(["--preset", "ultra-light"])
        eff = QMOD.resolve_effective_settings(args)
        self.assertEqual(eff.method, "gptq")
        self.assertEqual(eff.group_size, 128)
        self.assertEqual(eff.protect_edge_layers, 0)
        self.assertEqual(eff.num_samples, 128)
        self.assertEqual(eff.max_seq_len, 1024)
        self.assertTrue(eff.vit_8bit)
        self.assertTrue(eff.lm_head_8bit)
        self.assertTrue(eff.embed_8bit)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            shard = p / "model.safetensors"
            save_file(
                {
                    "model.visual.blocks.0.attn.qkv.weight": torch.randn((16, 32), dtype=torch.bfloat16),
                    "lm_head.weight": torch.randn((32, 32), dtype=torch.bfloat16),
                    "model.language_model.embed_tokens.weight": torch.randn((32, 32), dtype=torch.bfloat16),
                    "mtp.layers.0.self_attn.o_proj.weight": torch.randn((32, 32), dtype=torch.bfloat16),
                    "model.language_model.layers.0.input_layernorm.weight": torch.ones((32,), dtype=torch.bfloat16),
                },
                str(shard),
            )
            counts = QMOD.quantize_extra_modules_to_w8a16(
                p, vit_8bit=True, lm_head_8bit=True, embed_8bit=True
            )
            self.assertEqual(counts, {"vit": 1, "lm_head": 1, "embed": 1})
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                keys = set(f.keys())
            self.assertIn("model.visual.blocks.0.attn.qkv.weight_int8", keys)
            self.assertIn("lm_head.weight_int8", keys)
            self.assertIn("model.language_model.embed_tokens.weight_int8", keys)
            self.assertIn("mtp.layers.0.self_attn.o_proj.weight", keys)
            self.assertIn("model.language_model.layers.0.input_layernorm.weight", keys)

    def test_get_pinned_prebuilt_wheel(self):
        cc = MOD.get_pinned_prebuilt_wheel("causal_conv1d", "cp312", "cu12", "2.8", "TRUE")
        fa = MOD.get_pinned_prebuilt_wheel("flash_attn", "cp312", "cu12", "2.8", "TRUE")
        self.assertIsNotNone(cc)
        self.assertIsNotNone(fa)
        assert cc is not None and fa is not None
        self.assertIn("cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl", cc["name"])
        self.assertIn("cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl", fa["name"])
        self.assertIsNone(MOD.get_pinned_prebuilt_wheel("flash_attn", "cp313", "cu12", "2.8", "TRUE"))
        self.assertIsNone(MOD.get_pinned_prebuilt_wheel("flash_attn", "cp312", "cu13", "2.8", "TRUE"))


if __name__ == "__main__":
    unittest.main()
