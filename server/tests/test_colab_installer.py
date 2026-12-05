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
