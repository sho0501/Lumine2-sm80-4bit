"""Unit tests for cross-version fast/slow Qwen2VL image preprocessing with dummy 720p frames."""
import base64
import io
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch
from PIL import Image, ImageDraw
from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.server_harness import load_server


class _DummyFastAPI:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, _name):
        def _decorator(*_args, **_kwargs):
            return lambda fn: fn
        return _decorator


def _load_server_for_preprocess_tests() -> dict:
    try:
        return load_server()
    except TypeError:
        import fastapi
        with mock.patch.object(fastapi, "FastAPI", _DummyFastAPI):
            return load_server()


def _make_dummy_720p_jpeg() -> tuple[bytes, Image.Image]:
    img = Image.new("RGB", (1280, 720), color=(30, 80, 140))
    draw = ImageDraw.Draw(img)
    draw.rectangle([240, 160, 720, 520], fill=(220, 180, 60))
    draw.ellipse([800, 180, 1080, 460], fill=(90, 210, 130))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    raw = buf.getvalue()
    return raw, Image.open(io.BytesIO(raw)).convert("RGB")


class _Transformers5LikeResizeWrapper:
    """Wraps a fast processor but enforces the transformers 5.x/slow resize(images, factor) signature."""

    def __init__(self, base: Qwen2VLImageProcessorFast):
        self._base = base
        for attr in (
            "size",
            "resample",
            "do_rescale",
            "rescale_factor",
            "do_normalize",
            "image_mean",
            "image_std",
            "patch_size",
            "merge_size",
            "temporal_patch_size",
        ):
            setattr(self, attr, getattr(base, attr))

    def resize(self, images, factor, *args, **kwargs):
        raise AssertionError("Should not reach positional (images, factor) body when called with image=/size=")

    def rescale_and_normalize(self, *args, **kwargs):
        return self._base.rescale_and_normalize(*args, **kwargs)


class _SlowProcessorStandIn:
    """Minimal slow processor lacking fast resize(image=..., size=...) and rescale_and_normalize."""

    def __init__(self, base: Qwen2VLImageProcessorFast):
        self.min_pixels = base.size["shortest_edge"]
        self.max_pixels = base.size["longest_edge"]
        self.resample = base.resample
        self.do_rescale = base.do_rescale
        self.rescale_factor = base.rescale_factor
        self.do_normalize = base.do_normalize
        self.image_mean = base.image_mean
        self.image_std = base.image_std
        self.patch_size = base.patch_size
        self.merge_size = base.merge_size
        self.temporal_patch_size = base.temporal_patch_size

    def resize(self, images, factor, *args, **kwargs):
        raise TypeError("Qwen2VLImageProcessor.resize() missing 2 required positional arguments: 'images' and 'factor'")


class ImagePreprocessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _load_server_for_preprocess_tests()
        cls.raw_jpeg, cls.pil = _make_dummy_720p_jpeg()
        cls.fast_ip = Qwen2VLImageProcessorFast(
            patch_size=16,
            merge_size=2,
            temporal_patch_size=2,
            size={"shortest_edge": 65536, "longest_edge": 16777216},
        )
        cls.ref = cls.fast_ip(images=[cls.pil], return_tensors="pt")
        cls.ref_pv = cls.ref["pixel_values"]
        cls.ref_thw = cls.ref["image_grid_thw"]

    def setUp(self):
        self.ns["_predecoded_tls"].entry = None

    def _bind_processor(self, ip):
        self.ns["_ip"] = ip
        self.ns["_ps"] = ip.patch_size
        self.ns["_ms"] = ip.merge_size
        self.ns["_tps"] = ip.temporal_patch_size

    def test_load_processor_prefers_use_fast_and_falls_back(self):
        calls = []
        sentinel = object()

        def fake_from_pretrained(model_path, **kwargs):
            calls.append((model_path, dict(kwargs)))
            if kwargs.get("use_fast") is True and len(calls) == 1:
                return sentinel
            if kwargs.get("use_fast") is True:
                raise TypeError("use_fast unsupported")
            return "fallback-proc"

        with mock.patch.object(self.ns["AutoProcessor"], "from_pretrained", side_effect=fake_from_pretrained):
            self.assertIs(self.ns["_load_processor"]("/tmp/model-a"), sentinel)
            self.assertEqual(self.ns["_load_processor"]("/tmp/model-b"), "fallback-proc")

        self.assertEqual(calls[0], ("/tmp/model-a", {"use_fast": True}))
        self.assertEqual(calls[1], ("/tmp/model-b", {"use_fast": True}))
        self.assertEqual(calls[2], ("/tmp/model-b", {}))

    def test_image_preprocess_matches_qwen2vl_fast_processor(self):
        self._bind_processor(self.fast_ip)
        pv, thw, nH, nW = self.ns["_image_preprocess"](self.raw_jpeg, True)
        self.assertEqual(thw.tolist(), self.ref_thw.tolist())
        self.assertEqual((nH, nW), tuple(self.ref_thw[0, 1:].tolist()))
        self.assertEqual(pv.shape, self.ref_pv.shape)
        self.assertEqual(pv.dtype, self.ref_pv.dtype)
        self.assertTrue(torch.equal(pv, self.ref_pv))

    def test_image_preprocess_transformers5_resize_fallback_bit_identical(self):
        wrapped = _Transformers5LikeResizeWrapper(self.fast_ip)
        self._bind_processor(wrapped)
        pv, thw, nH, nW = self.ns["_image_preprocess"](self.raw_jpeg, True)
        self.assertEqual(thw.tolist(), self.ref_thw.tolist())
        self.assertEqual((nH, nW), tuple(self.ref_thw[0, 1:].tolist()))
        self.assertEqual(pv.shape, self.ref_pv.shape)
        self.assertTrue(torch.equal(pv, self.ref_pv))

    def test_image_preprocess_slow_processor_without_rescale_and_normalize(self):
        slow = _SlowProcessorStandIn(self.fast_ip)
        self._bind_processor(slow)
        pv, thw, nH, nW = self.ns["_image_preprocess"](self.raw_jpeg, True)
        self.assertEqual(thw.tolist(), self.ref_thw.tolist())
        self.assertEqual((nH, nW), tuple(self.ref_thw[0, 1:].tolist()))
        self.assertEqual(pv.shape, self.ref_pv.shape)
        self.assertEqual(pv.dtype, self.ref_pv.dtype)
        torch.testing.assert_close(pv, self.ref_pv, rtol=1e-5, atol=1e-5)

    def test_predecode_user_image_cpu_with_transformers5_signature(self):
        wrapped = _Transformers5LikeResizeWrapper(self.fast_ip)
        self._bind_processor(wrapped)
        data_url = "data:image/jpeg;base64," + base64.b64encode(self.raw_jpeg).decode("ascii")
        user_msg = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": "Step 0"},
            ],
        }
        pre = self.ns["_predecode_user_image_cpu"](user_msg)
        self.assertIsNotNone(pre)
        self.assertEqual(pre["image_wh"], (1280, 720))
        self.assertEqual(pre["t_cpu"].shape, (1, 3, pre["rh"], pre["rw"]))
        self.assertEqual(pre["t_cpu"].dtype, torch.uint8)
        self.ns["_predecoded_tls"].entry = pre
        pv, thw, _, _ = self.ns["_image_preprocess"](pre["raw"], True)
        self.assertEqual(thw.tolist(), self.ref_thw.tolist())
        self.assertTrue(torch.equal(pv, self.ref_pv))


if __name__ == "__main__":
    unittest.main()
