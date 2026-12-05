#!/usr/bin/env python3
"""Quantize LumineResearch/Lumine2(-EN) to W4A16 (INT4, sym, group_size=128) for SM80+ Marlin.

Designed for Google Colab (L4 24 GB / A100 40-80 GB) or any Linux CUDA host:
  1. Downloads/resolves the source checkpoint (default: LumineResearch/Lumine2-EN).
  2. Runs calibrated GPTQ (or AWQ) W4A16 quantization via ``llm-compressor``,
     protecting ViT, multimodal projector, embed_tokens, lm_head, MTP draft head,
     norms, and GDN small/gate parameters (in_proj_a, in_proj_b, conv1d, A_log, dt_bias)
     in BF16.
  3. Preserves any ``mtp.*`` (and missing protected) tensors from the source safetensors
     into ``model-mtp-bf16.safetensors`` and emits ``quant_config.json``.
  4. Validates special token IDs, tensor finiteness (no NaN/Inf), Marlin dimension
     alignment, checkpoint size breakdown, and optional dummy forward inference.
  5. Optionally copies the result to Google Drive or uploads to Hugging Face Hub.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Protected layers kept in BF16 for accuracy and Marlin alignment (e.g. N=32 in_proj_a/b).
IGNORE_PATTERNS: list[str] = [
    "lm_head",
    r"re:.*embed_tokens.*",
    r"re:^model\.visual\..*",
    r"re:^visual\..*",
    r"re:^mtp\..*",
    r"re:^model\.mtp\..*",
    r"re:.*linear_attn\.in_proj_[ab].*",
    r"re:.*conv1d.*",
    r"re:.*norm.*",
    r"re:.*A_log.*",
    r"re:.*dt_bias.*",
]

# Keep in sync with server/sash/special_tokens.py.
EXPECTED_SPECIAL_TOKENS: dict[str, int] = {
    "\n": 198,
    "<|im_end|>": 248046,
    "<|vision_start|>": 248053,
    "<|vision_end|>": 248054,
    "<|image_pad|>": 248056,
    "<think>": 248068,
    "</think>": 248069,
    "<|action_start|>": 248077,
    "<|action_end|>": 248078,
    "<|thought_start|>": 248080,
    "<|thought_end|>": 248081,
}

_PROTECTED_KEY_PREFIXES = (
    "mtp.",
    "model.mtp.",
    "model.visual.",
    "visual.",
)
_PROTECTED_EXACT_OR_SUBSTR = (
    "lm_head.weight",
    "embed_tokens.weight",
    "model.language_model.norm.weight",
    "linear_attn.in_proj_a.",
    "linear_attn.in_proj_b.",
    "conv1d.",
    "A_log",
    "dt_bias",
)


def _is_protected_tensor_key(key: str) -> bool:
    if key.startswith(_PROTECTED_KEY_PREFIXES):
        return True
    if any(tok in key for tok in _PROTECTED_EXACT_OR_SUBSTR):
        return True
    if "norm" in key.lower() and key.endswith((".weight", ".bias")):
        return True
    return False


def _synthetic_lumine2_texts() -> list[str]:
    """Synthetic Lumine2 thought + action calibration strings covering special tokens."""
    samples = [
        (
            "<|im_start|>system\nYou are an experienced PC game player.<|im_end|>\n"
            "<|im_start|>user\nMove forward and inspect the doorway.<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<|thought_start|>The corridor ahead is clear. I should hold W and adjust the camera slightly right.<|thought_end|>"
            "<|action_start|>12 -4 0<|action_sep|>W<|action_sep|>W<|action_sep|>W<|action_sep|>W<|action_sep|>W<|action_sep|>W Space<|action_end|><|im_end|>"
        ),
        (
            "<|im_start|>user\nEnemy spotted on the left, aim and fire.<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<|action_start|>-45 8 0<|action_sep|>A<|action_sep|>A LB<|action_sep|>LB<|action_sep|><|action_sep|>D<|action_sep|>D Shift<|action_end|><|im_end|>"
        ),
        (
            "<|im_start|>user\nOpen inventory and select item slot two.<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<|thought_start|>Need to open inventory with Tab and press Two.<|thought_end|>"
            "<|action_start|>0 0 0<|action_sep|>Tab<|action_sep|><|action_sep|>Two<|action_sep|><|action_sep|>Esc<|action_sep|><|action_end|><|im_end|>"
        ),
        (
            "<|im_start|>user\nSprint diagonally and jump over the obstacle.<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<|action_start|>6 0 0<|action_sep|>W D Shift<|action_sep|>W D Shift<|action_sep|>W D Shift Space<|action_sep|>W D<|action_sep|>W<|action_sep|><|action_end|><|im_end|>"
        ),
    ]
    return samples * 4  # 16 domain-specific calibration rows


def build_calibration_dataset(
    tokenizer: Any,
    dataset_name: str,
    num_samples: int,
    max_seq_len: int,
):
    """Build tokenized calibration Dataset combining Lumine2 format and general chat text."""
    from datasets import Dataset, load_dataset

    texts = _synthetic_lumine2_texts()
    remaining = max(0, num_samples - len(texts))
    if remaining > 0 and dataset_name:
        print(f"[calib] Streaming {remaining} samples from {dataset_name} ...", flush=True)
        try:
            ds_stream = load_dataset(dataset_name, split="train_sft", streaming=True)
        except Exception:
            ds_stream = load_dataset(dataset_name, split="train", streaming=True)

        for row in ds_stream:
            text = None
            if "messages" in row and isinstance(row["messages"], list):
                try:
                    text = tokenizer.apply_chat_template(
                        row["messages"], tokenize=False, add_generation_prompt=False
                    )
                except Exception:
                    text = "\n".join(
                        f"{m.get('role', 'user')}: {m.get('content', '')}"
                        for m in row["messages"]
                    )
            elif "text" in row and isinstance(row["text"], str):
                text = row["text"]
            elif "conversations" in row and isinstance(row["conversations"], list):
                text = "\n".join(str(x.get("value", "")) for x in row["conversations"])

            if text and text.strip():
                texts.append(text)
                if len(texts) >= num_samples:
                    break

    texts = texts[:num_samples]
    print(f"[calib] Tokenizing {len(texts)} calibration samples (max_seq_len={max_seq_len}) ...", flush=True)

    tokenized = [
        tokenizer(
            t,
            padding=False,
            max_length=max_seq_len,
            truncation=True,
            add_special_tokens=False,
        )
        for t in texts
    ]
    return Dataset.from_list(
        [
            {
                "input_ids": item["input_ids"],
                "attention_mask": item["attention_mask"],
            }
            for item in tokenized
            if len(item["input_ids"]) >= 8
        ]
    )


def _resolve_source_dir(model_id: str, revision: str | None, local_files_only: bool) -> Path:
    p = Path(model_id)
    if p.exists() and (p / "config.json").is_file():
        return p.resolve()
    from huggingface_hub import snapshot_download

    print(f"[download] Resolving {model_id} (revision={revision}) ...", flush=True)
    local_dir = snapshot_download(
        repo_id=model_id,
        revision=revision,
        local_files_only=local_files_only,
    )
    return Path(local_dir).resolve()


def _build_llmcompressor_recipe(method: str, group_size: int):
    """Build GPTQ or AWQ W4A16 (INT4, symmetric, group_size) modifier."""
    try:
        from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
        config_groups = {
            "group_0": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(
                    num_bits=4,
                    type="int",
                    symmetric=True,
                    strategy="group",
                    group_size=group_size,
                ),
            )
        }
        scheme_kwargs: dict[str, Any] = {"config_groups": config_groups}
    except Exception:
        if group_size != 128:
            raise RuntimeError(
                f"Cannot set custom group_size={group_size}: compressed_tensors QuantizationScheme unavailable"
            )
        scheme_kwargs = {"scheme": "W4A16"}

    if method == "gptq":
        from llmcompressor.modifiers.quantization import GPTQModifier

        return GPTQModifier(
            targets="Linear",
            ignore=IGNORE_PATTERNS,
            dampening_frac=0.01,
            **scheme_kwargs,
        )
    if method == "awq":
        from llmcompressor.modifiers.awq import AWQModifier

        return AWQModifier(
            targets="Linear",
            ignore=IGNORE_PATTERNS,
            **scheme_kwargs,
        )
    raise ValueError(f"Unsupported quantization method: {method!r} (use 'gptq' or 'awq')")


def _list_safetensors(directory: Path) -> list[Path]:
    return sorted(
        p for p in directory.glob("*.safetensors")
        if p.is_file() and not p.name.startswith("._")
    )


def _merge_config_json(source_dir: Path, output_dir: Path) -> bool:
    """Ensure sash-required fields from source config.json are preserved in output_dir."""
    src_cfg_path = source_dir / "config.json"
    dst_cfg_path = output_dir / "config.json"
    if not src_cfg_path.is_file():
        return False
    src_cfg = json.loads(src_cfg_path.read_text(encoding="utf-8"))
    dst_cfg = json.loads(dst_cfg_path.read_text(encoding="utf-8")) if dst_cfg_path.is_file() else {}
    for key, val in src_cfg.items():
        if key not in dst_cfg:
            dst_cfg[key] = val
    dst_cfg_path.write_text(json.dumps(dst_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return bool(src_cfg.get("tie_word_embeddings", False))


def preserve_extra_tensors_and_write_quant_config(
    source_dir: Path,
    output_dir: Path,
    *,
    source_model_id: str,
    method: str,
    group_size: int,
) -> dict[str, Any]:
    """Preserve mtp.* and any missing protected BF16 tensors, update index, write quant_config.json."""
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)

    src_shards = _list_safetensors(source_dir)
    if not src_shards:
        raise FileNotFoundError(f"No .safetensors files found in source_dir={source_dir}")

    src_key_to_shard: dict[str, Path] = {}
    for shard in src_shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                src_key_to_shard[k] = shard

    extra_shard_name = "model-mtp-bf16.safetensors"
    out_shards = [p for p in _list_safetensors(output_dir) if p.name != extra_shard_name]
    out_key_to_shard: dict[str, str] = {}
    for shard in out_shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                out_key_to_shard[k] = shard.name

    missing_protected: list[str] = [
        k for k in sorted(src_key_to_shard)
        if k not in out_key_to_shard and _is_protected_tensor_key(k)
    ]

    if missing_protected:
        print(
            f"[preserve] Copying {len(missing_protected)} missing protected/MTP tensors "
            f"from source checkpoint into {extra_shard_name} ...",
            flush=True,
        )
        tensors_to_save: dict[str, torch.Tensor] = {}
        by_shard: dict[Path, list[str]] = {}
        for k in missing_protected:
            by_shard.setdefault(src_key_to_shard[k], []).append(k)
        for shard, keys in by_shard.items():
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                for k in keys:
                    t = f.get_tensor(k)
                    if t.is_floating_point() and t.dtype != torch.bfloat16:
                        t = t.to(torch.bfloat16)
                    tensors_to_save[k] = t.contiguous()
                    out_key_to_shard[k] = extra_shard_name
        save_file(tensors_to_save, str(output_dir / extra_shard_name))
        del tensors_to_save
        gc.collect()
    else:
        extra_path = output_dir / extra_shard_name
        if extra_path.exists():
            extra_path.unlink()

    # Rebuild / update model.safetensors.index.json whenever multiple shards exist or index exists.
    all_out_shards = _list_safetensors(output_dir)
    index_path = output_dir / "model.safetensors.index.json"
    if len(all_out_shards) > 1 or index_path.exists():
        total_size = 0
        weight_map: dict[str, str] = {}
        for shard in all_out_shards:
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                for k in f.keys():
                    weight_map[k] = shard.name
                    t = f.get_tensor(k)
                    total_size += t.numel() * t.element_size()
        index_obj = {
            "metadata": {"total_size": total_size},
            "weight_map": dict(sorted(weight_map.items())),
        }
        index_path.write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")

    tie_cfg = _merge_config_json(source_dir, output_dir)
    lm_head_present = "lm_head.weight" in src_key_to_shard
    lm_head_tied = bool(tie_cfg or not lm_head_present)

    # Scan final output shards to build quant_config.json metadata and size breakdown.
    w4a16_bytes = 0
    bf16_bytes = 0
    quantized_modules: set[str] = set()
    for shard in all_out_shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                nbytes = t.numel() * t.element_size()
                if k.endswith(".weight_packed"):
                    quantized_modules.add(k[: -len(".weight_packed")])
                    w4a16_bytes += nbytes
                elif k.endswith(".qweight"):
                    quantized_modules.add(k[: -len(".qweight")])
                    w4a16_bytes += nbytes
                elif k.endswith((
                    ".weight_scale",
                    ".weight_shape",
                    ".weight_zero_point",
                    ".scales",
                    ".qzeros",
                    ".g_idx",
                )):
                    w4a16_bytes += nbytes
                else:
                    bf16_bytes += nbytes

    total_bytes = w4a16_bytes + bf16_bytes
    quant_config = {
        "quant_method": "w4a16_marlin",
        "calibration_method": method,
        "format": "compressed_tensors_pack_quantized",
        "bits": 4,
        "group_size": group_size,
        "sym": True,
        "zero_point": 8,
        "pack_axis": "k",
        "activation_dtype": "bfloat16",
        "source_model": source_model_id,
        "lm_head_tied": lm_head_tied,
        "preserved_extra_tensors": len(missing_protected),
        "protected_prefixes": [
            "model.visual.",
            "mtp.",
            "model.language_model.embed_tokens",
            "lm_head",
            "linear_attn.in_proj_a",
            "linear_attn.in_proj_b",
            "conv1d",
            "A_log",
            "dt_bias",
            "norm",
        ],
        "quantized_modules_count": len(quantized_modules),
        "quantized_modules": sorted(quantized_modules),
        "size_gb_breakdown": {
            "w4a16_gb": round(w4a16_bytes / (1024 ** 3), 4),
            "bf16_protected_gb": round(bf16_bytes / (1024 ** 3), 4),
            "total_gb": round(total_bytes / (1024 ** 3), 4),
        },
    }
    (output_dir / "quant_config.json").write_text(
        json.dumps(quant_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return quant_config


def verify_checkpoint(
    output_dir: Path,
    *,
    group_size: int = 128,
    check_tokenizer: bool = True,
    require_mtp: bool = True,
) -> dict[str, Any]:
    """Verify tensor finiteness, Marlin alignment, protected BF16 layers, and special tokens."""
    output_dir = Path(output_dir)
    qcfg_path = output_dir / "quant_config.json"
    cfg_path = output_dir / "config.json"
    if not qcfg_path.is_file():
        raise FileNotFoundError(f"Missing quant_config.json in {output_dir}")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {output_dir}")

    qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))
    shards = _list_safetensors(output_dir)
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {output_dir}")

    all_keys: set[str] = set()
    packed_shapes: dict[str, tuple[int, ...]] = {}
    scale_shapes: dict[str, tuple[int, ...]] = {}
    non_finite: list[str] = []
    unexpected_quantized: list[str] = []

    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                all_keys.add(k)
                t = f.get_tensor(k)
                if t.is_floating_point() and not torch.isfinite(t).all():
                    non_finite.append(k)
                if k.endswith(".weight_packed"):
                    mod = k[: -len(".weight_packed")]
                    packed_shapes[mod] = tuple(t.shape)
                    if _is_protected_tensor_key(k):
                        unexpected_quantized.append(k)
                elif k.endswith(".weight_scale"):
                    mod = k[: -len(".weight_scale")]
                    scale_shapes[mod] = tuple(t.shape)

    if non_finite:
        raise RuntimeError(f"Non-finite (NaN/Inf) tensors detected: {non_finite[:10]}")
    if unexpected_quantized:
        raise RuntimeError(f"Protected tensors were unexpectedly quantized: {unexpected_quantized[:10]}")
    if not packed_shapes:
        raise RuntimeError("No quantized .weight_packed tensors found in output checkpoint")

    for mod, pshape in packed_shapes.items():
        if mod not in scale_shapes:
            raise RuntimeError(f"Missing .weight_scale for quantized module {mod}")
        if len(pshape) != 2:
            raise RuntimeError(f"Expected 2D weight_packed for {mod}, got {pshape}")
        out_features, k_packed = pshape
        in_features = k_packed * 8
        if out_features % 64 != 0:
            raise RuntimeError(f"Marlin alignment error for {mod}: N={out_features} not divisible by 64")
        if in_features % group_size != 0:
            raise RuntimeError(
                f"Marlin group alignment error for {mod}: K={in_features} not divisible by {group_size}"
            )

    if require_mtp and not any(k.startswith("mtp.") for k in all_keys):
        raise RuntimeError("Missing mtp.* draft head weights in output checkpoint")

    token_check = "skipped"
    if check_tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(output_dir), local_files_only=True)
        wrong: list[str] = []
        for text, expected_id in EXPECTED_SPECIAL_TOKENS.items():
            if text == "\n":
                actual = tok.encode(text, add_special_tokens=False)
                actual_id = actual[0] if len(actual) == 1 else actual
            else:
                actual_id = tok.convert_tokens_to_ids(text)
            if actual_id != expected_id:
                wrong.append(f"{text!r}: expected {expected_id}, got {actual_id}")
        if wrong:
            raise RuntimeError("Special token mismatch: " + "; ".join(wrong))
        token_check = "passed"

    report = {
        "total_tensors": len(all_keys),
        "quantized_modules": len(packed_shapes),
        "has_mtp": any(k.startswith("mtp.") for k in all_keys),
        "has_visual": any(k.startswith("model.visual.") for k in all_keys),
        "special_tokens": token_check,
        "size_gb_breakdown": qcfg.get("size_gb_breakdown"),
    }
    print(f"[verify] Checkpoint verification passed: {json.dumps(report)}", flush=True)
    return report


def run_dummy_inference(output_dir: Path) -> None:
    """Load the quantized HF checkpoint and verify finite logits on a dummy prompt."""
    if not torch.cuda.is_available():
        print("[infer] CUDA not available; skipping GPU dummy inference check.", flush=True)
        return
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    print("[infer] Running dummy forward sanity check on GPU ...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(output_dir), local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(output_dir),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    model.eval()
    prompt = (
        "<|im_start|>user\nLook ahead and move forward.<|im_end|>\n"
        "<|im_start|>assistant\n<|thought_start|>Checking path.<|thought_end|><|action_start|>"
    )
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model(**inputs)
        logits = out.logits
        if not torch.isfinite(logits).all():
            raise RuntimeError("Dummy inference produced NaN/Inf logits!")
        next_id = int(logits[0, -1].argmax().item())
        next_tok = tok.decode([next_id])
        print(
            f"[infer] Dummy forward OK: logits shape={tuple(logits.shape)}, "
            f"argmax={next_id} ({next_tok!r})",
            flush=True,
        )
    del model
    gc.collect()
    torch.cuda.empty_cache()


def quantize_model(args: argparse.Namespace) -> None:
    from llmcompressor import oneshot
    from transformers import AutoModelForImageTextToText, AutoProcessor

    source_dir = _resolve_source_dir(args.model_id, args.revision, args.local_files_only)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[load] Loading processor and BF16 model from {source_dir} ...", flush=True)
    processor = AutoProcessor.from_pretrained(str(source_dir), local_files_only=True)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    model = AutoModelForImageTextToText.from_pretrained(
        str(source_dir),
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        local_files_only=True,
    )

    calib_ds = build_calibration_dataset(
        tokenizer=tokenizer,
        dataset_name=args.calibration_dataset,
        num_samples=args.num_samples,
        max_seq_len=args.max_seq_len,
    )

    recipe = _build_llmcompressor_recipe(args.method, args.group_size)
    print(
        f"[quantize] Running llm-compressor oneshot ({args.method}, W4A16 sym, "
        f"group_size={args.group_size}, samples={len(calib_ds)}) ...",
        flush=True,
    )
    oneshot(
        model=model,
        dataset=calib_ds,
        recipe=recipe,
        max_seq_length=args.max_seq_len,
        num_calibration_samples=len(calib_ds),
        pipeline="sequential",
    )

    print(f"[save] Saving quantized checkpoint (save_compressed=True) to {output_dir} ...", flush=True)
    model.save_pretrained(str(output_dir), save_compressed=True)
    processor.save_pretrained(str(output_dir))
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    qcfg = preserve_extra_tensors_and_write_quant_config(
        source_dir,
        output_dir,
        source_model_id=args.model_id,
        method=args.method,
        group_size=args.group_size,
    )
    print(f"[quant_config] {json.dumps(qcfg['size_gb_breakdown'])}", flush=True)

    verify_checkpoint(output_dir, group_size=args.group_size, check_tokenizer=True, require_mtp=True)

    if not args.skip_dummy_infer:
        run_dummy_inference(output_dir)

    if args.drive_dir:
        drive_dst = Path(args.drive_dir)
        print(f"[drive] Copying checkpoint to {drive_dst} ...", flush=True)
        if drive_dst.exists():
            shutil.rmtree(drive_dst)
        shutil.copytree(output_dir, drive_dst)
        print(f"[drive] Saved to {drive_dst}", flush=True)

    if args.hf_repo:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        api = HfApi(token=token)
        api.create_repo(repo_id=args.hf_repo, exist_ok=True, private=True)
        print(f"[hub] Uploading {output_dir} to {args.hf_repo} ...", flush=True)
        api.upload_folder(
            folder_path=str(output_dir),
            repo_id=args.hf_repo,
            commit_message=f"Add Lumine2 W4A16 ({args.method}, gs={args.group_size}) checkpoint",
        )
        print(f"[hub] Upload complete: https://huggingface.co/{args.hf_repo}", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-id",
        default="LumineResearch/Lumine2-EN",
        help="HF repo ID or local path (default: LumineResearch/Lumine2-EN)",
    )
    parser.add_argument("--revision", default=None, help="Optional HF model revision/SHA")
    parser.add_argument(
        "--output-dir",
        default="/content/lumine2-en-w4a16",
        help="Output directory for quantized safetensors + quant_config.json",
    )
    parser.add_argument("--method", choices=("gptq", "awq"), default="gptq")
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument(
        "--calibration-dataset",
        default="HuggingFaceH4/ultrachat_200k",
        help="Streaming HF dataset for calibration (pass '' to use synthetic prompts only)",
    )
    parser.add_argument("--drive-dir", default=None, help="Optional Google Drive destination path")
    parser.add_argument("--hf-repo", default=None, help="Optional HF Hub repo ID for upload")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--skip-dummy-infer", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    quantize_model(parse_args())
