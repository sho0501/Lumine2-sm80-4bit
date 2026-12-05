#!/usr/bin/env python3
"""High-precision / low-VRAM W4A16 quantizer for LumineResearch/Lumine2(-EN).

Designed for Google Colab (L4 24 GB / A100 40-80 GB) or any Linux CUDA host:
  1. Downloads/resolves the source checkpoint (default: LumineResearch/Lumine2-EN).
  2. Builds game-action-format calibration samples (256-512 samples @ ~2048 tokens)
     covering Adaptive Thinking (<|thought_start|>...<|thought_end|>) and SASH
     Action blocks (<|action_start|>dx dy wheel<|action_sep|>...<|action_end|>),
     sampling from ``LumineResearch/Lumine2-data`` when available and falling back to
     multi-turn trajectories built with the official game system prompt.
  3. Runs ``awq``, ``smoothquant-gptq``, or ``gptq`` W4A16 quantization (``group_size=64``
     or ``128``) via ``llm-compressor``, protecting Vision Encoder, multimodal projector,
     embed_tokens, lm_head, MTP draft head, norms, GDN small parameters, and optionally
     the first K + last K Transformer layers in BF16.
  4. Optionally quantizes ViT linear weights to per-channel W8A16 (INT8) via ``--vit-8bit``
     for 8-12 GB VRAM GPUs.
  5. Preserves ``mtp.*`` / protected BF16 tensors, emits ``quant_config.json``, and
     validates finiteness, Marlin alignment, and special token IDs.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Base protected layers kept in BF16 for accuracy and Marlin alignment (e.g. N=32 in_proj_a/b).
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
_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")

_VIT_W8_PREFIX_PATTERNS = (
    re.compile(r"^model\.visual\.blocks\.\d+\.attn\.(?:qkv|proj)\.weight$"),
    re.compile(r"^model\.visual\.blocks\.\d+\.mlp\.linear_fc[12]\.weight$"),
    re.compile(r"^model\.visual\.merger\.linear_fc[12]\.weight$"),
)


def compute_protected_edge_layers(num_hidden_layers: int, protect_edge_layers: int) -> list[int]:
    """Return sorted layer indices to keep in BF16 (first K + last K)."""
    if protect_edge_layers <= 0 or num_hidden_layers <= 0:
        return []
    if protect_edge_layers * 2 >= num_hidden_layers:
        return list(range(num_hidden_layers))
    head = list(range(protect_edge_layers))
    tail = list(range(num_hidden_layers - protect_edge_layers, num_hidden_layers))
    return sorted(set(head + tail))


def build_ignore_patterns(num_hidden_layers: int, protect_edge_layers: int) -> tuple[list[str], list[int]]:
    """Return (llm-compressor ignore patterns, protected layer indices)."""
    patterns = list(IGNORE_PATTERNS)
    protected = compute_protected_edge_layers(num_hidden_layers, protect_edge_layers)
    for idx in protected:
        patterns.append(rf"re:^model\.language_model\.layers\.{idx}\..*")
        patterns.append(rf"re:^model\.layers\.{idx}\..*")
    return patterns, protected


def _is_protected_tensor_key(key: str, protected_layers: tuple[int, ...] | list[int] = ()) -> bool:
    if key.startswith(_PROTECTED_KEY_PREFIXES):
        return True
    if any(tok in key for tok in _PROTECTED_EXACT_OR_SUBSTR):
        return True
    if "norm" in key.lower() and key.endswith((".weight", ".bias")):
        return True
    if protected_layers:
        m = _LAYER_IDX_RE.search(key)
        if m and int(m.group(1)) in protected_layers:
            return True
    return False


def _load_official_system_prompt() -> str:
    prompt_path = Path(__file__).resolve().parents[1] / "server" / "sash" / "assets" / "default_prompt.txt"
    if prompt_path.is_file():
        raw = prompt_path.read_text(encoding="utf-8")
        return (
            raw.replace("<thinking_mode>", "Adaptive Thinking")
            .replace("<instruction>", "Explore the world, follow objectives, and handle combat smoothly.")
            .strip()
        )
    return (
        "You are an experienced PC game player observing 720p gameplay at 5 Hz and emitting "
        "6 keyboard/mouse actions per 200ms chunk (30 Hz). Think concisely inside <|thought_start|>...<|thought_end|> "
        "only when strategic planning is needed, then output <|action_start|>dx dy wheel<|action_sep|>k0...<|action_end|>."
    )


def _build_lumine2_gameplay_texts(num_samples: int, max_seq_len: int, seed: int = 42) -> list[str]:
    """Generate realistic multi-turn Lumine 2 game trajectories up to ~max_seq_len tokens."""
    rng = random.Random(seed)
    sys_prompt = _load_official_system_prompt()

    thoughts = [
        "The corridor opens into a courtyard with two patrols on the right. I should sprint forward and duck behind cover before aiming.",
        "The objective marker is 45m northeast up the stairwell. Turn camera right, jump over the railing, and interact with the console.",
        "Boss windup animation started. Dodge sideways with Shift+A, reset camera center, then counterattack with heavy strike.",
        "Health is low and inventory slot Two holds a medkit. Open quick menu briefly or trigger Two while strafing.",
        "Dialogue prompt appeared on screen. Stop movement, center cursor slightly downward, and press E to advance conversation.",
        "Enemy sniper laser detected from upper catwalk. Strafe diagonally left with W+A+Shift and align vertical aim upward.",
        "Puzzle runes match the wall mural left-to-right. Step onto the pressure plate and hold F for two ticks.",
        "Vehicle speed is too high before the hairpin turn. Release W, tap S+D, and adjust steering smoothly.",
    ]
    user_obs = [
        "720p frame at t={t:.1f}s: urban street ahead, objective marker {d}m at bearing {b} deg.",
        "720p frame at t={t:.1f}s: indoor hallway with locked door, interaction prompt [E] visible.",
        "720p frame at t={t:.1f}s: active combat encounter, stamina 72%, enemy flanking from {side}.",
        "720p frame at t={t:.1f}s: open terrain traversal, cliff edge nearby, sprint active.",
        "720p frame at t={t:.1f}s: tactical map / equipment overlay active, cursor near slot {slot}.",
    ]
    key_combos = [
        "W", "W Shift", "W D", "W A", "W D Shift", "W A Shift", "W Space",
        "LB", "W LB", "RB", "A LB", "D", "S", "E", "F", "R", "Tab",
        "Two", "Esc", "Control", "", "W Shift Space", "Q", "Three",
    ]
    turns_per_sample = max(8, min(28, max_seq_len // 90))

    samples: list[str] = []
    for s_idx in range(num_samples):
        parts = [f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"]
        # First turn includes a realistic vision placeholder span matching Qwen3.5-VL prompts.
        for turn in range(turns_per_sample):
            obs = rng.choice(user_obs).format(
                t=0.2 * turn,
                d=rng.randint(5, 180),
                b=rng.randint(-120, 120),
                side=rng.choice(("left", "right", "rear-left", "upper balcony")),
                slot=rng.choice(("One", "Two", "Three", "Four")),
            )
            vis_prefix = "<|vision_start|><|image_pad|><|vision_end|>" if (turn == 0 or turn % 4 == 0) else ""
            parts.append(f"<|im_start|>user\n{vis_prefix}{obs}<|im_end|>\n")

            dx = rng.choice((-90, -45, -20, -8, -3, 0, 3, 8, 18, 42, 85))
            dy = rng.choice((-30, -12, -4, 0, 4, 10, 24))
            wheel = rng.choice((0, 0, 0, 0, 1, -1))
            chunks = [rng.choice(key_combos) for _ in range(6)]
            thought_prefix = (
                f"<|thought_start|>{rng.choice(thoughts)}<|thought_end|>"
                if (turn == 0 or (turn + s_idx) % 7 == 0)
                else ""
            )
            action_block = f"<|action_start|>{dx} {dy} {wheel}<|action_sep|>" + "<|action_sep|>".join(chunks) + "<|action_end|>"
            parts.append(f"<|im_start|>assistant\n{thought_prefix}{action_block}<|im_end|>\n")
        samples.append("".join(parts))
    return samples


def _extract_row_text(row: dict[str, Any], tokenizer: Any) -> str | None:
    if "messages" in row and isinstance(row["messages"], list):
        try:
            return tokenizer.apply_chat_template(
                row["messages"], tokenize=False, add_generation_prompt=False
            )
        except Exception:
            return "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}" for m in row["messages"]
            )
    if "conversations" in row and isinstance(row["conversations"], list):
        return "\n".join(str(x.get("value", "")) for x in row["conversations"])
    if "text" in row and isinstance(row["text"], str):
        return row["text"]
    if "action" in row:
        thought = str(row.get("thought") or "").strip()
        action = str(row.get("action") or "").strip()
        if action:
            t_blk = f"<|thought_start|>{thought}<|thought_end|>" if thought else ""
            a_blk = action if "<|action_start|>" in action else f"<|action_start|>{action}<|action_end|>"
            return (
                "<|im_start|>user\nObserve frame and decide next action.<|im_end|>\n"
                f"<|im_start|>assistant\n{t_blk}{a_blk}<|im_end|>"
            )
    return None


def build_calibration_dataset(
    tokenizer: Any,
    dataset_name: str,
    num_samples: int,
    max_seq_len: int,
    calib_source: str = "auto",
):
    """Build tokenized calibration Dataset tuned for Lumine 2's gameplay distribution."""
    from datasets import Dataset, load_dataset

    texts: list[str] = []

    if calib_source in ("auto", "lumine2-data"):
        lumine_ds = "LumineResearch/Lumine2-data"
        print(f"[calib] Trying Lumine 2 gameplay dataset ({lumine_ds}) ...", flush=True)
        try:
            ds_stream = load_dataset(lumine_ds, split="train", streaming=True)
            for row in ds_stream:
                txt = _extract_row_text(row, tokenizer)
                if txt and txt.strip():
                    texts.append(txt)
                    if len(texts) >= num_samples:
                        break
        except Exception as exc:
            print(
                f"[calib] Skipping {lumine_ds} ({exc}); generating Lumine 2 trajectory samples instead.",
                flush=True,
            )

    if calib_source == "chat" and dataset_name and len(texts) < num_samples:
        synth_count = min(64, max(16, num_samples // 4))
        texts.extend(_build_lumine2_gameplay_texts(synth_count, max_seq_len=max_seq_len))
        print(f"[calib] Streaming {num_samples - len(texts)} chat samples from {dataset_name} ...", flush=True)
        try:
            try:
                ds_stream = load_dataset(dataset_name, split="train_sft", streaming=True)
            except Exception:
                ds_stream = load_dataset(dataset_name, split="train", streaming=True)
            for row in ds_stream:
                txt = _extract_row_text(row, tokenizer)
                if txt and txt.strip():
                    texts.append(txt)
                    if len(texts) >= num_samples:
                        break
        except Exception as exc:
            print(f"[calib] Chat dataset fallback ({exc})", flush=True)

    if len(texts) < num_samples:
        remaining = num_samples - len(texts)
        print(
            f"[calib] Generating {remaining} Lumine 2 gameplay-action calibration trajectories "
            f"(target seq_len~{max_seq_len}) ...",
            flush=True,
        )
        texts.extend(_build_lumine2_gameplay_texts(remaining, max_seq_len=max_seq_len))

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
    rows = [
        {
            "input_ids": item["input_ids"],
            "attention_mask": item["attention_mask"],
        }
        for item in tokenized
        if len(item["input_ids"]) >= 8
    ]
    if rows:
        lengths = [len(r["input_ids"]) for r in rows]
        print(
            f"[calib] Tokenized {len(rows)} samples: min={min(lengths)}, "
            f"mean={sum(lengths) // len(lengths)}, max={max(lengths)} tokens",
            flush=True,
        )
    return Dataset.from_list(rows)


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


def _build_llmcompressor_recipe(method: str, group_size: int, ignore_patterns: list[str]):
    """Build AWQ, SmoothQuant+GPTQ, or GPTQ W4A16 (INT4, symmetric, group_size) recipe."""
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
            ignore=ignore_patterns,
            dampening_frac=0.01,
            **scheme_kwargs,
        )
    if method == "smoothquant-gptq":
        from llmcompressor.modifiers.quantization import GPTQModifier
        from llmcompressor.modifiers.smoothquant import SmoothQuantModifier

        return [
            SmoothQuantModifier(smoothing_strength=0.5, ignore=ignore_patterns),
            GPTQModifier(
                targets="Linear",
                ignore=ignore_patterns,
                dampening_frac=0.01,
                **scheme_kwargs,
            ),
        ]
    if method == "awq":
        from llmcompressor.modifiers.awq import AWQModifier

        return AWQModifier(
            targets="Linear",
            ignore=ignore_patterns,
            **scheme_kwargs,
        )
    raise ValueError(f"Unsupported quantization method: {method!r} (use 'awq', 'smoothquant-gptq', or 'gptq')")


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


def _is_vit_w8_target(key: str) -> bool:
    return any(pat.match(key) for pat in _VIT_W8_PREFIX_PATTERNS)


def _is_lm_head_w8_target(key: str) -> bool:
    return key == "lm_head.weight"


def _is_embed_w8_target(key: str) -> bool:
    return key in ("model.language_model.embed_tokens.weight", "embed_tokens.weight")


def quantize_extra_modules_to_w8a16(
    output_dir: Path,
    *,
    vit_8bit: bool = False,
    lm_head_8bit: bool = False,
    embed_8bit: bool = False,
) -> dict[str, int]:
    """Post-quantize selected non-LLM-body weights in output shards to symmetric per-channel INT8."""
    output_dir = Path(output_dir)
    counts = {"vit": 0, "lm_head": 0, "embed": 0}
    if not (vit_8bit or lm_head_8bit or embed_8bit):
        return counts

    for shard in _list_safetensors(output_dir):
        tensors: dict[str, torch.Tensor] = {}
        shard_changed = False
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                hit_kind = None
                if vit_8bit and _is_vit_w8_target(k):
                    hit_kind = "vit"
                elif lm_head_8bit and _is_lm_head_w8_target(k):
                    hit_kind = "lm_head"
                elif embed_8bit and _is_embed_w8_target(k):
                    hit_kind = "embed"

                if hit_kind is not None:
                    prefix = k[: -len(".weight")]
                    w_f = t.float()
                    scale = w_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                    w_q = (w_f / scale).round().clamp(-127, 127).to(torch.int8).contiguous()
                    tensors[f"{prefix}.weight_int8"] = w_q
                    tensors[f"{prefix}.weight_scale"] = scale.to(torch.bfloat16).contiguous()
                    counts[hit_kind] += 1
                    shard_changed = True
                else:
                    tensors[k] = t.clone()
        if shard_changed:
            tmp_shard = shard.with_suffix(".safetensors.tmp")
            save_file(tensors, str(tmp_shard))
            os.replace(tmp_shard, shard)
        del tensors
        gc.collect()
    print(f"[w8a16] Post-quantized modules to symmetric INT8: {counts}", flush=True)
    return counts


def preserve_extra_tensors_and_write_quant_config(
    source_dir: Path,
    output_dir: Path,
    *,
    source_model_id: str,
    method: str,
    group_size: int,
    preset: str = "standard",
    calib_source: str = "auto",
    protected_layers: list[int] | tuple[int, ...] = (),
    vit_8bit: bool = False,
    lm_head_8bit: bool = False,
    embed_8bit: bool = False,
) -> dict[str, Any]:
    """Preserve mtp.* and protected BF16 tensors, apply optional W8A16, write quant_config.json."""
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
        if k not in out_key_to_shard and _is_protected_tensor_key(k, protected_layers)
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

    w8_counts = quantize_extra_modules_to_w8a16(
        output_dir,
        vit_8bit=vit_8bit,
        lm_head_8bit=lm_head_8bit,
        embed_8bit=embed_8bit,
    )
    vit_w8_count = w8_counts["vit"]
    lm_head_w8_count = w8_counts["lm_head"]
    embed_w8_count = w8_counts["embed"]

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

    w4a16_bytes = 0
    w8a16_extra_bytes = 0
    bf16_bytes = 0
    quantized_modules: set[str] = set()
    w8_prefixes: set[str] = set()
    for shard in all_out_shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith(".weight_int8"):
                    w8_prefixes.add(k[: -len(".weight_int8")])

    for shard in all_out_shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                nbytes = t.numel() * t.element_size()
                if k.endswith(".weight_int8"):
                    w8a16_extra_bytes += nbytes
                elif k.endswith(".weight_scale") and k[: -len(".weight_scale")] in w8_prefixes:
                    w8a16_extra_bytes += nbytes
                elif k.endswith(".weight_packed"):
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

    total_bytes = w4a16_bytes + w8a16_extra_bytes + bf16_bytes
    quant_config = {
        "quant_method": "w4a16_marlin",
        "preset": preset,
        "calibration_method": method,
        "calibration_source": calib_source,
        "format": "compressed_tensors_pack_quantized",
        "bits": 4,
        "group_size": group_size,
        "sym": True,
        "zero_point": 8,
        "pack_axis": "k",
        "activation_dtype": "bfloat16",
        "vit_quant": "w8a16" if vit_w8_count > 0 else "bf16",
        "vit_w8a16_modules_count": vit_w8_count,
        "lm_head_quant": "w8a16" if lm_head_w8_count > 0 else "bf16",
        "embed_quant": "w8a16" if embed_w8_count > 0 else "bf16",
        "embed_tokens_cpu_default": bool(preset == "ultra-light" or embed_w8_count > 0),
        "protected_layers": list(protected_layers),
        "source_model": source_model_id,
        "lm_head_tied": lm_head_tied,
        "preserved_extra_tensors": len(missing_protected),
        "protected_prefixes": [
            "model.visual." + (" (W8A16 linears)" if vit_w8_count > 0 else ""),
            "mtp.",
            "model.language_model.embed_tokens" + (" (INT8/CPU-default)" if embed_w8_count > 0 else ""),
            "lm_head" + (" (W8A16 INT8)" if lm_head_w8_count > 0 else ""),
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
            "w8a16_extra_gb": round(w8a16_extra_bytes / (1024 ** 3), 4),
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
    protected_layers: tuple[int, ...] | list[int] = (),
) -> dict[str, Any]:
    """Verify tensor finiteness, Marlin alignment, protected layers, and special tokens."""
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
    w8_shapes: dict[str, tuple[int, ...]] = {}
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
                    if _is_protected_tensor_key(k, protected_layers):
                        unexpected_quantized.append(k)
                elif k.endswith(".weight_int8"):
                    mod = k[: -len(".weight_int8")]
                    w8_shapes[mod] = tuple(t.shape)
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

    for mod, wshape in w8_shapes.items():
        if mod not in scale_shapes:
            raise RuntimeError(f"Missing .weight_scale for W8A16 module {mod}")
        if tuple(scale_shapes[mod]) != (wshape[0], 1):
            raise RuntimeError(f"W8A16 scale shape mismatch for {mod}: {scale_shapes[mod]} vs ({wshape[0]}, 1)")

    if require_mtp and not any(k.startswith("mtp.") for k in all_keys):
        raise RuntimeError("Missing mtp.* draft head weights in output checkpoint")

    token_check = "skipped"
    if check_tokenizer:
        tok = _load_tokenizer_compat(output_dir)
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
        "vit_w8a16_modules": len(w8_shapes),
        "protected_layers": list(protected_layers),
        "has_mtp": any(k.startswith("mtp.") for k in all_keys),
        "has_visual": any(k.startswith("model.visual.") for k in all_keys),
        "special_tokens": token_check,
        "size_gb_breakdown": qcfg.get("size_gb_breakdown"),
    }
    print(f"[verify] Checkpoint verification passed: {json.dumps(report)}", flush=True)
    return report


def _load_tokenizer_compat(model_dir: Path):
    """Load AutoTokenizer safely even when tokenizer_config has extra_special_tokens as a list."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    except AttributeError as exc:
        if "keys" not in str(exc):
            raise
        return AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=True, extra_special_tokens={}
        )


def _load_processor_compat(model_dir: Path):
    """Load (processor_or_none, tokenizer) handling transformers extra_special_tokens list-vs-dict."""
    from transformers import AutoProcessor

    try:
        proc = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
        return proc, tok
    except AttributeError as exc:
        if "keys" not in str(exc):
            raise
        tok = _load_tokenizer_compat(model_dir)
        return None, tok


def run_dummy_inference(output_dir: Path) -> None:
    """Load the quantized HF checkpoint and verify finite logits on a dummy prompt."""
    if not torch.cuda.is_available():
        print("[infer] CUDA not available; skipping GPU dummy inference check.", flush=True)
        return
    from transformers import AutoModelForImageTextToText

    print("[infer] Running dummy forward sanity check on GPU ...", flush=True)
    tok = _load_tokenizer_compat(output_dir)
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


def resolve_effective_settings(args: argparse.Namespace) -> argparse.Namespace:
    if args.preset == "ultra-light":
        if args.method == "auto":
            args.method = "gptq"
        if args.group_size is None:
            args.group_size = 128
        if args.protect_edge_layers is None:
            args.protect_edge_layers = 0
        if args.num_samples is None:
            args.num_samples = 128
        if args.max_seq_len is None:
            args.max_seq_len = 1024
        args.vit_8bit = True
        args.lm_head_8bit = True
        args.embed_8bit = True
    elif args.preset == "high-precision":
        if args.method == "auto":
            args.method = "awq"
        if args.group_size is None:
            args.group_size = 64
        if args.protect_edge_layers is None:
            args.protect_edge_layers = 2
        if args.num_samples is None:
            args.num_samples = 256
        if args.max_seq_len is None:
            args.max_seq_len = 2048
    else:
        if args.method == "auto":
            args.method = "gptq"
        if args.group_size is None:
            args.group_size = 128
        if args.protect_edge_layers is None:
            args.protect_edge_layers = 0
        if args.num_samples is None:
            args.num_samples = 128
        if args.max_seq_len is None:
            args.max_seq_len = 1024
    return args


def quantize_model(args: argparse.Namespace) -> None:
    from llmcompressor import oneshot
    from transformers import AutoModelForImageTextToText

    args = resolve_effective_settings(args)
    source_dir = _resolve_source_dir(args.model_id, args.revision, args.local_files_only)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[load] Loading processor and BF16 model from {source_dir} ...", flush=True)
    processor, tokenizer = _load_processor_compat(source_dir)

    model = AutoModelForImageTextToText.from_pretrained(
        str(source_dir),
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    lm_cfg = getattr(model.config, "text_config", model.config)
    num_layers = int(getattr(lm_cfg, "num_hidden_layers", 36))
    ignore_patterns, protected_layers = build_ignore_patterns(num_layers, args.protect_edge_layers)

    calib_ds = build_calibration_dataset(
        tokenizer=tokenizer,
        dataset_name=args.calibration_dataset,
        num_samples=args.num_samples,
        max_seq_len=args.max_seq_len,
        calib_source=args.calib_source,
    )
    gc.collect()

    recipe = _build_llmcompressor_recipe(args.method, args.group_size, ignore_patterns)
    print(
        f"[quantize] Running llm-compressor oneshot (preset={args.preset}, method={args.method}, "
        f"W4A16 sym, group_size={args.group_size}, protect_edge_layers={protected_layers}, "
        f"vit_8bit={args.vit_8bit}, samples={len(calib_ds)}) ...",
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
    del calib_ds
    gc.collect()

    print(f"[save] Saving quantized checkpoint (save_compressed=True) to {output_dir} ...", flush=True)
    model.save_pretrained(str(output_dir), save_compressed=True)
    if processor is not None:
        processor.save_pretrained(str(output_dir))
    else:
        tokenizer.save_pretrained(str(output_dir))
        for cfg_name in ("preprocessor_config.json", "video_preprocessor_config.json", "chat_template.json"):
            src_extra = source_dir / cfg_name
            if src_extra.is_file():
                shutil.copy2(src_extra, output_dir / cfg_name)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Run HF dummy inference before custom INT8 weight packing if not skipped
    if not args.skip_dummy_infer:
        run_dummy_inference(output_dir)

    qcfg = preserve_extra_tensors_and_write_quant_config(
        source_dir,
        output_dir,
        source_model_id=args.model_id,
        method=args.method,
        group_size=args.group_size,
        preset=args.preset,
        calib_source=args.calib_source,
        protected_layers=protected_layers,
        vit_8bit=args.vit_8bit,
        lm_head_8bit=args.lm_head_8bit,
        embed_8bit=args.embed_8bit,
    )
    print(f"[quant_config] {json.dumps(qcfg['size_gb_breakdown'])}", flush=True)

    verify_checkpoint(
        output_dir,
        group_size=args.group_size,
        check_tokenizer=True,
        require_mtp=True,
        protected_layers=protected_layers,
    )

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
            delete_patterns=["*.safetensors", "model.safetensors.index.json"],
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
    parser.add_argument(
        "--preset",
        choices=("ultra-light", "high-precision", "standard"),
        default="high-precision",
        help="ultra-light -> gptq gs=128 + INT8 ViT/lm_head/embed (~5 GB VRAM); high-precision -> awq gs=64 + edge layers; standard -> gptq gs=128",
    )
    parser.add_argument(
        "--method",
        choices=("auto", "awq", "smoothquant-gptq", "gptq"),
        default="auto",
    )
    parser.add_argument("--group-size", type=int, choices=(64, 128), default=None)
    parser.add_argument("--protect-edge-layers", type=int, default=None, help="First K and last K layers kept in BF16")
    parser.add_argument(
        "--vit-8bit",
        action="store_true",
        help="Quantize ViT linear weights to W8A16 (INT8) to save ~50% ViT VRAM",
    )
    parser.add_argument(
        "--lm-head-8bit",
        action="store_true",
        help="Quantize lm_head to per-channel W8A16 (INT8) to halve lm_head VRAM (~1 GB -> ~0.5 GB)",
    )
    parser.add_argument(
        "--embed-8bit",
        action="store_true",
        help="Quantize embed_tokens to per-channel INT8 (CPU offload by default at serve time)",
    )
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument(
        "--calib-source",
        choices=("auto", "lumine2-data", "synthetic", "chat"),
        default="auto",
        help="Calibration source prioritizing Lumine 2 thought/action sequences",
    )
    parser.add_argument(
        "--calibration-dataset",
        default="HuggingFaceH4/ultrachat_200k",
        help="Optional chat fallback dataset when --calib-source chat is used",
    )
    parser.add_argument("--drive-dir", default=None, help="Optional Google Drive destination path")
    parser.add_argument("--hf-repo", default=None, help="Optional HF Hub repo ID for upload")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--skip-dummy-infer", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    quantize_model(parse_args())
