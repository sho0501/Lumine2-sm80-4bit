<h1 align="center">Lumine 2 — SM80+ (Ampere / Ada) &amp; 4-bit (W4A16) Fork</h1>

<p align="center">
  <a href="https://github.com/LumineResearch/Lumine2"><img src="https://img.shields.io/badge/Upstream-LumineResearch%2FLumine2-0077ff?style=for-the-badge" alt="Upstream"></a>
  <a href="https://huggingface.co/sho0501/Lumine2-EN-W4A16"><img src="https://img.shields.io/badge/4--bit_Model-sho0501%2FLumine2--EN--W4A16-ff9d00?style=for-the-badge&logo=huggingface&logoColor=white" alt="4-bit Model"></a>
  <a href="https://huggingface.co/LumineResearch/Lumine2-EN"><img src="https://img.shields.io/badge/Base_Model-Lumine2--EN-ffd21e?style=for-the-badge&logo=huggingface&logoColor=white" alt="Base Model"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green?style=for-the-badge" alt="License"></a>
</p>

<p align="center"><strong>English</strong> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a></p>

This repository is an **SM80+ & 4-bit (W4A16) fork** of [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2) (Apache-2.0). It preserves the official real-time serving engine (**SASH** two-timescale memory, **Action Grammar**, **MTP** speculative decoding, OpenAI-compatible API, and `/health`) while porting `server/sash/` to run on **NVIDIA Ampere / Ada GPUs** (Google Colab L4 / A100, RTX 30/40 series) without breaking upstream **SM90 (H100)** or **SM120 (RTX 5090)** FP8 paths.

---

## Supported GPUs

| Architecture | GPUs | Weight Format | Attention Backend | KV Cache Default |
|---|---|---|---|---|
| **SM80** | NVIDIA A100 (40 / 80 GB) | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | `bf16` (auto fallback if `fp8` requested) |
| **SM86** | RTX 3070 / 3080 / 3090 | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | `bf16` (auto fallback if `fp8` requested) |
| **SM89** | Colab L4 (24 GB), RTX 4070 / 4080 / 4090 | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | `bf16` default (`fp8` supported & recommended) |
| **SM90 / SM120** | H100, RTX 5090 *(upstream)* | FP8 (or W4A16) | FA3 (`sm90`) / FA2 (`sm120`) | `fp8` |

---

## Verified Benchmark (NVIDIA L4 / SM89 / 720p / `KV_CACHE_DTYPE=fp8`)

Measured on NVIDIA L4 (22.49 GB VRAM) running a 20-step 720p continuous inference loop with the [`sho0501/Lumine2-EN-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-W4A16) `ultra-light` checkpoint:

- **Warm Avg Latency:** **366.74 ms** (Step 2–8: `342.4–355.0 ms` | **P50:** `368.34 ms` | **P95:** `389.28 ms` | **GPU Wall:** `352.54 ms`)
- **Stage Breakdown:** `vit` **73.52 ms** + `llm_prefill` **197.21 ms** + `decode` **81.81 ms** (MTP `accept_rate`: **0.97**)
- **Peak VRAM:** **16.39 GB / 22.49 GB** *(on `< 20 GB` GPUs such as RTX 3070/3080/4070/4080, `W4A16_PREFILL_FP8=auto` automatically disables the cached prefill FP8 weights and runs at **~10.4 GB** VRAM)*
- **Action Grammar Compliance:** **20/20 (100.0%)**

---

## Key Changes from Upstream (`LumineResearch/Lumine2`)

1. **Architecture Profiles (`server/sash/kernels/arch_profile.py`)**
   - Added `sm80`, `sm86`, and `sm89` profiles using FlashAttention-2 (`fa2`) and safely disabling SM90/SM120-only Hopper/Blackwell kernel flags (`fused_fp8_decode`, `vit_fp8_opt`, `unified_decode_graph`).
   - Added `KV_CACHE_DTYPE=auto` (default `bf16` on SM80/SM86/SM89, `fp8` on SM90/SM120) and automatic fallback to `bf16` on SM80/SM86 when `fp8` KV cache is requested without hardware FP8 support.
2. **W4A16 Marlin + Hybrid FP8 Prefill & Fused Triton Kernels (`server/sash/kernels/w4a16_marlin.py`, `paged_kv.py`, `engine.py`)**
   - Auto-detects `quant_config.json` (`WEIGHT_QUANT=auto`) and loads 4-bit LLM layers via `W4A16MarlinLinear` using native CUDA **Marlin** (`sgl-kernel==0.3.14.post1+cu128` + `libnuma1`), with built-in Triton and PyTorch fallbacks.
   - **Hybrid FP8 Prefill (`W4A16_PREFILL_FP8=auto`):** On SM89+ GPUs with `>= 20 GB` VRAM, caches per-tensor FP8 weights at load time and executes large-M prefill (`M >= 64`) on tensor-wise `torch._scaled_mm(..., use_fast_accum=True)` while keeping 4-bit **Marlin** for speculative decode (`M < 64`).
   - **Pad-16 Fused Triton Epilogues (<= 99 KB SMEM):** Zero-loss Triton fusion for Residual+GemmaRMSNorm+FP8 (`gemma_rms_norm_fp8_tensor_pad16` / `fused_add_gemma_rms_norm_fp8_tensor_pad16`), `silu(gate)*up`+FP8 (`fused_silu_mul_fp8_tensor_pad16`), `sigmoid*out`+FP8 (`fused_sigmoid_mul_fp8_tensor_pad16`), GDN Gated RMSNorm+FP8 (`fused_rms_norm_gated_fp8_tensor_pad16`), and fused `W8A16Linear` INT8 Triton GEMV for `lm_head`.
   - **SM89 Hardware FP8 ViT & FP8 MTP Prefill:** `VIT_WEIGHT_DTYPE=auto` selects `_scaled_mm` FP8 ViT on SM89+ (`bf16`/`w8a16` fallback elsewhere), and MTP prefill runs in FP8 without affecting target model output.
   - **SM89 Paged-KV 1-Pass Append & Gather (`paged_kv.py` / `kv_backend.py`):** `paged_append_kv_bf16_to_fp8` and `paged_gather_kv_fp8_to_bf16` convert K/V in registers in a single pass without intermediate index or FP8 buffers.
   - **Automatic VRAM Scaling (`EMBED_TOKENS_CPU=auto`):** Keeps `embed_tokens` on GPU with CUDA graphs enabled on `>= 10 GB` VRAM GPUs; offloads `embed_tokens` to pinned CPU RAM (`DISABLE_CUDA_GRAPH=1`) on `< 10 GB` GPUs (~1.5–2 GB VRAM saved).
3. **CUDA 12.8 / Python 3.12 Fast Setup (`colab/install_sm80_deps.py`)**
   - Creates an isolated **Python 3.12 `uv venv`** (`server/.venv`) with constraints-locked PyTorch (`2.8.0+cu128`), `triton==3.7.0`, `libnuma1` check/install, and pinned pre-built `cp312` `.whl` binaries (`causal-conv1d`, `flash-attn`, and ABI-matched `sgl-kernel==0.3.14.post1+cu128`), with GPU SM80+ preflight and Google Drive wheel caching.

---

## Quick Start

Pre-quantized 4-bit `ultra-light` checkpoint: **[`sho0501/Lumine2-EN-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-W4A16)** (~6.1 GB total weights on disk; ready to run without re-quantizing).

### Option A: Google Colab (L4 / A100)

Open and run [`colab/test_lumine2_sm80_colab.ipynb`](colab/test_lumine2_sm80_colab.ipynb) (English):
1. Creates `/content/Lumine2/server/.venv` (Python 3.12 via `uv`), installs `libnuma1` + pinned `causal-conv1d` / `flash-attn` / `sgl-kernel` prebuilt wheels (with Google Drive wheel cache).
2. Downloads [`sho0501/Lumine2-EN-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-W4A16) from Hugging Face Hub by default.
3. Runs `.venv/bin/python -m sash.check_install --smoke`, starts `server/start.sh` (`KV_CACHE_DTYPE=fp8`, `W4A16_BACKEND=auto`, `EMBED_TOKENS_CPU=auto` by default), verifies `/health`, and runs a 20-step 720p inference benchmark.
4. Optionally launches `cloudflared` on port `8000` so the Windows client (`client/run.py`) can connect directly.

### Option B: Local Linux / WSL2 (RTX 30 / 40 / A100)

```bash
git clone https://github.com/sho0501/Lumine2-sm80-4bit.git
cd Lumine2-sm80-4bit

# Download pre-quantized 4-bit ultra-light weights
hf download sho0501/Lumine2-EN-W4A16 --local-dir ~/models/Lumine2-EN-W4A16

# Fast setup into server/.venv (Python 3.12 via uv + libnuma1 + prebuilt cp312 wheels)
python colab/install_sm80_deps.py --server-dir server --venv-dir server/.venv --python-version 3.12 --wheel-cache-dir ""

# Start server (L4 / RTX 4090: KV_CACHE_DTYPE=fp8 gives fastest speed; <10 GB GPUs auto-offload embed_tokens)
cd server
MODEL_PATH=~/models/Lumine2-EN-W4A16 KV_CACHE_DTYPE=fp8 MAX_LEN=32768 bash start.sh --port 8000 --idle-reset-secs 3600
```

### Option C: Quantize Base Weights Yourself (Colab)

To convert `LumineResearch/Lumine2-EN` or `LumineResearch/Lumine2` into a W4A16 checkpoint yourself on Colab L4 / A100 (`ultra-light` GPTQ + W8A16 ViT/lm_head/embed or AWQ/edge protection), run [`colab/quantize_lumine2_w4a16.ipynb`](colab/quantize_lumine2_w4a16.ipynb) (backed by [`colab/quantize_lumine2_w4a16.py`](colab/quantize_lumine2_w4a16.py)).

---

## Key Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `WEIGHT_QUANT` | `auto` | `auto` (detect `quant_config.json` -> `w4a16`, else `fp8`), `fp8`, or `w4a16` |
| `W4A16_BACKEND` | `auto` | `auto` (prefer native CUDA `marlin`, else `triton` / `torch`), `marlin`, `triton`, or `torch` |
| `W4A16_PREFILL_FP8` | `auto` | `auto` (ON for `>= 20 GB` SM89+ GPUs: tensor-wise `_scaled_mm` prefill + Marlin decode), `1`, or `0` |
| `VIT_WEIGHT_DTYPE` | `auto` | `auto` (`fp8` on SM89+, else `bf16` on `>= 14 GB` / `w8a16` on `<= 12 GB`), `fp8`, `bf16`, or `w8a16` |
| `KV_CACHE_DTYPE` | `auto` | `auto` (`fp8` on SM90/SM120, `bf16` on SM80/SM86/SM89), `fp8` (recommended on SM89; auto-fallback on SM80/SM86), or `bf16` |
| `EMBED_TOKENS_CPU` | `auto` | `auto` (CPU offload + eager when VRAM `< 10 GB`; GPU + CUDA Graph ON when `>= 10 GB`), `1`, or `0` |
| `DISABLE_CUDA_GRAPH` | `0` | Set `1` to disable ViT/decode/MTP CUDA graph capture |
| `MAX_LEN` | `131072` | KV cache capacity in tokens (use `32768` or `65536` on 12–24 GB VRAM GPUs) |
| `PREFILL_PROFILE` | `0` | Set `1` to emit zero-sync per-stage W4A16 prefill CUDA event timings in `_timing.prefill_profile` |

---

## Documentation

- Porting notes & architecture audit: [`PORTING_NOTES.md`](PORTING_NOTES.md)
- Server overview & full configuration: [`server/README.md`](server/README.md) · [`server/docs/CONFIGURATION.md`](server/docs/CONFIGURATION.md)
- Windows client setup: [`client/README.md`](client/README.md) · [`client/docs/INSTALL.md`](client/docs/INSTALL.md)

## Credits & License

- **Upstream project & base weights:** [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2) · [LumineResearch/Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) · [Technical Report](https://arxiv.org/abs/2612.02332)
- **License:** [Apache License 2.0](LICENSE)
