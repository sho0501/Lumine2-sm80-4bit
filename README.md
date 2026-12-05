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
| **SM89** | Colab L4 (24 GB), RTX 4070 / 4080 / 4090 | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | `bf16` default (opt-in `fp8` supported) |
| **SM90 / SM120** | H100, RTX 5090 *(upstream)* | FP8 (or W4A16) | FA3 (`sm90`) / FA2 (`sm120`) | `fp8` |

---

## Key Changes from Upstream (`LumineResearch/Lumine2`)

1. **Architecture Profiles (`server/sash/kernels/arch_profile.py`)**
   - Added `sm80`, `sm86`, and `sm89` profiles using FlashAttention-2 (`fa2`) and safely disabling SM90/SM120-only fused FP8 kernel flags (`fused_fp8_decode`, `vit_fp8_opt`, `unified_decode_graph`).
   - Added `KV_CACHE_DTYPE=auto` (default `bf16` on SM80/SM86/SM89, `fp8` on SM90/SM120) and automatic fallback to `bf16` on SM80/SM86 when `fp8` KV cache is requested without hardware FP8 support.
2. **4-bit W4A16 Inference & Low-VRAM Optimizations (`server/sash/kernels/w4a16_marlin.py` & `server/sash/engine.py`)**
   - Auto-detects `quant_config.json` (`WEIGHT_QUANT=auto`) and loads LLM body linear layers via `W4A16MarlinLinear` (`marlin` CUDA extension, built-in `triton` kernel, or `torch` reference). Supports mixed BF16/W4A16 layers when edge Transformer layers are protected.
   - Keeps accuracy-sensitive components in **BF16**: Vision Encoder (`model.visual.*`, with optional W8A16 INT8 `--vit-8bit`), `embed_tokens`, `lm_head`, MTP draft head (`mtp.*`), LayerNorm/RMSNorm, and GDN small parameters (`in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`).
   - Added `EMBED_TOKENS_CPU=1` to keep `embed_tokens` in pinned CPU RAM and copy only looked-up embeddings to GPU (~1.5–2 GB VRAM saved with zero precision loss), plus `DISABLE_CUDA_GRAPH=1` eager mode and BF16 `DeviceActionGrammar` / MTP draft head support.
3. **CUDA 12.x / Python 3.12 Fast Setup (`colab/install_sm80_deps.py`)**
   - Relaxed `server/pyproject.toml` to `requires-python = ">=3.11"` and added [`server/requirements-sm80.txt`](server/requirements-sm80.txt).
   - Creates an isolated **Python 3.12 `uv venv`** (`/content/Lumine2/server/.venv`) with constraints-locked PyTorch (`2.8.0+cu128`) and pinned `triton==3.7.0` (needed by `flash-linear-attention`) so official pre-built `cp312` `.whl` binaries for `causal-conv1d` and `flash-attn` install in seconds, verifies GPU capability (`SM80+`, guarding against Colab T4 fallback), validates post-install `.venv` cache compatibility, and supports Google Drive wheel caching (`/content/drive/MyDrive/lumine2/wheels`).

---

## Quick Start

Pre-quantized 4-bit checkpoint: **[`sho0501/Lumine2-EN-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-W4A16)** (~8.4 GB total; ready to run without re-quantizing).

### Option A: Google Colab (L4 / A100)

Open and run [`colab/test_lumine2_sm80_colab.ipynb`](colab/test_lumine2_sm80_colab.ipynb) (English):
1. Creates `/content/Lumine2/server/.venv` (Python 3.12 via `uv`) and installs dependencies + pinned `causal-conv1d` / `flash-attn` prebuilt wheels (with Google Drive wheel cache and live output streaming).
2. Downloads [`sho0501/Lumine2-EN-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-W4A16) from Hugging Face Hub by default.
3. Runs `.venv/bin/python -m sash.check_install --smoke`, starts `server/start.sh` (using `.venv`), verifies `/health`, and runs a 20-step 720p inference benchmark.
4. Optionally launches `cloudflared` on port `8000` so the Windows client (`client/run.py`) can connect directly.

### Option B: Local Linux / WSL2 (RTX 30 / 40 / A100)

```bash
git clone https://github.com/sho0501/Lumine2-sm80-4bit.git
cd Lumine2-sm80-4bit

# Download pre-quantized 4-bit weights
hf download sho0501/Lumine2-EN-W4A16 --local-dir ~/models/Lumine2-EN-W4A16

# Fast setup into server/.venv (Python 3.12 via uv + prebuilt cp312 wheels)
python colab/install_sm80_deps.py --server-dir server --venv-dir server/.venv --python-version 3.12 --wheel-cache-dir ""

# Start server (for 8-12 GB GPUs, add EMBED_TOKENS_CPU=1 MAX_LEN=32768 to save ~1.5-2 GB VRAM)
cd server
MODEL_PATH=~/models/Lumine2-EN-W4A16 MAX_LEN=32768 bash start.sh --port 8000 --idle-reset-secs 3600
```

### Option C: Quantize Base Weights Yourself (Colab)

To convert `LumineResearch/Lumine2-EN` or `LumineResearch/Lumine2` into a high-precision W4A16 checkpoint yourself on Colab L4 / A100 (AWQ / SmoothQuant+GPTQ, `group_size=64`, edge-layer protection, game-action calibration, optional `--vit-8bit`), run [`colab/quantize_lumine2_w4a16.ipynb`](colab/quantize_lumine2_w4a16.ipynb) (backed by [`colab/quantize_lumine2_w4a16.py`](colab/quantize_lumine2_w4a16.py)).

---

## Key Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `WEIGHT_QUANT` | `auto` | `auto` (detect `quant_config.json` -> `w4a16`, else `fp8`), `fp8`, or `w4a16` |
| `W4A16_BACKEND` | `auto` | `auto` (prefer Marlin CUDA extension, else Triton), `marlin`, `triton`, or `torch` |
| `KV_CACHE_DTYPE` | `auto` | `auto` (`fp8` on SM90/SM120, safe `bf16` on SM80/SM86/SM89), `fp8` (falls back to `bf16` on SM80/SM86), or `bf16` |
| `EMBED_TOKENS_CPU` | `0` | Set `1` to keep `embed_tokens` in pinned CPU RAM (~1.5–2 GB VRAM saved; implies `DISABLE_CUDA_GRAPH=1`) |
| `DISABLE_CUDA_GRAPH` | `0` | Set `1` to disable ViT/decode/MTP CUDA graph capture (eager validation mode) |
| `MAX_LEN` | `131072` | KV cache capacity in tokens (use `32768` or `65536` on 12–24 GB VRAM GPUs) |

---

## Documentation

- Porting notes & architecture audit: [`PORTING_NOTES.md`](PORTING_NOTES.md)
- Server overview & full configuration: [`server/README.md`](server/README.md) · [`server/docs/CONFIGURATION.md`](server/docs/CONFIGURATION.md)
- Windows client setup: [`client/README.md`](client/README.md) · [`client/docs/INSTALL.md`](client/docs/INSTALL.md)

## Credits & License

- **Upstream project & base weights:** [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2) · [LumineResearch/Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) · [Technical Report](https://arxiv.org/abs/2612.02332)
- **License:** [Apache License 2.0](LICENSE)
