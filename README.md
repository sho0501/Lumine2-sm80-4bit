<h1 align="center">Lumine 2 — SM80+ (Ampere / Ada) &amp; 4-bit (W4A16) Fork</h1>

<p align="center">
  <a href="https://github.com/LumineResearch/Lumine2"><img src="https://img.shields.io/badge/Upstream-LumineResearch%2FLumine2-0077ff?style=for-the-badge" alt="Upstream"></a>
  <a href="https://huggingface.co/LumineResearch/Lumine2-EN"><img src="https://img.shields.io/badge/Base_Model-Lumine2--EN-ffd21e?style=for-the-badge&logo=huggingface&logoColor=white" alt="Base Model"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green?style=for-the-badge" alt="License"></a>
</p>

> **概要 (日本語):** このリポジトリは [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2)（Apache-2.0）の **SM80+ / 4-bit (W4A16) 対応フォーク** です。公式のリアルタイム推論エンジン（SASH 2段階メモリ・Action Grammar・MTP 先読み・OpenAI 互換 API・`/health`）を維持したまま、**SM80 (A100) / SM86 (RTX 30系) / SM89 (Colab L4 / RTX 40系)** 上で動作するように移植しています（既存の SM90 / SM120 向け FP8 パスもそのまま維持）。

---

## What This Fork Adds

| Feature | Details |
|---|---|
| **Target GPUs** | `sm80` (A100 40/80 GB), `sm86` (RTX 30 series), `sm89` (Google Colab L4 24 GB / RTX 40 series), alongside upstream `sm90` (H100) and `sm120` (RTX 5090). |
| **W4A16 Linear Layers** | Pre-quantized symmetric INT4 (`group_size=128`) weights + BF16 activations via `W4A16MarlinLinear` (`marlin` / built-in `triton` / `torch` backends), auto-detected from `quant_config.json` (`WEIGHT_QUANT=auto`). |
| **BF16 Protected Modules** | Keeps Vision Encoder (`model.visual.*`), `embed_tokens`, `lm_head`, `mtp.*`, LayerNorm/RMSNorm, and GDN small parameters (`in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`) in BF16 for accuracy (~8.4 GB checkpoint). |
| **Attention & KV Cache** | Uses FlashAttention-2 (`fa2`) on SM80+. Automatically falls back `KV_CACHE_DTYPE` to `bf16` on SM80/SM86 (no hardware FP8), and defaults to safe `bf16` on SM89 (with optional `fp8`). |
| **CUDA 12.x / Colab Support** | Relaxed Python requirement (`>=3.11`) in [`server/pyproject.toml`](server/pyproject.toml) and added [`server/requirements-sm80.txt`](server/requirements-sm80.txt) for Colab & CUDA 12.4–13.3 environments. |

---

## Quick Start (Google Colab Workflow)

### 1. Clone this repository

```bash
git clone https://github.com/sho0501/Lumine2-sm80-4bit.git
cd Lumine2-sm80-4bit
```

### 2. Quantize `LumineResearch/Lumine2-EN` to W4A16

Run [`colab/quantize_lumine2_w4a16.ipynb`](colab/quantize_lumine2_w4a16.ipynb) on Google Colab (L4 or A100) to convert the model using [`colab/quantize_lumine2_w4a16.py`](colab/quantize_lumine2_w4a16.py) and save the safetensors + `quant_config.json` checkpoint to Google Drive or Hugging Face Hub.

### 3. (Optional) Upload the Drive Checkpoint to Hugging Face Hub

If your quantized checkpoint is already in Google Drive (default `/content/drive/MyDrive/lumine2/lumine2-en-w4a16`), run [`colab/upload_to_hf_colab.ipynb`](colab/upload_to_hf_colab.ipynb) (CPU runtime is sufficient) to generate an Apache-2.0 model card and upload it to Hugging Face Hub.

### 4. Smoke Test, Benchmark & Connect the Windows Client

Run [`colab/test_lumine2_sm80_colab.ipynb`](colab/test_lumine2_sm80_colab.ipynb) on Google Colab (L4 / A100) to:
1. Install `server/requirements-sm80.txt` and verify [`sash.check_install --smoke`](server/sash/check_install.py)
2. Start `server/start.sh` and check `/health`
3. Run a 20-step 720p inference benchmark (mean latency, peak VRAM, Action Grammar compliance)
4. Expose port `8000` via `cloudflared` so the Windows client (`client/run.py`) can connect directly

---

## Key Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `WEIGHT_QUANT` | `auto` | `auto` (detect `quant_config.json` -> `w4a16`, else `fp8`), `fp8`, or `w4a16` |
| `W4A16_BACKEND` | `auto` | `auto` (prefer Marlin CUDA extension, else Triton), `marlin`, `triton`, or `torch` |
| `KV_CACHE_DTYPE` | `auto` | `auto` (`fp8` on SM90/SM120, safe `bf16` on SM80/SM86/SM89), `fp8` (falls back to `bf16` on SM80/SM86), or `bf16` |
| `DISABLE_CUDA_GRAPH` | `0` | Set `1` to disable ViT/decode/MTP CUDA graph capture (eager validation mode) |
| `MAX_LEN` | `131072` | KV cache capacity in tokens (use `32768` or `65536` for 12–24 GB VRAM GPUs) |

---

## Documentation

- Porting analysis & architecture changes: [`PORTING_NOTES.md`](PORTING_NOTES.md)
- Server overview & options: [`server/README.md`](server/README.md) · [`server/docs/CONFIGURATION.md`](server/docs/CONFIGURATION.md)
- Windows client setup: [`client/README.md`](client/README.md) · [`client/docs/INSTALL.md`](client/docs/INSTALL.md)

## Credits & License

- **Upstream project & base weights:** [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2) · [LumineResearch/Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) · [Technical Report](https://arxiv.org/abs/2612.02332)
- **License:** [Apache License 2.0](LICENSE)
