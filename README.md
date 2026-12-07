<h1 align="center">Lumine 2 — SM80+ (Ampere / Ada) &amp; 4-bit (W4A16) Fork</h1>

<p align="center">
  <a href="https://github.com/LumineResearch/Lumine2"><img src="https://img.shields.io/badge/Upstream-LumineResearch%2FLumine2-0077ff?style=for-the-badge" alt="Upstream"></a>
  <a href="https://huggingface.co/sho0501/Lumine2-EN-4bit-W4A16"><img src="https://img.shields.io/badge/4--bit_Model-sho0501%2FLumine2--EN--W4A16-ff9d00?style=for-the-badge&logo=huggingface&logoColor=white" alt="4-bit Model"></a>
  <a href="https://huggingface.co/LumineResearch/Lumine2-EN"><img src="https://img.shields.io/badge/Base_Model-Lumine2--EN-ffd21e?style=for-the-badge&logo=huggingface&logoColor=white" alt="Base Model"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green?style=for-the-badge" alt="License"></a>
</p>

<p align="center"><strong>English</strong> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a></p>

This repository is an **SM80+ & 4-bit (W4A16) fork** of [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2) (Apache-2.0). It runs Lumine 2 in real time on consumer **RTX 30 / 40 series (including RTX 4070 12 GB on native Windows with zero local CUDA compilation)**, **Colab L4 (24 GB)**, and **A100**, while keeping upstream **SM90 (H100)** and **SM120 (RTX 5090)** FP8 paths intact.

---

## Verified Benchmark Comparison (720p Real-Time Loop)

Measured with [`sho0501/Lumine2-EN-4bit-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-4bit-W4A16) (`ultra-light` W4A16 checkpoint, `KV_CACHE_DTYPE=fp8`):

| Configuration | Platform / Build | Warm Avg Latency | Decode / Notes | Peak VRAM |
|---|---|---:|---|---:|
| **RTX 4070 12 GB** *(Streaming FP8 Prefill + Marlin DLL)* | **Native Windows** (zero build) | **348.6 ms** *(best `328.9 ms`)* | `decode = 49.0 ms`, `MAX_LEN=16384` | **11.0 GB** *(`9.0 GB` w/ `EMBED_TOKENS_CPU=1`)* |
| **RTX 4070 12 GB + Prune 0.50 + STC-Cacher 0.60** *(fastest settings, launcher default)* | **Native Windows** (zero build) | **197.6 ms** *(best `190.1 ms`)* static / low-motion; **~260–275 ms** normal / high-motion | STC static skip active in static scenes; measured range `261.9–287.9 ms` in motion | **11.0 GB** *(`9.0 GB` w/ `EMBED_TOKENS_CPU=1`)* |
| **Modal L4 24 GB** *(Resident FP8 Prefill + Marlin)* | Linux | **366.7 ms** *(P50 `368.3 ms`)* | `decode = 81.8 ms`, MTP `97%`, Action Grammar `100%` | **16.4 GB** |
| **Official RTX 5090 D v2** *(Upstream FP8)* | Linux | **136 ms** | Upstream reference | **14.1 GB** |

---

## Supported GPUs

| Architecture | GPUs | Weight Format | Attention Backend | KV Cache Default |
|---|---|---|---|---|
| **SM80** | NVIDIA A100 (40 / 80 GB) | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | `bf16` (auto fallback if `fp8` requested) |
| **SM86** | RTX 3070 / 3080 / 3090 | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | `bf16` (auto fallback if `fp8` requested) |
| **SM89** | Colab L4 (24 GB), RTX 4070 / 4080 / 4090 | W4A16 (`group_size=128`) | FlashAttention-2 / SDPA+Triton (Win) | `bf16` default (`fp8` supported & recommended) |
| **SM90 / SM120** | H100, RTX 5090 *(upstream)* | FP8 (or W4A16) | FA3 (`sm90`) / FA2 (`sm120`) | `fp8` |

---

## Quick Start (End-to-End Server + Client)

Pre-quantized 4-bit checkpoint: **[`sho0501/Lumine2-EN-4bit-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-4bit-W4A16)** (~6.1 GB total weights on disk).

### Step 1: Start Server on Native Windows (Shortest — 3 Lines)

**No Visual Studio or CUDA Toolkit required.** Install [`uv`](https://docs.astral.sh/uv/) if not already installed, then run:

```bat
git clone https://github.com/sho0501/Lumine2-sm80-4bit.git
cd Lumine2-sm80-4bit\server
start_windows.bat
```

What `start_windows.bat` does automatically:
1. Creates `.venv` (Python 3.11) via `uv` and syncs CUDA 12.6 + `triton-windows` dependencies.
2. Downloads the prebuilt C-ABI Marlin kernel (`lumine2_marlin_win64.dll` + SHA-256 verification) from GitHub Releases without needing login or `gh`.
3. Downloads [`sho0501/Lumine2-EN-4bit-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-4bit-W4A16) and starts the server at `http://127.0.0.1:8000` with `MAX_LEN=16384`, `KV_CACHE_DTYPE=fp8`, and `W4A16_PREFILL_FP8=auto` (`streaming` 1-layer FP8 scratch on 12 GB GPUs).

> **Co-running a game on a 12 GB GPU?** Set `EMBED_TOKENS_CPU=1` before launching to drop Peak VRAM from **11.0 GB** to **~9.0 GB**:
> ```bat
> set EMBED_TOKENS_CPU=1
> start_windows.bat
> ```

<details>
<summary>Alternative Server Setups: Google Colab (L4/A100), Local Linux/WSL2, and Quantizing Base Weights</summary>

#### Google Colab (L4 / A100)
Open and run [`colab/test_lumine2_sm80_colab.ipynb`](colab/test_lumine2_sm80_colab.ipynb): installs Python 3.12 via `uv` + prebuilt wheels, downloads `sho0501/Lumine2-EN-4bit-W4A16`, launches `server/start.sh`, verifies `/health`, and optionally opens a `cloudflared` tunnel.

#### Local Linux / WSL2 (RTX 30 / 40 / A100)
```bash
git clone https://github.com/sho0501/Lumine2-sm80-4bit.git
cd Lumine2-sm80-4bit
hf download sho0501/Lumine2-EN-4bit-W4A16 --local-dir ~/models/Lumine2-EN-4bit-W4A16
python colab/install_sm80_deps.py --server-dir server --venv-dir server/.venv --python-version 3.12 --wheel-cache-dir ""
cd server
MODEL_PATH=~/models/Lumine2-EN-4bit-W4A16 KV_CACHE_DTYPE=fp8 MAX_LEN=32768 bash start.sh --port 8000 --idle-reset-secs 3600
```

#### Quantize Base Weights Yourself (Colab)
To quantize `LumineResearch/Lumine2-EN` or `LumineResearch/Lumine2` into W4A16 yourself, run [`colab/quantize_lumine2_w4a16.ipynb`](colab/quantize_lumine2_w4a16.ipynb) (backed by [`colab/quantize_lumine2_w4a16.py`](colab/quantize_lumine2_w4a16.py)).

</details>

### Step 2: Recommended Client Setup (for 350–400 ms GPUs like RTX 4070 / L4)

Install the Windows client once from PowerShell:

```powershell
cd Lumine2-sm80-4bit\client
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

On **350–400 ms class GPUs** (RTX 4070 ~349 ms, Modal L4 ~367 ms), a default 200 ms action batch finishes executing before the next prediction arrives, causing periodic stop-and-go pauses. Matching execution pacing to inference speed (**~1/2x speed via `--time-scale 1.8`–`2.0`**) lets the next inference arrive cleanly inside the batch boundary so movement and camera motion stay continuous.

**With the fastest settings ON on a local RTX 4070** (Prune 0.50 + STC-Cacher 0.60: 197.6 ms in static / low-motion scenes, ~260–275 ms in normal motion), inference is fast enough that **`--time-scale 1.2`–`1.4`** is the sweet spot. Keep `1.8`–`2.0` when compression is OFF (`VISION_PRUNE_KEEP_RATIO=1.0`, `STC_CACHER_ENABLE=0`) or when the server runs on Modal L4.

**Recommended launch command (Windowed game + RTX 4070 / L4):**

```powershell
cd Lumine2-sm80-4bit\client
$env:MODEL_API_URL="http://127.0.0.1:8000/v1/chat/completions"
.\.venv\Scripts\python.exe run.py `
  --process-name "GenshinImpact.exe" `
  --game "genshin_impact_cn" `
  --instruction "Explore nearby area" `
  --crop-window `
  --time-scale 1.8 `
  --mouse-scale auto `
  --start-delay 5 `
  --max-steps 0
```

Key client options built into this fork:
- **`--time-scale 1.8` (recommended `1.8`–`2.0` on 350–400 ms GPUs):** Scales each 33.3 ms slice duration (~360–400 ms per 6-slice batch) so inference pipelines overlap smoothly.
- **`--crop-window` + `--process-name`:** Captures only the target game's client area (`GetClientRect` + `ClientToScreen`, DPI-aware) and resizes to 720p—side terminals/prompts stay hidden from the AI.
- **`--mouse-scale auto` (default):** Automatically scales 1920×1080-normalized `(dx, dy)` mouse deltas to the captured window size (`win_w/1920`, `win_h/1080`) using a sub-pixel residual accumulator (`MouseScaler`); pass a float like `--mouse-scale 0.6` to tune sensitivity manually.
- **Smooth Handoff & 80–120 Hz Mouse Sub-Frame Interpolation (enabled by default):**
  - `LUMINE_SMOOTH_HANDOFF=1`: Keeps held movement keys (`WASD`, etc.) pressed during a batch-proportional grace window (`clamp(0.1, 0.8, batch_s * 0.85)`) instead of releasing keys between batches (`0` to revert).
  - `LUMINE_MOUSE_INTERP_HZ=100.0`: Subdivides per-slice mouse deltas into ~100 Hz micro-steps with exact error diffusion and `winmm` + waitable-timer pacing.
  - Mouse inertia decay bridges brief batch waits smoothly (disable with `--no-mouse-inertia` or `LUMINE_MOUSE_INERTIA=0`).

Stop the agent immediately at any time with **Ctrl+F12** or **Ctrl+C**.

---

## Key Changes from Upstream (`LumineResearch/Lumine2`)

1. **Architecture Profiles (`server/sash/kernels/arch_profile.py`):** Added `sm80` / `sm86` / `sm89` profiles and `KV_CACHE_DTYPE=auto` with safe SM80/SM86 `bf16` fallback.
2. **PyTorch-Independent Native Windows Marlin DLL (`server/sash/kernels/marlin_csrc/`, `marlin_c_loader.py`):** Exports a pure `extern "C"` W4A16 Marlin GEMM + repacker loaded via `ctypes` (`lumine2_marlin_win64.dll`), fully CUDA Graph compatible with zero local Visual Studio / CUDA Toolkit installation.
3. **Streaming 1-Layer FP8 Prefill (`server/sash/kernels/w4a16_stream_fp8.py`, `w4a16_marlin.py`):**
   - On `>= 20 GB` SM89+ GPUs (L4 / RTX 4090), caches resident FP8 weights for large-M prefill (`M >= 64`).
   - On `< 20 GB` SM89+ GPUs (RTX 4070 12 GB), `W4A16_PREFILL_FP8=auto` automatically selects `streaming`: unpacks Marlin INT4 weights on the fly via Triton into a single shared ~1-layer FP8 scratch (~96 MB) and runs `torch._scaled_mm` Tensor Cores without resident VRAM growth.
4. **Windows CUDA-Graph-Safe Triton Split-K GQA, Optimized SDPA, & Row-wise `_scaled_mm` Fallback (`attention_backend.py`, `vit_fp8.py`, `fp8_fallback.py`):** Eliminates `.tolist()` host syncs during graph capture, auto-benchmarks fastest PyTorch SDPA backend, and removes in-kernel `del` constructs for Triton 3.9 (`triton-windows`).
5. **Client Real-Time Pacing & Window Capture (`client/lumine2_client/`):** Added `--crop-window`, `--time-scale`, `--mouse-scale`, batch-proportional smooth key handoff, 100 Hz mouse interpolation, and inertia decay.

---

## Key Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `WEIGHT_QUANT` | `auto` | `auto` (detect `quant_config.json` -> `w4a16`, else `fp8`), `fp8`, or `w4a16` |
| `W4A16_BACKEND` | `auto` | `auto` (prefer native CUDA `marlin`, else `triton` / `torch`), `marlin`, `triton`, or `torch` |
| `W4A16_PREFILL_FP8` | `auto` | `auto` (`resident` on SM89+ `>= 20 GB`; `streaming` 1-layer scratch on `< 20 GB`), `streaming`, `1`, or `0` |
| `W4A16_STREAM_FP8_MIN_M` | `256` | Minimum prefill tokens `M` to trigger streaming FP8 (below uses Marlin W4A16) |
| `VIT_WEIGHT_DTYPE` | `auto` | `auto` (`fp8` on SM89+, else `bf16` on `>= 14 GB` / `w8a16` on `<= 12 GB`), `fp8`, `bf16`, or `w8a16` |
| `KV_CACHE_DTYPE` | `auto` | `auto` (`fp8` on SM90/SM120, `bf16` on SM80/SM86/SM89), `fp8` (recommended on SM89), or `bf16` |
| `EMBED_TOKENS_CPU` | `auto` | `auto` (CPU offload + eager when VRAM `< 10 GB`; GPU + CUDA Graph when `>= 10 GB`), `1` (~9 GB on 4070), or `0` |
| `MAX_LEN` | `131072` | KV cache capacity (`start_windows.bat` defaults to `16384` for 12 GB GPUs) |

> **BF16 KV Cache (Upstream):** To reproduce the technical report's full gameplay performance, set `KV_CACHE_DTYPE=bf16` (e.g. `KV_CACHE_DTYPE=bf16 bash start.sh --idle-reset-secs 3600`). Compared with FP8 KV cache, BF16 slightly improves gameplay performance at the cost of higher VRAM and latency (typically requiring a high-VRAM GPU).

---

## SM75 / Turing Support (Google Colab T4 16 GB, RTX 20 Series)

GPUs with compute capability below 8.0 (Turing: T4, RTX 2060–2080 Ti) are
detected automatically and switch to a dedicated fallback stack — no flags
needed, and SM80+ behaviour is unchanged:

- **FP16 compute** instead of BF16 (Turing has no BF16 tensor cores), with
  FP32 accumulation kept in RMSNorm / softmax / Gated DeltaNet reductions.
- **W4A16**: Marlin requires SM80+, so decode uses the Triton W4A16
  Split-K GEMV and prefill dequantizes INT4→FP16 into a per-layer scratch
  for cuBLAS (`W4A16_BACKEND` auto-resolves to `triton`).
- **Attention**: SDPA (`EFFICIENT_ATTENTION`) plus the CUDA-graph-safe
  Triton Split-K KV attention; **KV cache** defaults to `KV_CACHE_DTYPE=fp16`
  (leave it on `auto`), so `MAX_LEN=16384` fits in 16 GB with room to spare.
- The CUDA `causal_conv1d` extension (SM80+ build) is replaced by the
  portable PyTorch fallback; `fla`'s Triton Gated DeltaNet kernels run
  as-is in FP16.
- Vision pruning + STC-Cacher work unchanged. Verified on a Modal T4
  (16 GB): `/health` OK (`vit=fp16`), 720p/480p action grammar 10/10, no
  NaN/Inf in prefill logits, peak VRAM ~13.2–13.7 GB (Prune+STC ON/OFF;
  includes a ~0.8 GB dense FP16 copy of the lm_head used by the grammar
  projection). Decode uses a dedicated row-per-program Split-K-free
  GEMV kernel (~170 GB/s at M=1, ~70–90 GB/s at M=4 on a T4, versus
  ~10 GB/s for the GEMM-shaped kernel whose `tl.dot` is emulated on
  SM75): expect roughly 1.0–2.0 s per action step on a T4 (decode
  ~0.45 s) — usable for trying the model, not real-time.

---

## Vision-Token Pruning + STC-Cacher (Fastest Settings, Default ON in Launchers)

Two complementary, environment-switchable optimizations (both default OFF in
the engine itself; the launch scripts below enable them):

- **GeoPrune + STC-Pruner + DriveSink** (`VISION_PRUNE_*`): after the ViT,
  vision tokens are scored by spatial residual energy (GeoPrune, dominant
  component removed via 3-step power iteration) blended with temporal change
  against the previous frame (STC-Pruner). The top `VISION_PRUNE_KEEP_RATIO`
  fraction is kept in original order with original 3D M-RoPE coordinates;
  dropped tokens are compensated by adding `VISION_PRUNE_SINK_ALPHA` × their
  mean feature to the `<|vision_start|>` embedding (DriveSink-style).
- **STC-Cacher** (`STC_CACHER_*`): inside the ViT, only the first
  `STC_CACHER_SPLIT_LAYER` blocks run on every patch; the top
  `STC_CACHER_ACTIVE_RATIO` most-changed patches run through the remaining
  blocks and the rest reuse the previous frame's features. Static frames
  skip the remaining blocks entirely; a full refresh runs every
  `STC_CACHER_REFRESH_EVERY` steps.

Measured on Modal L4 (FP8 KV, real game frames, high-motion segments,
Cyberpunk 2077 @1800 s + Genshin @60 s, 40 steps, prune 0.50 / sink 0.15 /
STC active 0.60):

| Metric | Baseline | Prune + STC-Cacher |
|---|---:|---:|
| Prefill total (ViT + LLM) | 406.9 ms | **302.9 ms (−25.6%)** |
| ViT | 72.4 ms | **47.7 ms (−34%)** |
| LLM prefill | 334.4 ms | 255.2 ms |
| KL vs baseline | — | 0.0526 |
| Key F1 / Exact | — | 1.000 / 1.000 |
| Action grammar | 40/40 | 40/40 |

On a low-motion segment the ViT drops further (73.4 → 42.4 ms, and ~10 ms on
fully static frames). Restore 100% accuracy any time with
`VISION_PRUNE_KEEP_RATIO=1.0` and `STC_CACHER_ENABLE=0`.

Also measured on a real **RTX 4070 12 GB, native Windows** (zero build,
Streaming FP8, `MAX_LEN=16384`, `KV_CACHE_DTYPE=fp8`): without compression
the full 720p loop is 348.6 ms warm average at 11.0 GB VRAM. With the
fastest settings (Prune 0.50 + STC-Cacher 0.60) it drops to **197.6 ms**
(best 190.1 ms, under 200 ms) in static / low-motion scenes where the STC
static skip engages, and **~260–275 ms** (measured 261.9–287.9 ms) in
normal / high-motion scenes — at the same 11.0 GB VRAM (11272 MiB /
12282 MiB; ~9.0 GB with `EMBED_TOKENS_CPU=1`).

**Windows:** `server\start_windows.bat` applies the fastest settings
automatically when the variables are not already set.
**Linux / WSL2:** use the self-contained uv launcher (no installer state):

```bash
cd server
bash start_linux.sh                      # fastest settings ON by default
DRY_RUN=1 bash start_linux.sh            # print resolved config only
VISION_PRUNE_KEEP_RATIO=1.0 STC_CACHER_ENABLE=0 bash start_linux.sh  # 100% accuracy
```

---

## Documentation

- Porting notes & architecture audit: [`PORTING_NOTES.md`](PORTING_NOTES.md)
- Server overview & full configuration: [`server/README.md`](server/README.md) · [`server/docs/CONFIGURATION.md`](server/docs/CONFIGURATION.md)
- Windows client setup & detailed options: [`client/README.md`](client/README.md) · [`client/docs/INSTALL.md`](client/docs/INSTALL.md)

## Credits & License

- **Upstream project & base weights:** [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2) · [LumineResearch/Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) · [Technical Report](https://arxiv.org/abs/2612.02332)
- **License:** [Apache License 2.0](LICENSE)
