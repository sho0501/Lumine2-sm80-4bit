---
license: apache-2.0
base_model:
- LumineResearch/Lumine2-EN
base_model_relation: quantized
datasets:
- LumineResearch/Lumine2-data
pipeline_tag: image-text-to-text
tags:
- keyboard-and-mouse
- game-agent
- w4a16
- marlin
- sm80
- sm86
- sm89
- rtx-4070
- windows
---

# Lumine2-EN-4bit-W4A16 — 4-bit W4A16 for 12GB VRAM (RTX 4070 / 3060), Native Windows (No Build)

Pre-quantized **4-bit W4A16 (`ultra-light`)** checkpoint of [LumineResearch/Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) (~6.1 GB total weights on disk), built for real-time game-playing inference on **NVIDIA Ampere / Ada GPUs** (RTX 30 / 40 series, Colab L4, A100) including **Native Windows without Visual Studio or CUDA Toolkit compilation**.

- **Runtime Repository:** [sho0501/Lumine2-sm80-4bit](https://github.com/sho0501/Lumine2-sm80-4bit)
- **Quantization Format:** GPTQ symmetric INT4 (`group_size=128`) for LLM linear layers via CUDA **Marlin** + Streaming/Resident FP8 Prefill; W8A16 for ViT, `embed_tokens`, and `lm_head`.

## Verified Benchmark Comparison (720p Continuous Loop)

| Configuration | Platform / Build | Warm Avg Latency | Notes | Peak VRAM |
|---|---|---:|---|---:|
| **RTX 4070 12 GB** *(Streaming FP8 Prefill + Marlin DLL)* | **Native Windows** (zero build) | **348.6 ms** *(best `328.9 ms`)* | `decode = 49.0 ms`, `MAX_LEN=16384` | **11.0 GB** *(`9.0 GB` w/ `EMBED_TOKENS_CPU=1`)* |
| **RTX 4070 12 GB + Prune 0.50 + STC-Cacher 0.60** *(fastest settings)* | **Native Windows** (zero build) | **197.6 ms** *(best `190.1 ms`)* static / low-motion; **~260–275 ms** normal / high-motion | STC static skip in static scenes; measured `261.9–287.9 ms` in motion | **11.0 GB** *(`9.0 GB` w/ `EMBED_TOKENS_CPU=1`)* |
| **Modal L4 24 GB** *(Resident FP8 Prefill + Marlin)* | Linux | **366.7 ms** *(P50 `368.3 ms`)* | `decode = 81.8 ms`, MTP `97%`, Action Grammar `100%` | **16.4 GB** |
| **Official RTX 5090 D v2** *(Upstream FP8)* | Linux | **136 ms** | Official baseline | **14.1 GB** |

## Quick Start: Native Windows Server (3 Lines, Zero Build)

Requires [`uv`](https://docs.astral.sh/uv/) (no Visual Studio or CUDA Toolkit needed). `start_windows.bat` automatically installs Python 3.11 + CUDA 12.6 dependencies, fetches the prebuilt `lumine2_marlin_win64.dll`, downloads this checkpoint, and starts at `http://127.0.0.1:8000` (`MAX_LEN=16384`):

```bat
git clone https://github.com/sho0501/Lumine2-sm80-4bit.git
cd Lumine2-sm80-4bit\server
start_windows.bat
```

*(When co-running a game on a 12 GB GPU, run `set EMBED_TOKENS_CPU=1` before `start_windows.bat` to lower Peak VRAM to **~9.0 GB**.)*

<details>
<summary>Linux / WSL2 &amp; Google Colab</summary>

- **Google Colab (L4 / A100):** Open [`colab/test_lumine2_sm80_colab.ipynb`](https://github.com/sho0501/Lumine2-sm80-4bit/blob/main/colab/test_lumine2_sm80_colab.ipynb).
- **Linux / WSL2 (uv launcher, fastest settings ON by default):**
  ```bash
  git clone https://github.com/sho0501/Lumine2-sm80-4bit.git && cd Lumine2-sm80-4bit/server
  bash start_linux.sh   # creates .venv via uv, downloads this checkpoint, starts the server
  ```
  The full installer-based flow (`colab/install_sm80_deps.py` + `start.sh`) remains available; see the repository README.

</details>

## Fastest Settings: Vision-Token Pruning + STC-Cacher

Both launchers enable these by default (engine defaults stay OFF;
`VISION_PRUNE_KEEP_RATIO=1.0` + `STC_CACHER_ENABLE=0` restores 100%
accuracy):

- `VISION_PRUNE_KEEP_RATIO=0.50`, `VISION_PRUNE_SINK_ALPHA=0.15` —
  GeoPrune + STC-Pruner keep half the vision tokens after the ViT, with
  DriveSink-style compensation of the dropped tokens.
- `STC_CACHER_ENABLE=1`, `STC_CACHER_ACTIVE_RATIO=0.60` — STC-Cacher
  reuses unchanged ViT patches across frames.

Measured on Modal L4 (FP8 KV, high-motion game segments, 40 steps):
prefill total 406.9 → **302.9 ms (−25.6%)**, ViT 72.4 → **47.7 ms (−34%)**,
KL 0.0526, Key F1 1.000, Exact 1.000, action grammar 40/40.

Measured on a real RTX 4070 12 GB (native Windows, zero build, Streaming
FP8, `MAX_LEN=16384`): the uncompressed 720p loop is 348.6 ms warm average
at 11.0 GB VRAM; with the fastest settings it is **197.6 ms** (best
190.1 ms) in static / low-motion scenes and **~260–275 ms** (measured
261.9–287.9 ms) in normal / high-motion scenes, still at 11.0 GB VRAM
(11272 MiB / 12282 MiB; ~9.0 GB with `EMBED_TOKENS_CPU=1`).

## Recommended Windows Client Settings (RTX 4070 / L4)

For ~350–370 ms GPUs, set `--time-scale 1.8` to match batch playback speed (~1/2x) with inference latency so movement and camera motion stay smooth without batch-boundary pauses, and pair `--crop-window` with `--mouse-scale auto` when running windowed. **Exception:** with the fastest settings ON on a local RTX 4070 (197.6 ms static / low-motion, ~260–275 ms normal motion), `--time-scale 1.2`–`1.4` fits better; keep `1.8`–`2.0` when compression is OFF or the server is on Modal L4:

```powershell
cd Lumine2-sm80-4bit\client
powershell -ExecutionPolicy Bypass -File .\install.ps1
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

## License & Citation

- **License:** Apache-2.0 (inherited from [LumineResearch/Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN))
- **Paper:** [Lumine 2 Technical Report](https://arxiv.org/abs/2612.02332)
