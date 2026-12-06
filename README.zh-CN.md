<h1 align="center">Lumine 2 — SM80+ (Ampere / Ada) 与 4-bit (W4A16) 移植分支</h1>

<p align="center">
  <a href="https://github.com/LumineResearch/Lumine2"><img src="https://img.shields.io/badge/Upstream-LumineResearch%2FLumine2-0077ff?style=for-the-badge" alt="上游仓库"></a>
  <a href="https://huggingface.co/sho0501/Lumine2-EN-4bit-W4A16"><img src="https://img.shields.io/badge/4--bit_Model-sho0501%2FLumine2--EN--W4A16-ff9d00?style=for-the-badge&logo=huggingface&logoColor=white" alt="4-bit 模型权重"></a>
  <a href="https://huggingface.co/LumineResearch/Lumine2-EN"><img src="https://img.shields.io/badge/Base_Model-Lumine2--EN-ffd21e?style=for-the-badge&logo=huggingface&logoColor=white" alt="基础模型"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green?style=for-the-badge" alt="开源协议"></a>
</p>

<p align="center"><a href="README.md">English</a> · <a href="README.ja.md">日本語</a> · <strong>简体中文</strong></p>

本仓库是 [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2)（Apache-2.0）的 **SM80+ 与 4-bit (W4A16) 兼容分支**。在完整保留官方实时推理引擎特性（**SASH** 双时间尺度记忆、**Action Grammar** 语法约束、**MTP** 推测解码、OpenAI 兼容 API 与 `/health` 接口）的基础上，将 `server/sash/` 移植至 **NVIDIA Ampere / Ada 显卡**（Google Colab L4 / A100、RTX 30 / 40 系列），同时不破坏上游 **SM90 (H100)** 与 **SM120 (RTX 5090)** 的 FP8 推理路径。

---

## 支持的 GPU 列表

| 架构 | 支持显卡 | 权重量化格式 | 注意力后端 | 默认 KV Cache |
|---|---|---|---|---|
| **SM80** | NVIDIA A100 (40 / 80 GB) | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | `bf16`（请求 `fp8` 时自动回退） |
| **SM86** | RTX 3070 / 3080 / 3090 | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | `bf16`（请求 `fp8` 时自动回退） |
| **SM89** | Colab L4 (24 GB)、RTX 4070 / 4080 / 4090 | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | 默认 `bf16`（支持并推荐启用 `fp8`） |
| **SM90 / SM120** | H100、RTX 5090 *（保留上游路径）* | FP8（或 W4A16） | FA3 (`sm90`) / FA2 (`sm120`) | `fp8` |

---

## 实测性能基准（NVIDIA L4 / SM89 / 720p / `KV_CACHE_DTYPE=fp8`）

使用 [`sho0501/Lumine2-EN-4bit-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-4bit-W4A16)（`ultra-light` 权重）在 NVIDIA L4（22.49 GB 显存）上执行 20 步 720p 连续推理的实测结果：

- **Warm Avg 延迟：** **366.74 ms**（Step 2–8: `342.4–355.0 ms` | **P50:** `368.34 ms` | **P95:** `389.28 ms` | **GPU Wall:** `352.54 ms`）
- **分阶段耗时：** `vit` **73.52 ms** + `llm_prefill` **197.21 ms** + `decode` **81.81 ms**（MTP `accept_rate`: **0.97**）
- **Peak VRAM：** **16.39 GB / 22.49 GB**（*小于 20 GB 显存的 GPU 上 `W4A16_PREFILL_FP8=auto` 会自动关闭并维持在 **约 10.4 GB** 显存运行*）
- **Action Grammar 合规率：** **20/20 (100.0%)**

---

## 相比上游仓库（`LumineResearch/Lumine2`）的主要改动

1. **架构配置扩展（`server/sash/kernels/arch_profile.py`）**
   - 新增 `sm80`、`sm86`、`sm89` 架构配置，统一使用 FlashAttention-2（`fa2`），并在非 SM90/SM120 架构下安全关闭 Hopper/Blackwell 专属内核标记（`fused_fp8_decode`、`vit_fp8_opt`、`unified_decode_graph`）。
   - 新增 `KV_CACHE_DTYPE=auto`（SM80/SM86/SM89 默认 `bf16`，SM90/SM120 默认 `fp8`）；在不支持硬件 FP8 的 SM80/SM86 上请求 `fp8` 时自动回退至 `bf16`。
2. **W4A16 Marlin + Hybrid FP8 Prefill 与 Triton 融合内核（`server/sash/kernels/w4a16_marlin.py`, `paged_kv.py`, `engine.py`）**
   - 自动识别 `quant_config.json`（`WEIGHT_QUANT=auto`），通过原生 CUDA **Marlin**（`sgl-kernel==0.3.14.post1+cu128` + `libnuma1`，附带 Triton / PyTorch 回退）执行 4-bit LLM 线性层。
   - **Hybrid FP8 Prefill（`W4A16_PREFILL_FP8=auto`）：** 在总显存 >= 20 GB 的 SM89+ GPU 上，加载时缓存按张量 FP8 权重，Prefill（`M >= 64`）走 `torch._scaled_mm(..., use_fast_accum=True)`，Decode（`M < 64`）保持 4-bit **Marlin**。
   - **Pad-16 Triton 融合尾处理（SMEM <= 99 KB，数值等价）：** 单通道融合 Residual+GemmaRMSNorm+FP8、SiLU×Mul+FP8、Sigmoid×Mul+FP8、GDN Gated RMSNorm+FP8，并新增 `lm_head` 专用 `W8A16Linear` INT8 Triton GEMV 与 SM89+ 硬件 FP8 ViT / FP8 MTP Prefill。
   - **SM89 Paged-KV 单通道直读直写（`paged_kv.py` / `kv_backend.py`）：** 通过 `paged_append_kv_bf16_to_fp8` 与 `paged_gather_kv_fp8_to_bf16` 在寄存器内完成 FP8⇄BF16 转换，消除中间索引与临时缓冲。
   - **`EMBED_TOKENS_CPU=auto`：** 显存 >= 10 GB 时保留 `embed_tokens` 在 GPU 并启用 CUDA Graph；显存 < 10 GB 时自动卸载到锁页 CPU 内存（`DISABLE_CUDA_GRAPH=1`），节省约 1.5–2 GB 显存。
3. **CUDA 12.8 / Python 3.12 极速部署（`colab/install_sm80_deps.py`）**
   - 通过 `uv venv --python 3.12` 创建隔离虚拟环境（`server/.venv`），锁定 `torch==2.8.0+cu128` 与 `triton==3.7.0`，检查/安装 `libnuma1` 并快速安装预编译 `cp312` `.whl`（`causal-conv1d`、`flash-attn` 与 `sgl-kernel==0.3.14.post1+cu128`），支持 SM80+ GPU 预检与 Google Drive 缓存。

---

## 快速开始

已转换好的 4-bit `ultra-light` 模型权重：**[`sho0501/Lumine2-EN-4bit-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-4bit-W4A16)**（磁盘占用约 6.1 GB，可直接运行，无需重新量化）。

### 方式 A：Google Colab（L4 / A100）

打开并按顺序运行英文版 Colab 笔记本 [`colab/test_lumine2_sm80_colab.ipynb`](colab/test_lumine2_sm80_colab.ipynb)：
1. 通过 `uv` 自动创建 Python 3.12 虚拟环境（`/content/Lumine2/server/.venv`），安装 `libnuma1` 与预编译 `causal-conv1d` / `flash-attn` / `sgl-kernel` wheel（支持 Google Drive 缓存）。
2. 默认从 Hugging Face Hub 下载 [`sho0501/Lumine2-EN-4bit-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-4bit-W4A16)。
3. 在 `.venv` 中执行 `sash.check_install --smoke`，使用默认 `KV_CACHE_DTYPE=fp8`、`W4A16_BACKEND=auto`、`EMBED_TOKENS_CPU=auto` 启动 `server/start.sh` 并检查 `/health`，随后运行 20 步 720p 连续推理测试。
4. 可选启动 `cloudflared` 隧道暴露 `8000` 端口，供 Windows 端 `client/run.py` 直接连接游玩。

### 方式 B：本地 Linux / WSL2（RTX 30 / 40 / A100）

```bash
git clone https://github.com/sho0501/Lumine2-sm80-4bit.git
cd Lumine2-sm80-4bit

# 下载已量化的 4-bit ultra-light 权重
hf download sho0501/Lumine2-EN-4bit-W4A16 --local-dir ~/models/Lumine2-EN-4bit-W4A16

# 使用 uv 在 server/.venv 中创建 Python 3.12 环境并快速安装依赖（含 libnuma1）
python colab/install_sm80_deps.py --server-dir server --venv-dir server/.venv --python-version 3.12 --wheel-cache-dir ""

# 启动服务（L4 / RTX 4090 推荐开启 KV_CACHE_DTYPE=fp8；小于 10 GB 显存 GPU 自动 CPU 卸载）
cd server
MODEL_PATH=~/models/Lumine2-EN-4bit-W4A16 KV_CACHE_DTYPE=fp8 MAX_LEN=32768 bash start.sh --port 8000 --idle-reset-secs 3600
```

### 方式 C：从基础模型重新执行 4-bit 量化（Colab）

如需自行从 `LumineResearch/Lumine2-EN` 或 `LumineResearch/Lumine2` 量化 W4A16 检查点（`ultra-light` GPTQ + W8A16 ViT/lm_head/embed 或 AWQ / 首尾层保护），请运行 [`colab/quantize_lumine2_w4a16.ipynb`](colab/quantize_lumine2_w4a16.ipynb)（对应脚本 [`colab/quantize_lumine2_w4a16.py`](colab/quantize_lumine2_w4a16.py)）。

---

## 常用环境变量说明

| 环境变量 | 默认值 | 说明 |
|---|---:|---|
| `WEIGHT_QUANT` | `auto` | `auto`（检测到 `quant_config.json` 时启用 `w4a16`，否则 `fp8`）、`fp8` 或 `w4a16` |
| `W4A16_BACKEND` | `auto` | `auto`（优先原生 CUDA `marlin`，其次 `triton` / `torch`）、`marlin`、`triton` 或 `torch` |
| `W4A16_PREFILL_FP8` | `auto` | `auto`（显存 >= 20 GB 的 SM89+ 自动启用：Prefill FP8 + Decode Marlin）、`1` 或 `0` |
| `VIT_WEIGHT_DTYPE` | `auto` | `auto`（SM89+ 使用 `fp8`，其余显卡 >= 14 GB 用 `bf16` / <= 12 GB 用 `w8a16`）、`fp8`、`bf16` 或 `w8a16` |
| `KV_CACHE_DTYPE` | `auto` | `auto`（SM90/SM120 默认 `fp8`，SM80/SM86/SM89 默认 `bf16`）、`fp8`（SM89 推荐；SM80/86 自动回退）或 `bf16` |
| `EMBED_TOKENS_CPU` | `auto` | `auto`（显存 < 10 GB 自动 CPU 卸载，>= 10 GB 保留 GPU 并启用 CUDA Graph）、`1` 或 `0` |
| `DISABLE_CUDA_GRAPH` | `0` | 设为 `1` 可关闭 ViT/解码/MTP 的 CUDA Graph 捕获 |
| `MAX_LEN` | `131072` | KV Cache 容量（token 数）；12–24 GB 显存建议设为 `32768` 或 `65536` |
| `PREFILL_PROFILE` | `0` | 设为 `1` 可在 `_timing.prefill_profile` 输出 W4A16 Prefill 内部各阶段 CUDA 事件耗时 |

> **BF16 KV Cache（上游说明）：** 如需复现技术报告中的完整表现，可在启动 Server 前设置 `KV_CACHE_DTYPE=bf16`（例如 `KV_CACHE_DTYPE=bf16 bash start.sh --idle-reset-secs 3600`）。相比 FP8 KV 缓存，BF16 KV 缓存可略微提升游戏表现，但会占用更多显存并增加推理耗时，通常需要在专业级显卡上使用。

---

## 相关文档

- 移植调研与架构变更说明：[`PORTING_NOTES.md`](PORTING_NOTES.md)
- 服务端说明与配置参考：[`server/README.zh-CN.md`](server/README.zh-CN.md) · [`server/docs/CONFIGURATION.zh-CN.md`](server/docs/CONFIGURATION.zh-CN.md)
- Windows 客户端配置：[`client/README.zh-CN.md`](client/README.zh-CN.md) · [`client/docs/INSTALL.zh-CN.md`](client/docs/INSTALL.zh-CN.md)

## 致谢与开源协议

- **上游项目与基础权重：** [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2) · [LumineResearch/Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) · [技术报告](https://arxiv.org/abs/2612.02332)
- **开源协议：** [Apache License 2.0](LICENSE)
