<h1 align="center">Lumine 2 — SM80+ (Ampere / Ada) 与 4-bit (W4A16) 移植分支</h1>

<p align="center">
  <a href="https://github.com/LumineResearch/Lumine2"><img src="https://img.shields.io/badge/Upstream-LumineResearch%2FLumine2-0077ff?style=for-the-badge" alt="上游仓库"></a>
  <a href="https://huggingface.co/sho0501/Lumine2-EN-W4A16"><img src="https://img.shields.io/badge/4--bit_Model-sho0501%2FLumine2--EN--W4A16-ff9d00?style=for-the-badge&logo=huggingface&logoColor=white" alt="4-bit 模型权重"></a>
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
| **SM89** | Colab L4 (24 GB)、RTX 4070 / 4080 / 4090 | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | 默认 `bf16`（支持手动开启 `fp8`） |
| **SM90 / SM120** | H100、RTX 5090 *（保留上游路径）* | FP8（或 W4A16） | FA3 (`sm90`) / FA2 (`sm120`) | `fp8` |

---

## 相比上游仓库（`LumineResearch/Lumine2`）的主要改动

1. **架构配置扩展（`server/sash/kernels/arch_profile.py`）**
   - 新增 `sm80`、`sm86`、`sm89` 架构配置，统一使用 FlashAttention-2（`fa2`），并在非 SM90/SM120 架构下安全关闭专属 FP8 融合内核标记（`fused_fp8_decode`、`vit_fp8_opt`、`unified_decode_graph`）。
   - 新增 `KV_CACHE_DTYPE=auto`（SM80/SM86/SM89 默认 `bf16`，SM90/SM120 默认 `fp8`）；在不支持硬件 FP8 的 SM80/SM86 上请求 `fp8` 时自动回退至 `bf16`。
2. **4-bit W4A16 推理与低显存优化（`server/sash/kernels/w4a16_marlin.py` 与 `server/sash/engine.py`）**
   - 自动识别检查点中的 `quant_config.json`（`WEIGHT_QUANT=auto`），通过 `W4A16MarlinLinear`（支持 `marlin` CUDA 扩展、内置 `triton` 内核及 `torch` 参考实现）加载并运行 LLM 主干线性层，同时支持首尾层 BF16 混合精度保留。
   - 为保证精度，以下模块受保护保留 **BF16**（可选 `--vit-8bit` 将 ViT 线性层转为 W8A16 INT8）：Vision Encoder（`model.visual.*`）、`embed_tokens`、`lm_head`、MTP 草稿头（`mtp.*`）、LayerNorm/RMSNorm 及 GDN 微小参数层（`in_proj_a`、`in_proj_b`、`conv1d`、`A_log`、`dt_bias`）。
   - 新增 `EMBED_TOKENS_CPU=1`（将 `embed_tokens` 置于锁页 CPU 内存、仅传回查表向量，零精度损失节省约 1.5–2 GB 显存）、`DISABLE_CUDA_GRAPH=1` Eager 调试模式，以及 `DeviceActionGrammar` 与 MTP 草稿头的 BF16 路径。
3. **CUDA 12.x / Python 3.12 极速部署（`colab/install_sm80_deps.py`）**
   - 将 `server/pyproject.toml` 放宽至 `requires-python = ">=3.11"` 并提供 [`server/requirements-sm80.txt`](server/requirements-sm80.txt)。
   - 通过 `uv venv --python 3.12` 创建隔离虚拟环境（`/content/Lumine2/server/.venv`），使用 constraints 严格锁定 `torch==2.8.0+cu128` 并固定 `triton==3.7.0`（满足 `flash-linear-attention`），快速安装官方预编译 `cp312` `.whl`（`causal-conv1d` 与 `flash-attn`）；内置 SM80+ GPU 预检（防止 Colab T4/SM75 回退）、依赖安装后重新校验真实 `.venv` 与 Google Drive 缓存匹配（`/content/drive/MyDrive/lumine2/wheels`）。

---

## 快速开始

已转换好的 4-bit 模型权重：**[`sho0501/Lumine2-EN-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-W4A16)**（约 8.4 GB，可直接下载使用，无需重新量化）。

### 方式 A：Google Colab（L4 / A100）

打开并按顺序运行英文版 Colab 笔记本 [`colab/test_lumine2_sm80_colab.ipynb`](colab/test_lumine2_sm80_colab.ipynb)：
1. 通过 `uv` 自动创建 Python 3.12 虚拟环境（`/content/Lumine2/server/.venv`），优先使用 Google Drive 缓存及官方预编译 `cp312` wheel 快速安装依赖并实时输出日志。
2. 默认从 Hugging Face Hub 下载 [`sho0501/Lumine2-EN-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-W4A16)。
3. 在 `.venv` 中执行 `sash.check_install --smoke`，启动 `server/start.sh` 并检查 `/health`，随后运行 20 步 720p 连续推理性能测试。
4. 可选启动 `cloudflared` 隧道暴露 `8000` 端口，供 Windows 端 `client/run.py` 直接连接游玩。

### 方式 B：本地 Linux / WSL2（RTX 30 / 40 / A100）

```bash
git clone https://github.com/sho0501/Lumine2-sm80-4bit.git
cd Lumine2-sm80-4bit

# 下载已量化的 4-bit 权重
hf download sho0501/Lumine2-EN-W4A16 --local-dir ~/models/Lumine2-EN-W4A16

# 使用 uv 在 server/.venv 中创建 Python 3.12 环境并快速安装依赖
python colab/install_sm80_deps.py --server-dir server --venv-dir server/.venv --python-version 3.12 --wheel-cache-dir ""

# 启动服务（8-12 GB 显存可加上 EMBED_TOKENS_CPU=1 MAX_LEN=32768 节省约 1.5-2 GB 显存）
cd server
MODEL_PATH=~/models/Lumine2-EN-W4A16 MAX_LEN=32768 bash start.sh --port 8000 --idle-reset-secs 3600
```

### 方式 C：从基础模型重新执行高精度 4-bit 量化（Colab）

如需自行将 `LumineResearch/Lumine2-EN` 或 `LumineResearch/Lumine2` 量化为高精度 W4A16 检查点（支持 AWQ / SmoothQuant+GPTQ、`group_size=64`、首尾层 BF16 保护、游戏操作格式校准及可选 `--vit-8bit`），请运行 [`colab/quantize_lumine2_w4a16.ipynb`](colab/quantize_lumine2_w4a16.ipynb)（对应脚本 [`colab/quantize_lumine2_w4a16.py`](colab/quantize_lumine2_w4a16.py)）。

---

## 常用环境变量说明

| 环境变量 | 默认值 | 说明 |
|---|---:|---|
| `WEIGHT_QUANT` | `auto` | `auto`（检测到 `quant_config.json` 时启用 `w4a16`，否则 `fp8`）、`fp8` 或 `w4a16` |
| `W4A16_BACKEND` | `auto` | `auto`（优先 Marlin CUDA 扩展，其次 Triton）、`marlin`、`triton` 或 `torch` |
| `KV_CACHE_DTYPE` | `auto` | `auto`（SM90/SM120 默认 `fp8`，SM80/SM86/SM89 默认 `bf16`）、`fp8`（SM80/SM86 回退 `bf16`）或 `bf16` |
| `EMBED_TOKENS_CPU` | `0` | 设为 `1` 可将 `embed_tokens` 留在锁页 CPU 内存，节省约 1.5–2 GB 显存（自动启用 Eager 模式） |
| `DISABLE_CUDA_GRAPH` | `0` | 设为 `1` 可关闭 ViT/解码/MTP 的 CUDA Graph 捕获，用于 Eager 数值验证 |
| `MAX_LEN` | `131072` | KV Cache 容量（token 数）；12–24 GB 显存建议设为 `32768` 或 `65536` |

---

## 相关文档

- 移植调研与架构变更说明：[`PORTING_NOTES.md`](PORTING_NOTES.md)
- 服务端说明与配置参考：[`server/README.zh-CN.md`](server/README.zh-CN.md) · [`server/docs/CONFIGURATION.zh-CN.md`](server/docs/CONFIGURATION.zh-CN.md)
- Windows 客户端配置：[`client/README.zh-CN.md`](client/README.zh-CN.md) · [`client/docs/INSTALL.zh-CN.md`](client/docs/INSTALL.zh-CN.md)

## 致谢与开源协议

- **上游项目与基础权重：** [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2) · [LumineResearch/Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) · [技术报告](https://arxiv.org/abs/2612.02332)
- **开源协议：** [Apache License 2.0](LICENSE)
