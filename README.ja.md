<h1 align="center">Lumine 2 — SM80+ (Ampere / Ada) &amp; 4-bit (W4A16) フォーク</h1>

<p align="center">
  <a href="https://github.com/LumineResearch/Lumine2"><img src="https://img.shields.io/badge/Upstream-LumineResearch%2FLumine2-0077ff?style=for-the-badge" alt="Upstream"></a>
  <a href="https://huggingface.co/sho0501/Lumine2-EN-W4A16"><img src="https://img.shields.io/badge/4--bit_Model-sho0501%2FLumine2--EN--W4A16-ff9d00?style=for-the-badge&logo=huggingface&logoColor=white" alt="4-bit Model"></a>
  <a href="https://huggingface.co/LumineResearch/Lumine2-EN"><img src="https://img.shields.io/badge/Base_Model-Lumine2--EN-ffd21e?style=for-the-badge&logo=huggingface&logoColor=white" alt="Base Model"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green?style=for-the-badge" alt="License"></a>
</p>

<p align="center"><a href="README.md">English</a> · <strong>日本語</strong> · <a href="README.zh-CN.md">简体中文</a></p>

このリポジトリは [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2)（Apache-2.0）の **SM80+ & 4-bit (W4A16) 対応フォーク** です。公式のリアルタイム推論エンジン（**SASH** 2段階メモリ、**Action Grammar**、**MTP** 先読み、OpenAI 互換 API、`/health`）を維持したまま、**NVIDIA Ampere / Ada GPU**（Google Colab L4 / A100、RTX 30 / 40 シリーズ）上で動作するように `server/sash/` を移植しています。既存の **SM90 (H100)**・**SM120 (RTX 5090)** 向け FP8 パスもそのまま維持しています。

---

## 対応 GPU 一覧

| アーキテクチャ | 対象 GPU | 重み形式 | Attention バックエンド | KV キャッシュ既定値 |
|---|---|---|---|---|
| **SM80** | NVIDIA A100 (40 / 80 GB) | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | `bf16`（`fp8` 指定時は自動フォールバック） |
| **SM86** | RTX 3070 / 3080 / 3090 | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | `bf16`（`fp8` 指定時は自動フォールバック） |
| **SM89** | Colab L4 (24 GB)、RTX 4070 / 4080 / 4090 | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | 既定 `bf16`（`fp8` の任意有効化に対応） |
| **SM90 / SM120** | H100、RTX 5090 *（上流互換維持）* | FP8（または W4A16） | FA3 (`sm90`) / FA2 (`sm120`) | `fp8` |

---

## 公式リポジトリ（`LumineResearch/Lumine2`）からの主な変更点

1. **アーキテクチャプロファイル拡張（`server/sash/kernels/arch_profile.py`）**
   - `sm80` / `sm86` / `sm89` を追加し、FlashAttention-2（`fa2`）を使うとともに SM90/SM120 専用の融合 FP8 フラグ（`fused_fp8_decode`、`vit_fp8_opt`、`unified_decode_graph`）を安全に無効化しました。
   - `KV_CACHE_DTYPE=auto`（SM80/SM86/SM89 では既定 `bf16`、SM90/SM120 では既定 `fp8`）を追加し、ハードウェア FP8 非対応の SM80/SM86 では `fp8` 指定時にも `bf16` へ自動フォールバックします。
2. **4-bit W4A16 推論・低 VRAM 最適化（`server/sash/kernels/w4a16_marlin.py` / `server/sash/engine.py`）**
   - `quant_config.json` を自動検出し（`WEIGHT_QUANT=auto`）、LLM 本体の線形層を `W4A16MarlinLinear`（`marlin` CUDA 拡張・内蔵 `triton` カーネル・`torch` 参照実装に対応）でロード・推論します。先頭/末尾層の BF16 混合保護にも対応しています。
   - 精度維持のため、Vision Encoder（`model.visual.*`、`--vit-8bit` による W8A16 INT8 圧縮も選択可）、`embed_tokens`、`lm_head`、MTP ドラフトヘッド（`mtp.*`）、LayerNorm / RMSNorm、GDN 微小パラメータ層（`in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`）を保護しています。
   - `EMBED_TOKENS_CPU=1`（`embed_tokens` をピン留め CPU RAM に置き、参照結果のみ GPU へ転送して精度劣化ゼロで約 1.5〜2 GB の VRAM を削減）と `DISABLE_CUDA_GRAPH=1` Eager 検証モード、および `DeviceActionGrammar` / MTP ドラフトヘッドの BF16 パスを追加しました。
3. **CUDA 12.x / Python 3.12 高速セットアップ（`colab/install_sm80_deps.py`）**
   - `server/pyproject.toml` を `requires-python = ">=3.11"` に緩和し、[`server/requirements-sm80.txt`](server/requirements-sm80.txt) を追加しました。
   - `uv venv --python 3.12` で隔離仮想環境（`/content/Lumine2/server/.venv`）を作成し、constraints ファイルで `torch==2.8.0+cu128` を固定＋`triton==3.7.0` を明示導入して `causal-conv1d` / `flash-attn` の公式ビルド済み `cp312` `.whl` を高速導入します。起動前には SM80+ チェック（Colab T4/SM75 フォールバック検出）と依存導入後の実 `.venv` 再プローブによるキャッシュ整合検証を行い、Google Drive キャッシュ（`/content/drive/MyDrive/lumine2/wheels`）にも対応しています。

---

## クイックスタート

事前量子化済み 4-bit モデル：**[`sho0501/Lumine2-EN-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-W4A16)**（約 8.4 GB、再量子化なしですぐ実行可能）

### 方法 A: Google Colab（L4 / A100）

英語版ノートブック [`colab/test_lumine2_sm80_colab.ipynb`](colab/test_lumine2_sm80_colab.ipynb) を開いて上から実行します：
1. `/content/Lumine2/server/.venv`（Python 3.12、`uv` 管理）を作成し、`torch==2.8.0+cu128` 固定＋公式ビルド済み `causal-conv1d` / `flash-attn` `.whl` ＋ Google Drive キャッシュで依存関係を高速インストール（リアルタイムログ出力）。
2. デフォルトで Hugging Face Hub から [`sho0501/Lumine2-EN-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-W4A16) をダウンロード。
3. `.venv/bin/python -m sash.check_install --smoke` を実行し、`server/start.sh`（`.venv` 使用）起動・`/health` 確認・720p 画像 20 ステップ推論ベンチマークを実行。
4. 必要に応じて `cloudflared` トンネルを起動し、Windows の `client/run.py` から接続可能にします。

### 方法 B: ローカル Linux / WSL2（RTX 30 / 40 / A100）

```bash
git clone https://github.com/sho0501/Lumine2-sm80-4bit.git
cd Lumine2-sm80-4bit

# 事前量子化済み 4-bit 重みをダウンロード
hf download sho0501/Lumine2-EN-W4A16 --local-dir ~/models/Lumine2-EN-W4A16

# server/.venv (Python 3.12) を作成して高速インストール
python colab/install_sm80_deps.py --server-dir server --venv-dir server/.venv --python-version 3.12 --wheel-cache-dir ""

# サーバー起動（8〜12 GB GPU の場合は EMBED_TOKENS_CPU=1 MAX_LEN=32768 で約 1.5〜2 GB の VRAM を節約可能）
cd server
MODEL_PATH=~/models/Lumine2-EN-W4A16 MAX_LEN=32768 bash start.sh --port 8000 --idle-reset-secs 3600
```

### 方法 C: 元モデルから高精度 4-bit 量子化をやり直す場合（Colab）

`LumineResearch/Lumine2-EN` または `LumineResearch/Lumine2` から高精度 W4A16 チェックポイントを作成する場合（AWQ / SmoothQuant+GPTQ、`group_size=64`、先頭・末尾 2 層の BF16 保護、ゲーム操作形式キャリブレーション、オプションの `--vit-8bit`）は、[`colab/quantize_lumine2_w4a16.ipynb`](colab/quantize_lumine2_w4a16.ipynb)（スクリプト本体: [`colab/quantize_lumine2_w4a16.py`](colab/quantize_lumine2_w4a16.py)）を実行してください。

---

## 主な環境変数

| 環境変数 | 既定値 | 説明 |
|---|---:|---|
| `WEIGHT_QUANT` | `auto` | `auto`（`quant_config.json` 検出時は `w4a16`、なければ `fp8`）、`fp8`、または `w4a16` |
| `W4A16_BACKEND` | `auto` | `auto`（Marlin CUDA 拡張優先、なければ Triton）、`marlin`、`triton`、または `torch` |
| `KV_CACHE_DTYPE` | `auto` | `auto`（SM90/SM120 は `fp8`、SM80/SM86/SM89 は安全な `bf16`）、`fp8`（SM80/SM86 は `bf16` へフォールバック）、または `bf16` |
| `EMBED_TOKENS_CPU` | `0` | `1` にすると `embed_tokens` を CPU メモリに置き VRAM を約 1.5〜2 GB 削減（自動で Eager モード動作） |
| `DISABLE_CUDA_GRAPH` | `0` | `1` を設定すると ViT / デコード / MTP の CUDA Graph を使わず Eager モードで実行 |
| `MAX_LEN` | `131072` | KV キャッシュ容量（トークン数）。12〜24 GB GPU では `32768` または `65536` を推奨 |

---

## ドキュメント

- 移植調査ノート・変更点詳細：[`PORTING_NOTES.md`](PORTING_NOTES.md)
- サーバー概要・全設定一覧：[`server/README.md`](server/README.md) · [`server/docs/CONFIGURATION.md`](server/docs/CONFIGURATION.md)
- Windows クライアント導入：[`client/README.md`](client/README.md) · [`client/docs/INSTALL.md`](client/docs/INSTALL.md)

## クレジット & ライセンス

- **上流リポジトリ & ベースモデル:** [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2) · [LumineResearch/Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) · [Technical Report](https://arxiv.org/abs/2612.02332)
- **ライセンス:** [Apache License 2.0](LICENSE)
