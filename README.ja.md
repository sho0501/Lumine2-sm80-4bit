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
| **SM89** | Colab L4 (24 GB)、RTX 4070 / 4080 / 4090 | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | 既定 `bf16`（`fp8` 対応・推奨） |
| **SM90 / SM120** | H100、RTX 5090 *（上流互換維持）* | FP8（または W4A16） | FA3 (`sm90`) / FA2 (`sm120`) | `fp8` |

---

## 実測ベンチマーク（NVIDIA L4 / SM89 / 720p / `KV_CACHE_DTYPE=fp8`）

[`sho0501/Lumine2-EN-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-W4A16)（`ultra-light` チェックポイント）を用い、NVIDIA L4（22.49 GB VRAM）上で 720p 連続 20 ステップ推論を実行した実測値です：

- **Warm Avg 遅延:** **366.74 ms**（Step 2〜8: `342.4–355.0 ms` / **P50:** `368.34 ms` / **P95:** `389.28 ms` / **GPU Wall:** `352.54 ms`）
- **ステージ内訳:** `vit` **73.52 ms** + `llm_prefill` **197.21 ms** + `decode` **81.81 ms**（MTP `accept_rate`: **0.97**）
- **Peak VRAM:** **16.39 GB / 22.49 GB**（*20 GB 未満の GPU では `W4A16_PREFILL_FP8=auto` が自動的にオフとなり、**約 10.4 GB** で動作*）
- **Action Grammar 準拠率:** **20/20 (100.0%)**

---

## 公式リポジトリ（`LumineResearch/Lumine2`）からの主な変更点

1. **アーキテクチャプロファイル拡張（`server/sash/kernels/arch_profile.py`）**
   - `sm80` / `sm86` / `sm89` を追加し、FlashAttention-2（`fa2`）を使うとともに SM90/SM120 専用の Hopper/Blackwell フラグ（`fused_fp8_decode`、`vit_fp8_opt`、`unified_decode_graph`）を安全に無効化しました。
   - `KV_CACHE_DTYPE=auto`（SM80/SM86/SM89 では既定 `bf16`、SM90/SM120 では既定 `fp8`）を追加し、ハードウェア FP8 非対応の SM80/SM86 では `fp8` 指定時にも `bf16` へ自動フォールバックします。
2. **W4A16 Marlin + Hybrid FP8 Prefill・Triton 融合最適化（`server/sash/kernels/w4a16_marlin.py`, `paged_kv.py`, `engine.py`）**
   - `quant_config.json` を自動検出し（`WEIGHT_QUANT=auto`）、4-bit LLM 層をネイティブ CUDA **Marlin**（`sgl-kernel==0.3.14.post1+cu128` + `libnuma1`、Triton / PyTorch フォールバック付き）で実行します。
   - **Hybrid FP8 Prefill（`W4A16_PREFILL_FP8=auto`）：** 総 VRAM 20 GB 以上の SM89+ GPU では、ロード時に FP8 重みをキャッシュして Prefill（`M >= 64`）をテンソル単位 `torch._scaled_mm(..., use_fast_accum=True)` で高速計算し、Decode（`M < 64`）は 4-bit **Marlin** のまま動かします。
   - **Pad-16 Triton 融合エピーログ（SMEM 99 KB 以下・数学的等価）：** Residual+GemmaRMSNorm+FP8、SiLU×Mul+FP8、Sigmoid×Mul+FP8、GDN Gated RMSNorm+FP8 の 1 パス融合に加え、`lm_head` 用 `W8A16Linear` INT8 Triton GEMV、SM89+ ハードウェア FP8 ViT・FP8 MTP Prefill を実装しました。
   - **SM89 Paged-KV 1パス直読（`paged_kv.py` / `kv_backend.py`）：** `paged_append_kv_bf16_to_fp8` と `paged_gather_kv_fp8_to_bf16` により、レジスタ上で直接 FP8⇄BF16 変換して余分なインデックス・中間バッファを排除しました。
   - **`EMBED_TOKENS_CPU=auto`：** 総 VRAM 10 GB 以上では `embed_tokens` を GPU に置いて CUDA Graph を有効化し、10 GB 未満の GPU では自動的にピン留め CPU RAM へオフロード（`DISABLE_CUDA_GRAPH=1`）して約 1.5〜2 GB の VRAM を節約します。
3. **CUDA 12.8 / Python 3.12 高速セットアップ（`colab/install_sm80_deps.py`）**
   - `uv venv --python 3.12` で隔離仮想環境（`server/.venv`）を作成し、`torch==2.8.0+cu128`・`triton==3.7.0` 固定、`libnuma1` 導入、ビルド済み `cp312` `.whl`（`causal-conv1d` / `flash-attn` / `sgl-kernel==0.3.14.post1+cu128`）で高速導入します。起動前の SM80+ チェックと Google Drive ホイールキャッシュにも対応しています。

---

## クイックスタート

事前量子化済み `ultra-light` モデル：**[`sho0501/Lumine2-EN-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-W4A16)**（ディスク容量 約 6.1 GB、再量子化不要）

### 方法 A: Google Colab（L4 / A100）

英語版ノートブック [`colab/test_lumine2_sm80_colab.ipynb`](colab/test_lumine2_sm80_colab.ipynb) を開いて上から実行します：
1. `/content/Lumine2/server/.venv`（Python 3.12、`uv` 管理）を作成し、`libnuma1` + 公式ビルド済み `causal-conv1d` / `flash-attn` / `sgl-kernel` `.whl` を高速インストール（Google Drive キャッシュ対応）。
2. デフォルトで Hugging Face Hub から [`sho0501/Lumine2-EN-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-W4A16) をダウンロード。
3. `.venv/bin/python -m sash.check_install --smoke` を実行し、`server/start.sh`（既定 `KV_CACHE_DTYPE=fp8`, `W4A16_BACKEND=auto`, `EMBED_TOKENS_CPU=auto`）を起動・`/health` 確認・720p 画像 20 ステップベンチマークを実行。
4. 必要に応じて `cloudflared` トンネルを起動し、Windows の `client/run.py` から接続可能にします。

### 方法 B: ローカル Linux / WSL2（RTX 30 / 40 / A100）

```bash
git clone https://github.com/sho0501/Lumine2-sm80-4bit.git
cd Lumine2-sm80-4bit

# 事前量子化済み 4-bit ultra-light 重みをダウンロード
hf download sho0501/Lumine2-EN-W4A16 --local-dir ~/models/Lumine2-EN-W4A16

# server/.venv (Python 3.12) を作成して高速インストール（libnuma1 含む）
python colab/install_sm80_deps.py --server-dir server --venv-dir server/.venv --python-version 3.12 --wheel-cache-dir ""

# サーバー起動（L4 / RTX 4090 は KV_CACHE_DTYPE=fp8 推奨、10 GB 未満の GPU は自動で CPU オフロード）
cd server
MODEL_PATH=~/models/Lumine2-EN-W4A16 KV_CACHE_DTYPE=fp8 MAX_LEN=32768 bash start.sh --port 8000 --idle-reset-secs 3600
```

### 方法 C: 元モデルから 4-bit 量子化をやり直す場合（Colab）

`LumineResearch/Lumine2-EN` または `LumineResearch/Lumine2` から W4A16 チェックポイントを作成する場合（`ultra-light` GPTQ + W8A16 ViT/lm_head/embed や AWQ / 先頭・末尾層保護）は、[`colab/quantize_lumine2_w4a16.ipynb`](colab/quantize_lumine2_w4a16.ipynb)（スクリプト本体: [`colab/quantize_lumine2_w4a16.py`](colab/quantize_lumine2_w4a16.py)）を実行してください。

---

## 主な環境変数

| 環境変数 | 既定値 | 説明 |
|---|---:|---|
| `WEIGHT_QUANT` | `auto` | `auto`（`quant_config.json` 検出時は `w4a16`、なければ `fp8`）、`fp8`、または `w4a16` |
| `W4A16_BACKEND` | `auto` | `auto`（ネイティブ CUDA `marlin` 優先、なければ `triton` / `torch`）、`marlin`、`triton`、`torch` |
| `W4A16_PREFILL_FP8` | `auto` | `auto`（VRAM `>= 20 GB` の SM89+ で有効: Prefill FP8 + Decode Marlin）、`1`、`0` |
| `VIT_WEIGHT_DTYPE` | `auto` | `auto`（SM89+ は `fp8`、その他は `>= 14 GB` で `bf16` / `<= 12 GB` で `w8a16`）、`fp8`、`bf16`、`w8a16` |
| `KV_CACHE_DTYPE` | `auto` | `auto`（SM90/SM120 は `fp8`、SM80/SM86/SM89 は `bf16`）、`fp8`（SM89 で推奨 / SM80・86 は自動フォールバック）、`bf16` |
| `EMBED_TOKENS_CPU` | `auto` | `auto`（VRAM `< 10 GB` で CPU オフロード、`>= 10 GB` で GPU + CUDA Graph 有効）、`1`、`0` |
| `DISABLE_CUDA_GRAPH` | `0` | `1` を設定すると ViT / デコード / MTP の CUDA Graph を使わず Eager モードで実行 |
| `MAX_LEN` | `131072` | KV キャッシュ容量（トークン数）。12〜24 GB GPU では `32768` または `65536` を推奨 |
| `PREFILL_PROFILE` | `0` | `1` を設定すると W4A16 prefill 内部の各段階 CUDA イベント計測値を `_timing.prefill_profile` に出力 |

---

## ドキュメント

- 移植調査ノート・変更点詳細：[`PORTING_NOTES.md`](PORTING_NOTES.md)
- サーバー概要・全設定一覧：[`server/README.ja.md`](server/README.ja.md) · [`server/docs/CONFIGURATION.md`](server/docs/CONFIGURATION.md)
- Windows クライアント導入：[`client/README.ja.md`](client/README.ja.md) · [`client/docs/INSTALL.md`](client/docs/INSTALL.md)

## クレジット & ライセンス

- **上流リポジトリ & ベースモデル:** [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2) · [LumineResearch/Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) · [Technical Report](https://arxiv.org/abs/2612.02332)
- **ライセンス:** [Apache License 2.0](LICENSE)
