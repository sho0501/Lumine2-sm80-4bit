<h1 align="center">Lumine 2 — SM80+ (Ampere / Ada) &amp; 4-bit (W4A16) フォーク</h1>

<p align="center">
  <a href="https://github.com/LumineResearch/Lumine2"><img src="https://img.shields.io/badge/Upstream-LumineResearch%2FLumine2-0077ff?style=for-the-badge" alt="Upstream"></a>
  <a href="https://huggingface.co/sho0501/Lumine2-EN-4bit-W4A16"><img src="https://img.shields.io/badge/4--bit_Model-sho0501%2FLumine2--EN--W4A16-ff9d00?style=for-the-badge&logo=huggingface&logoColor=white" alt="4-bit Model"></a>
  <a href="https://huggingface.co/LumineResearch/Lumine2-EN"><img src="https://img.shields.io/badge/Base_Model-Lumine2--EN-ffd21e?style=for-the-badge&logo=huggingface&logoColor=white" alt="Base Model"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green?style=for-the-badge" alt="License"></a>
</p>

<p align="center"><a href="README.md">English</a> · <strong>日本語</strong> · <a href="README.zh-CN.md">简体中文</a></p>

このリポジトリは [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2)（Apache-2.0）の **SM80+ & 4-bit (W4A16) 対応フォーク** です。Visual Studio や CUDA Toolkit のローカルビルド不要で **Windows ネイティブの RTX 4070（12 GB）**・**Colab / Modal L4（24 GB）**・**RTX 30 シリーズ / A100** 上でリアルタイム動作し、既存の **SM90 (H100)**・**SM120 (RTX 5090)** 向け FP8 パスもそのまま維持しています。

---

## 実測ベンチマーク比較（720p 連続推論ループ）

事前量子化モデル [`sho0501/Lumine2-EN-4bit-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-4bit-W4A16)（`ultra-light` W4A16、`KV_CACHE_DTYPE=fp8`）での実測値：

| 環境・構成 | OS / ビルド要件 | Warm Avg 遅延 | Decode / 内訳・精度 | Peak VRAM |
|---|---|---:|---|---:|
| **RTX 4070 12 GB** *（Streaming FP8 Prefill + Marlin DLL）* | **Native Windows**（ビルド不要） | **348.6 ms** *（最速 `328.9 ms`）* | `decode = 49.0 ms`, `MAX_LEN=16384` | **11.0 GB** *（`EMBED_TOKENS_CPU=1` 時 `9.0 GB`）* |
| **RTX 4070 12 GB + Prune 0.50 + STC-Cacher 0.60** *（最速設定・ランチャー既定）* | **Native Windows**（ビルド不要） | **197.6 ms** *（最速 `190.1 ms`）* 静止・低モーション時／**約260〜275 ms** 通常・高モーション時 | 静止時は STC 静止スキップ発動、動作時の実測範囲 `261.9〜287.9 ms` | **11.0 GB** *（`EMBED_TOKENS_CPU=1` 時 `9.0 GB`）* |
| **Modal L4 24 GB** *（Resident FP8 Prefill + Marlin）* | Linux | **366.7 ms** *（P50 `368.3 ms`）* | `decode = 81.8 ms`, MTP 採択率 `97%`, Action Grammar `100%` | **16.4 GB** |
| **公式 RTX 5090 D v2** *（上流 FP8）* | Linux | **136 ms** | 公式ベースライン | **14.1 GB** |

---

## 対応 GPU 一覧

| アーキテクチャ | 対象 GPU | 重み形式 | Attention バックエンド | KV キャッシュ既定値 |
|---|---|---|---|---|
| **SM80** | NVIDIA A100 (40 / 80 GB) | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | `bf16`（`fp8` 指定時は自動フォールバック） |
| **SM86** | RTX 3070 / 3080 / 3090 | W4A16 (`group_size=128`) | FlashAttention-2 (`fa2`) | `bf16`（`fp8` 指定時は自動フォールバック） |
| **SM89** | Colab L4 (24 GB)、RTX 4070 / 4080 / 4090 | W4A16 (`group_size=128`) | FlashAttention-2 / SDPA+Triton (Win) | 既定 `bf16`（`fp8` 対応・推奨） |
| **SM90 / SM120** | H100、RTX 5090 *（上流互換維持）* | FP8（または W4A16） | FA3 (`sm90`) / FA2 (`sm120`) | `fp8` |

---

## クイックスタート（サーバー＋クライアント一気通貫ガイド）

事前量子化済み 4-bit チェックポイント：**[`sho0501/Lumine2-EN-4bit-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-4bit-W4A16)**（ディスク容量 約 6.1 GB、再量子化不要）

### 1. サーバー最短手順（Native Windows — 3 行で起動）

**Visual Studio / CUDA Toolkit のインストールは一切不要です。** [`uv`](https://docs.astral.sh/uv/) を導入後、コマンドプロンプトから以下 3 行を実行してください：

```bat
git clone https://github.com/sho0501/Lumine2-sm80-4bit.git
cd Lumine2-sm80-4bit\server
start_windows.bat
```

`start_windows.bat` が以下を自動で行います：
1. `uv` で Python 3.11 仮想環境（`.venv`）と CUDA 12.6 + `triton-windows` 依存関係を構築。
2. ビルド済み C-ABI Marlin カーネル（`lumine2_marlin_win64.dll`）を GitHub Releases からログイン不要で自動ダウンロード＆SHA-256 検証。
3. [`sho0501/Lumine2-EN-4bit-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-4bit-W4A16) を自動取得し、`MAX_LEN=16384`・`KV_CACHE_DTYPE=fp8`・Streaming 1-Layer FP8 Prefill（`W4A16_PREFILL_FP8=auto`）で `http://127.0.0.1:8000` に起動。

> **12 GB GPU でゲームと同時起動する場合:** 起動前に `EMBED_TOKENS_CPU=1` を指定すると Peak VRAM を **11.0 GB → 約 9.0 GB** に抑えられます：
> ```bat
> set EMBED_TOKENS_CPU=1
> start_windows.bat
> ```

<details>
<summary>その他のサーバー導入方法: Google Colab（L4 / A100）・Linux / WSL2・独自 4-bit 量子化</summary>

#### Google Colab（L4 / A100）
[`colab/test_lumine2_sm80_colab.ipynb`](colab/test_lumine2_sm80_colab.ipynb) を上から実行するだけで、`server/.venv` 構築・モデル取得・`/health` 確認・720p ベンチマーク・任意で `cloudflared` トンネル起動まで完了します。

#### ローカル Linux / WSL2（RTX 30 / 40 / A100）
```bash
git clone https://github.com/sho0501/Lumine2-sm80-4bit.git
cd Lumine2-sm80-4bit
hf download sho0501/Lumine2-EN-4bit-W4A16 --local-dir ~/models/Lumine2-EN-4bit-W4A16
python colab/install_sm80_deps.py --server-dir server --venv-dir server/.venv --python-version 3.12 --wheel-cache-dir ""
cd server
MODEL_PATH=~/models/Lumine2-EN-4bit-W4A16 KV_CACHE_DTYPE=fp8 MAX_LEN=32768 bash start.sh --port 8000 --idle-reset-secs 3600
```

#### 元モデルから 4-bit 量子化を行う場合（Colab）
[`colab/quantize_lumine2_w4a16.ipynb`](colab/quantize_lumine2_w4a16.ipynb)（スクリプト本体: [`colab/quantize_lumine2_w4a16.py`](colab/quantize_lumine2_w4a16.py)）を実行してください。

</details>

### 2. クライアント推奨設定（350〜400 ms 級 GPU 向け: RTX 4070 / L4）

初回のみ Windows PowerShell でクライアント環境をインストールします：

```powershell
cd Lumine2-sm80-4bit\client
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

RTX 4070（~349 ms）や L4（~367 ms）では、既定の 1 バッチ再生時間（200 ms）より推論が少し長いため、そのままではバッチ境界ごとに一瞬停止します。クライアント側で処理レートを **約 1/2 速（`--time-scale 1.8`〜`2.0`）** に合わせるだけで、次の推論応答が再生完了前に届くようになり、継ぎ目の停止を抑えて滑らかに操作できます。

**RTX 4070 ローカルで最速設定 ON の場合**（Prune 0.50＋STC-Cacher 0.60：静止・低モーション時 197.6 ms、通常動作時 約260〜275 ms）は推論が速くなるため、**`--time-scale 1.2`〜`1.4`** 付近が推奨です。圧縮 OFF（`VISION_PRUNE_KEEP_RATIO=1.0`、`STC_CACHER_ENABLE=0`）や Modal L4 のサーバーでは従来通り `1.8`〜`2.0` を使ってください。

**推奨起動コマンド例（ウィンドウモードのゲーム＋RTX 4070 / L4 サーバー）：**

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

本フォークで追加された主なクライアント機能：
- **`--time-scale 1.8`（350〜400 ms 級 GPU は `1.8`〜`2.0` 推奨）:** 1 スライス（既定 33.3 ms）をスケーリングし、1 バッチ 360〜400 ms に揃えて推論待ちによる停止を防止します。
- **`--crop-window` ＋ `--process-name`:** 対象ゲームウィンドウのクライアント領域（`GetClientRect` + `ClientToScreen`、マルチモニター・DPI 対応）だけを切り抜いて 720p リサイズし、横のコマンドプロンプト等を AI に見せないようにします。
- **`--mouse-scale auto`（既定）:** `--crop-window` 時に 1920×1080 基準のマウス移動量をウィンドウ解像度比（`win_w/1920`, `win_h/1080`）へ自動補正し、浮動小数点の残差アキュムレータで微小エイムも保持します（例 `--mouse-scale 0.6` で手動調整も可）。
- **スムーズハンドオフ & 高頻度マウス補間（既定有効）:**
  - `LUMINE_SMOOTH_HANDOFF=1`: バッチ境界のグレース待機中（`clamp(0.1, 0.8, batch_s * 0.85)`）に WASD 等のホールドキーを離さず維持します（`0` で無効化）。
  - `LUMINE_MOUSE_INTERP_HZ=100.0`: 1 スライスのマウス移動を 80〜120 Hz に誤差拡散分割して滑らかに送信し、バッチ境界では減衰慣性で繋ぎます（`--no-mouse-inertia` / `LUMINE_MOUSE_INERTIA=0` で慣性無効化）。

停止したいときは **Ctrl+F12** または **Ctrl+C** で即座に全キー解放して終了できます。

---

## 公式リポジトリ（`LumineResearch/Lumine2`）からの主な変更点

1. **アーキテクチャプロファイル拡張（`server/sash/kernels/arch_profile.py`）:** `sm80` / `sm86` / `sm89` 追加、`KV_CACHE_DTYPE=auto` と SM80/SM86 安全フォールバック。
2. **PyTorch 非依存 Windows ネイティブ Marlin DLL（`marlin_csrc/`, `marlin_c_loader.py`）:** CUDA Graph 完全互換の純 C ABI 共有ライブラリを `ctypes` 経由でロードし、ローカルでの VS / CUDA Toolkit ビルドを不要化。
3. **Streaming 1-Layer FP8 Prefill（`w4a16_stream_fp8.py`, `w4a16_marlin.py`）:**
   - 20 GB 以上（L4 等）では FP8 重みを常駐キャッシュして `torch._scaled_mm` で Prefill。
   - 20 GB 未満の SM89+（RTX 4070 12 GB 等）では `W4A16_PREFILL_FP8=auto` で自動的に `streaming` となり、1 層分の共通スクラッチ（約 96 MB）へ Marlin INT4 重みをオンザフライ展開して FP8 Tensor Core を活用（デコードは Marlin W4A16 維持）。
4. **Windows CUDA Graph 対応 Split-K GQA Triton / 高速 SDPA / `_scaled_mm` フォールバック（`attention_backend.py`, `vit_fp8.py`, `fp8_fallback.py`）:** グラフキャプチャ中の CPU 同期排除、SDPA 最速バックエンド自動ベンチ選択、Triton 3.9（`triton-windows`）互換対応。
5. **クライアントリアルタイム補間 & ウィンドウクロップ（`client/lumine2_client/`）:** `--crop-window`・`--time-scale`・`--mouse-scale`・スムーズハンドオフ・100 Hz マウス補間を追加。

---

## 主な環境変数

| 環境変数 | 既定値 | 説明 |
|---|---:|---|
| `WEIGHT_QUANT` | `auto` | `auto`（`quant_config.json` 検出時は `w4a16`、なければ `fp8`）、`fp8`、`w4a16` |
| `W4A16_BACKEND` | `auto` | `auto`（CUDA `marlin` 優先、なければ `triton` / `torch`）、`marlin`、`triton`、`torch` |
| `W4A16_PREFILL_FP8` | `auto` | `auto`（SM89+ `>= 20 GB` で常駐、`20 GB` 未満で `streaming` 1 層展開）、`streaming`、`1`、`0` |
| `W4A16_STREAM_FP8_MIN_M` | `256` | Streaming FP8 Prefill を発動する最小トークン数 `M`（未満は Marlin W4A16） |
| `VIT_WEIGHT_DTYPE` | `auto` | `auto`（SM89+ は `fp8`、その他は `>= 14 GB` で `bf16` / `<= 12 GB` で `w8a16`）、`fp8`、`bf16`、`w8a16` |
| `KV_CACHE_DTYPE` | `auto` | `auto`（SM90/SM120 は `fp8`、SM80/SM86/SM89 は `bf16`）、`fp8`（SM89 で推奨）、`bf16` |
| `EMBED_TOKENS_CPU` | `auto` | `auto`（VRAM `< 10 GB` で CPU オフロード）、`1`（4070 で約 9 GB 動作）、`0` |
| `MAX_LEN` | `131072` | KV キャッシュ容量（`start_windows.bat` では 12 GB 向けに `16384` を既定設定） |

> **BF16 KV キャッシュ（上流補足）:** 技術報告書の完全なゲームプレイ性能を再現したい場合は `KV_CACHE_DTYPE=bf16`（例: `KV_CACHE_DTYPE=bf16 bash start.sh --idle-reset-secs 3600`）を設定してください。FP8 KV キャッシュと比べて若干精度が向上しますが、VRAM 消費と推論時間が増加するため大容量 GPU が推奨されます。

---

## SM75 / Turing 対応（Google Colab T4 16 GB・RTX 20 シリーズ）

コンピュートケイパビリティ 8.0 未満の GPU（Turing：T4、RTX 2060〜2080 Ti）は自動検出され、専用のフォールバック構成に切り替わります。フラグは不要で、SM80+ の挙動は変わりません。

- **計算は FP16**（Turing には BF16 テンソルコアがないため）。RMSNorm・Softmax・Gated DeltaNet のリダクションは FP32 累積を維持します。
- **W4A16**：Marlin は SM80+ 必須のため、Decode は Triton W4A16 Split-K GEMV、Prefill は INT4→FP16 を層ごとのスクラッチへ展開して cuBLAS（`W4A16_BACKEND` は auto で `triton` に解決）。
- **Attention**：SDPA（`EFFICIENT_ATTENTION`）＋ CUDA グラフ安全な Triton Split-K KV Attention。**KV キャッシュ**は `KV_CACHE_DTYPE=fp16` が既定（`auto` のままにしてください）で、`MAX_LEN=16384` でも 16 GB に余裕で収まります。
- CUDA 版 `causal_conv1d`（SM80+ ビルド）はポータブルな PyTorch フォールバックへ切替。`fla` の Triton Gated DeltaNet カーネルは FP16 のまま動作します。
- 視覚圧縮＋STC-Cacher もそのまま使えます。Modal 実機 T4（16 GB）で検証済み：`/health` OK（`vit=fp16`）、720p／480p とも Action Grammar 10/10、Prefill ロジットに NaN/Inf なし、ピーク VRAM 約13.2〜13.7 GB（Prune+STC ON/OFF、文法ヘッド用の FP16 密コピー約0.8 GB を含む）。Decode は行-per-program の専用 GEMV カーネル（T4 実測 M=1 で約170 GB/s、M=4 で約70〜90 GB/s。GEMM 形状カーネルは SM75 で `tl.dot` がエミュレーションになり約10 GB/s だった）で、1 アクションステップ約1.0〜2.0 秒（decode 約0.45 秒）。リアルタイム用途ではなく動作確認・試用向けです。

---

## 視覚トークン圧縮＋STC-Cacher（最速設定・ランチャーではデフォルト ON）

エンジン本体ではデフォルト OFF の、環境変数で切り替えられる2つの最適化です（起動スクリプトが有効化します）。

- **GeoPrune＋STC-Pruner＋DriveSink 風補償**（`VISION_PRUNE_*`）: ViT の後段で、空間残差エネルギー（GeoPrune、主成分は3ステップべき乗法で除去）と前フレームとの時間変化（STC-Pruner）をブレンドして視覚トークンをスコアリングし、上位 `VISION_PRUNE_KEEP_RATIO` の割合だけを元の順序・元の3D M-RoPE 座標のまま保持します。落としたトークンは、その平均特徴 × `VISION_PRUNE_SINK_ALPHA` を `<|vision_start|>` 埋め込みへ加算して補償します。
- **STC-Cacher**（`STC_CACHER_*`）: ViT 内部で先頭 `STC_CACHER_SPLIT_LAYER` 層だけ全パッチを実行し、変化の大きい上位 `STC_CACHER_ACTIVE_RATIO` のパッチだけ残りの層を通し、他は前フレームの特徴を再利用します。静止フレームでは残りの層を丸ごとスキップし、`STC_CACHER_REFRESH_EVERY` ステップごとにフル計算します。

Modal L4 実測（FP8 KV、実ゲームフレーム、高モーション区間：サイバーパンク2077 @1800秒＋原神 @60秒、計40ステップ、prune 0.50 / sink 0.15 / STC active 0.60）:

| 指標 | ベースライン | Prune＋STC-Cacher |
|---|---:|---:|
| Prefill 合計（ViT＋LLM） | 406.9 ms | **302.9 ms（−25.6%）** |
| ViT | 72.4 ms | **47.7 ms（−34%）** |
| LLM prefill | 334.4 ms | 255.2 ms |
| KL（対ベースライン） | — | 0.0526 |
| Key F1 / Exact | — | 1.000 / 1.000 |
| 行動文法 | 40/40 | 40/40 |

低モーション区間では ViT がさらに短縮します（73.4 → 42.4 ms、完全静止フレームでは約10 ms）。精度100%に戻すには `VISION_PRUNE_KEEP_RATIO=1.0` と `STC_CACHER_ENABLE=0` を設定してください。

**RTX 4070 12 GB・ネイティブ Windows 実機**（ビルド不要、Streaming FP8、`MAX_LEN=16384`、`KV_CACHE_DTYPE=fp8`）でも計測済みです。圧縮なしの 720p フルは warm 平均 348.6 ms・VRAM 11.0 GB、最速設定（Prune 0.50＋STC-Cacher 0.60）では STC 静止スキップが発動する静止・低モーション時に **197.6 ms**（最速 190.1 ms、200 ms 切り達成）、通常・高モーション時に **約260〜275 ms**（実測 261.9〜287.9 ms）で、VRAM は同じ **11.0 GB**（11272 MiB / 12282 MiB、`EMBED_TOKENS_CPU=1` で約9.0 GB）でした。

**Windows:** `server\start_windows.bat` が未設定の環境変数に最速設定を自動適用します。
**Linux / WSL2:** インストーラ状態に依存しない uv ランチャーを使ってください。

```bash
cd server
bash start_linux.sh                      # 最速設定がデフォルト ON
DRY_RUN=1 bash start_linux.sh            # 解決済み設定の表示のみ
VISION_PRUNE_KEEP_RATIO=1.0 STC_CACHER_ENABLE=0 bash start_linux.sh  # 精度100%
```

---

## ドキュメント

- 移植調査ノート・変更点詳細：[`PORTING_NOTES.md`](PORTING_NOTES.md)
- サーバー概要・全設定一覧：[`server/README.ja.md`](server/README.ja.md) · [`server/docs/CONFIGURATION.md`](server/docs/CONFIGURATION.md)
- Windows クライアント導入：[`client/README.ja.md`](client/README.ja.md) · [`client/docs/INSTALL.md`](client/docs/INSTALL.md)

## クレジット & ライセンス

- **上流リポジトリ & ベースモデル:** [LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2) · [LumineResearch/Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) · [Technical Report](https://arxiv.org/abs/2612.02332)
- **ライセンス:** [Apache License 2.0](LICENSE)
