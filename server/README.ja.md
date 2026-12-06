<h1 align="center">Lumine2 Server</h1>
<p align="center">Lumine 2 リアルタイム推論エンジン · SASH コンテキスト管理</p>
<p align="center"><a href="README.md">English</a> · <strong>日本語</strong> · <a href="README.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../README.ja.md">プロジェクト概要</a> · <a href="#quick-start">クイックスタート</a> · <a href="docs/INSTALL.md">インストールガイド</a> · <a href="docs/CONFIGURATION.md">設定リファレンス</a> · <a href="../client/README.ja.md">クライアント</a></p>

Qwen3.5-9B をベースとした Lumine 2 向けのリアルタイム推論エンジンおよび OpenAI 互換 API です。**SASH（Sliding-And-Sawtooth Hybrid）推論** によりエピソード履歴（長期）と直近履歴（短期）を併用し、長時間の連続ゲームプレイを維持します。

<a id="deployment"></a>

**動作要件:**
- **上流 FP8 版:** Linux / WSL2 · Python 3.13 · CUDA 13.0 / 13.3 · NVIDIA RTX 5090 (SM120) / H100 (SM90)
- **本フォーク（SM80+ / W4A16 対応）:** Linux / WSL2 / Google Colab · Python 3.11–3.13 · CUDA 12.4–13.3 · NVIDIA A100 (SM80) / RTX 30 シリーズ (SM86) / L4・RTX 40 シリーズ (SM89)。[`requirements-sm80.txt`](requirements-sm80.txt) および事前 4-bit 量子化モデル [`sho0501/Lumine2-EN-4bit-W4A16`](https://huggingface.co/sho0501/Lumine2-EN-4bit-W4A16) を使用します（`WEIGHT_QUANT=auto|w4a16`）。

<details>
<summary>構成ガイド: ローカル WSL2 または独立 Linux サーバー</summary>

### なぜ Server は Linux 環境を使うのか？

Server の高速推論は PyTorch / CUDA、FlashAttention、Triton、およびカスタム CUDA カーネル拡張に依存しており、現在のビルド・インストール手順は Linux を対象としています。Windows ネイティブ環境での Server 実行は検証されていないため、Linux または WSL2 上での実行を推奨します。

### 1 台の Windows PC の場合: WSL2 推奨

ゲームと Client は Windows 側でそのまま動作させ、Server だけを [WSL2（Windows Subsystem for Linux）](https://learn.microsoft.com/en-us/windows/wsl/about) 上の Ubuntu などで起動します。NVIDIA ドライバーは Windows 側、CUDA Toolkit と Server 用 Python 環境は WSL2 側に入れ、Client からは `http://localhost:8000` で接続します。同一 PC 上でゲームとモデルが VRAM を共有するため、[環境と VRAM 要件](docs/INSTALL.md#step-1)に合わせて `MAX_LEN` 等を調整してください。

### Windows Client + 別 Linux GPU サーバー: WSL2 不要

別の Linux GPU ホストや Google Colab（`cloudflared` トンネル経由など）で Server を動かす場合、**Windows PC 側に WSL2 は不要**です。Linux 側で直接 Server を起動し、Client からサーバー URL を指定して接続してください。

| 構成 | Server の実行環境 | Client 接続先 URL |
|---|---|---|
| 同一 Windows PC | ローカル WSL2 の Linux 環境 | `http://localhost:8000` |
| Windows PC + 別 Linux GPU サーバー | Linux サーバー（WSL2 不要） | `http://<server-address>:8000` |

</details>

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="33%" align="center" valign="top"><p align="center"><sub>01</sub><br><a href="#step-1"><strong>Server 導入</strong></a><br><sub>環境とモデル準備</sub></p></td>
    <td width="34%" align="center" valign="top"><p align="center"><sub>02</sub><br><a href="#step-2"><strong>Server 起動</strong></a><br><sub>ロードとウォームアップ</sub></p></td>
    <td width="33%" align="center" valign="top"><p align="center"><sub>03</sub><br><a href="#step-3"><strong>動作確認</strong></a><br><sub>ヘルスチェック</sub></p></td>
  </tr>
</table>

<a id="quick-start"></a>

## 1. クイックスタート

<a id="step-1"></a>

### 1.1 Server の導入

#### SM80+ / W4A16 フォーク（RTX 30 / 40・L4・A100）

リポジトリルートで [`colab/install_sm80_deps.py`](../colab/install_sm80_deps.py) を実行し、`server/.venv`（Python 3.12 + CUDA 12.8 + `sgl-kernel` Marlin + `flash-attn`）を構築します：

```bash
hf download sho0501/Lumine2-EN-4bit-W4A16 --local-dir ~/models/Lumine2-EN-4bit-W4A16
python colab/install_sm80_deps.py --server-dir server --venv-dir server/.venv --python-version 3.12 --wheel-cache-dir ""
```

#### 上流 FP8 環境（RTX 5090 / H100）

WSL2 / Linux ターミナルで `server/` に入り、`install.sh` を実行します：

```bash
bash install.sh --model-path /path/to/model
```

> **12 GB クラス SM89+ GPU（RTX 4070 等）:** `W4A16_PREFILL_FP8=auto` により、約 1 層分の共通スクラッチ（約 96 MB）だけを使って Marlin INT4 重みをオンザフライで FP8 Tensor Core へ展開する **Streaming 1-Layer FP8 Prefill** が自動有効になります（VRAM 常駐増なし）。

<a id="step-2"></a>

### 1.2 Server の起動

SM80+ / W4A16 環境（例: L4 / RTX 4090 で FP8 KV キャッシュを使う場合）:

```bash
cd server
MODEL_PATH=~/models/Lumine2-EN-4bit-W4A16 KV_CACHE_DTYPE=fp8 MAX_LEN=32768 bash start.sh --port 8000 --idle-reset-secs 3600
```

`Uvicorn running on ...:8000` が表示されたら、そのままターミナルを開いた状態にします（インストール時にモデルパスを保存済みの場合は `bash start.sh --idle-reset-secs 3600` のみで起動できます）。

<details>
<summary>補足: サンプリング設定・Reasoning モード / Instant モード</summary>

- **Thought サンプリング:** `--reasoning-temperature 1.0`, `--reasoning-top-p 0.95`
- **Action サンプリング:** `--action-temperature 1.0`, `--action-top-p 0.99`

**Reasoning モード（既定）:** 行動前に思考を行います。直前 119 ターン思考がない場合、120 ターン目（`--force-thinking-steps 120`）で強制的に思考して直近履歴をリセットします（`-1` で無効化）。

```bash
bash start.sh --reasoning \
  --reasoning-temperature 1.0 --reasoning-top-p 0.95 \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 120 --reasoning-history-rounds 15 \
  --force-thinking-steps 120 --idle-reset-secs 3600
```

**Instant モード（`--no-reasoning`）:** 思考を行わず行動のみを生成し、直近 135 フレーム（`--action-window-frames 135`）を保持します。

```bash
bash start.sh --no-reasoning \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 135 --idle-reset-secs 3600
```

総ステップ数の上限は Client 側の `--max-steps` で指定します。詳細は [Configuration](docs/CONFIGURATION.md#startup-examples) を参照してください。

</details>

<a id="step-3"></a>

### 1.3 動作確認

別のターミナルで以下を実行します：

```bash
curl --fail http://localhost:8000/health
```

レスポンスに `"status": "ok"` および `"engine": "sash"` が含まれていれば準備完了です。続いて [Lumine2 Client](../client/README.ja.md) を Windows 側で起動して接続します。停止するには **Ctrl+C** を押してください。

<a id="architecture"></a>

## 2. アーキテクチャ概要

SASH はコンテキストを 2 種類の時間スケールで管理します。**エピソード履歴（Episodic history）** は数分にわたる「観察（O）→ 推論（R）→ 行動（A）」のまとまりをスライディングウィンドウで保持し、**直近履歴（Recent history）** は連続した「観察・行動」フレームペアを保持します。新しい推論が行われると、そのエピソードが長期履歴へ昇格するとともに直近履歴がノコギリ歯状（Sawtooth）にリセットされます。

デフォルトでは最大 **15 個の推論エピソード** と **120 フレームの直近履歴**（5 Hz 時で約 24 秒）を保持します。更新規則・アクション専用モード・カーネル実装の詳細は [Architecture](docs/ARCHITECTURE.md) を参照してください。

<a id="using-the-server"></a>
<a id="command-line-flags-python--m-sashserver"></a>

## 3. 詳細ドキュメント

| 目的 | ドキュメント |
|---|---|
| インストール・重み準備・起動と検証 | [Installation](docs/INSTALL.md) |
| 保存先パス・VRAM 要件の確認 | [Paths and storage](docs/INSTALL.md#storage) · [Environment and VRAM](docs/INSTALL.md#step-1) |
| SASH・Attention カーネル・2 GPU 実行の理解 | [Architecture and implementation](docs/ARCHITECTURE.md) |
| モード・コンテキスト・起動オプションの調整 | [Configuration](docs/CONFIGURATION.md) · [Command-line arguments](docs/CONFIGURATION.md#command-line) |
| 独自クライアントとの連携 | [API requests, action parsing and session rules](docs/API.md) |
| GPU カーネル・ウォームアップ・回帰テストの実行 | [Developer checks](docs/INSTALL.md#step-5) |

ゲーム操作には [Lumine2 Client](../client/README.ja.md) を使用します。独自クライアントを使う場合は、`POST /v1/chat/completions` にシステムプロンプトと現在フレームを送信してください（履歴と KV キャッシュは Server 側が維持します）。

## 4. ソース構成

<details>
<summary>ディレクトリとモジュール一覧</summary>

```text
server/
├── install.sh           環境および依存パッケージ導入
├── start.sh             モデル読み込み・サーバー起動
├── sash/
│   ├── server.py        HTTP エンドポイント・セッション管理
│   ├── engine.py        推論エンジン・モデル実行
│   ├── config.py        設定と既定値
│   ├── check_install.py 依存・カーネル・ウォームアップ検証
│   ├── assets/          プロンプト・MTP 下書き語彙
│   ├── protocol/        アクションプロトコル・エピソード履歴管理
│   ├── kernels/         CUDA / Triton カーネル（SM80+ W4A16 Marlin / FP8 / Paged-KV）
│   └── diagnostics/     推論診断・プロファイリング
├── tests/               ユニット・GPU・サーバーテスト
└── docs/                インストール・設定・アーキテクチャ・API ドキュメント
```

モジュール責務と実行スタックの詳細は [Source map](docs/ARCHITECTURE.md#source-map) を参照してください。

</details>

## 5. 謝辞

SM120 FP8 TMA FMHA 実装に関して [FlashInfer](https://github.com/flashinfer-ai/flashinfer) および [NVIDIA CUTLASS / CuTeDSL](https://github.com/NVIDIA/cutlass) に感謝します。外部コードの帰属表示は [LICENSE](LICENSE) 末尾に記載されています。

## 6. ライセンス

Lumine 2 のコードおよびドキュメントは [Apache License 2.0](../LICENSE) の下で提供されています。
