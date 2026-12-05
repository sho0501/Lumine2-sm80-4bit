<h1 align="center">Lumine2 Client</h1>
<p align="center">Windows ゲーム操作・リアルタイム評価クライアント</p>
<p align="center"><a href="README.md">English</a> · <strong>日本語</strong> · <a href="README.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../README.ja.md">プロジェクト概要</a> · <a href="#quick-start">クイックスタート</a> · <a href="docs/INSTALL.md">インストール</a> · <a href="docs/CONFIGURATION.md">設定リファレンス</a> · <a href="../server/README.ja.md">サーバー</a></p>

ゲーム画面をキャプチャしてモデルサーバーへ送信し、返されたキーボード／マウス入力をリアルタイムに実行します。ゲームが進行している間に次の推論と入力実行を並列に行い、各ステップの結果とタイミングを JSONL ログへ記録します。

**動作要件:** Windows · Python 3.10 以上 · 起動済みのゲーム · 到達可能な Lumine 2 サーバー

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="33%" align="center" valign="top"><p align="center"><sub>01</sub><br><a href="#step-1"><strong>Client 導入</strong></a><br><sub>Python 仮想環境</sub></p></td>
    <td width="34%" align="center" valign="top"><p align="center"><sub>02</sub><br><a href="#step-2"><strong>ゲーム準備</strong></a><br><sub>Server とウィンドウ</sub></p></td>
    <td width="33%" align="center" valign="top"><p align="center"><sub>03</sub><br><a href="#step-3"><strong>実行・操作</strong></a><br><sub>開始と緊急停止</sub></p></td>
  </tr>
</table>

<a id="quick-start"></a>

## 1. クイックスタート

<a id="step-1"></a>

### 1.1 Client のインストール

**Windows PowerShell** でチェックアウト内の `client/` ディレクトリへ移動し、次を実行します：

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

インストーラーは **Python の準備 → Client のインストール → エントリポイント確認** を順に実行します。`Client installation complete` が表示されたら完了です。

<a id="step-2"></a>

### 1.2 ゲームの準備

[prompts/games/](prompts/games/) にある対象ゲームのプロンプトを確認します（別のゲームを追加する場合は `prompts/games/<game>.txt` を作成してください。書式は [Adding a game](docs/CONFIGURATION.md#prompts) を参照）。

[Server ガイド](../server/README.ja.md) に従って推論サーバーを起動し、Windows 上でゲームを起動して操作可能なシーンに入ります。タスク内容やプロセス名は [config.json](config.json) にあらかじめ保存することもできます。

<a id="step-3"></a>

### 1.3 プレイ開始

同じ PowerShell ターミナルから `client/` ディレクトリで実行します：

```powershell
$env:MODEL_API_URL="http://127.0.0.1:8000/v1/chat/completions"
.\.venv\Scripts\python.exe run.py `
  --process-name "Cyberpunk2077.exe" `
  --game "cyberpunk_2077_en" `
  --instruction "Progress through the main storyline" `
  --start-delay 5 `
  --max-steps 0 `
  --execution-data-path "execution_data/cyberpunk2077_run1.jsonl"
```

Colab や別 Linux サーバーを使う場合は `MODEL_API_URL` を `http://<server-address>:<port>/v1/chat/completions`（またはトンネル URL）に置き換えてください。`--start-delay 5` は開始前に 5 秒待機し、`--max-steps 0` は手動停止まで連続実行します。停止するには **Ctrl+F12** または **Ctrl+C** を押してください（実行中・待機中でも即座に全キーを解放して停止します）。

---

## 2. 小さいウィンドウ・低速推論向けの便利オプション（本フォーク拡張）

L4（推論 ~350–380 ms）やウィンドウモードでのプレイ向けに、以下のオプションと自動スムージング機能を備えています：

| オプション / 環境変数 | 既定値 | 説明 |
|---|---:|---|
| `--crop-window` | 無効（画面全体） | 有効時は対象ウィンドウのクライアント描画領域（`GetClientRect` + `ClientToScreen`）のみを切り抜いてから 720p へリサイズし、隣のコマンドプロンプト等を AI に見せないようにします（`--process-name` 併用推奨、マルチモニター・DPI 対応） |
| `--time-scale` | `1.0` | 1 スライス（既定 33.3 ms）の再生時間倍率。推論が 200 ms を超える環境では `1.8`〜`2.5` 等に設定してアクションと推論の歩調を合わせます |
| `--mouse-scale` | `auto` | 相対マウス移動 `(dx, dy)` のスケーリング倍率。`auto` は `--crop-window` 時に `win_w/1920`, `win_h/1080` を自動適用（未指定時は `1.0`）、数値指定（例 `0.5`）も可能。サブピクセル残差アキュムレータにより微小移動を失いません |
| `--no-mouse-inertia` / `LUMINE_MOUSE_INERTIA=0` | 慣性有効 | バッチ境界の推論待ち中に直前のマウス速度から指数減衰（半減期 70 ms、最大 150 ms）で控えめな視線移動を流す慣性補間を無効化します |
| `LUMINE_SMOOTH_HANDOFF` | `1`（有効） | バッチ長に応じたグレース時間（`clamp(0.1, 0.8, batch_s * 0.85)`）中、WASD 等の移動キーを離さず維持して次の推論へ滑らかに接続します。`0` で即離鍵（100 ms 固定グレース）へ戻せます |
| `LUMINE_MOUSE_INTERP_HZ` | `100.0` | 1 スライス内のマウス相対移動を高頻度（80–120 Hz、約 8–12 ms 間隔）に分割送信する目標周波数。誤差拡散によりスライス合計 `(dx, dy)` を厳密に保持し、`winmm.timeBeginPeriod(1)` + `WaitableTimer` + `perf_counter()` ハイブリッド待機でジッターを低減します |

**小さいウィンドウ（例: 1280×720）+ L4 サーバー向けの起動例:**

```powershell
.\.venv\Scripts\python.exe run.py `
  --game "genshin_impact_cn" `
  --process-name "GenshinImpact.exe" `
  --crop-window `
  --time-scale 1.8
```

---

## 3. 詳細ドキュメント

| 目的 | ドキュメント |
|---|---|
| インストール・接続・起動と停止 | [Installation guide](docs/INSTALL.md) |
| サーバーアドレス・ゲーム設定・キー定義 | [Connection](docs/CONFIGURATION.md#connection) · [Game settings](docs/CONFIGURATION.md#games) |
| 全コマンドライン引数一覧 | [Command-line arguments](docs/CONFIGURATION.md#command-line) |
| Reasoning / Instant モード・独自ゲーム追加 | [Modes](docs/CONFIGURATION.md#modes) · [Prompts](docs/CONFIGURATION.md#prompts) |
| フォーカス制御・リトライ・JSONL ログ仕様 | [Runtime notes](docs/INSTALL.md#step-4) · [Logs](docs/INSTALL.md#step-5) |

---

## 4. ソース構成

<details>
<summary>ディレクトリとモジュール一覧</summary>

```text
client/
├── install.ps1       Windows 環境・依存セットアップ
├── lumine2_client/
│   ├── run.py                リアルタイム評価スケジューラ（スムーズハンドオフ・慣性制御）
│   ├── cli.py                引数パース・プロンプト組み立て・起動処理
│   ├── paths.py              設定・リソースパス解決
│   ├── config.py             config.json 読み込みと検証
│   ├── step_log.py           非同期 JSONL ログ出力
│   ├── model/
│   │   ├── client.py         HTTP 通信・サーバー設定検証・履歴管理
│   │   ├── inference.py      フレームエンコード（1280x720 JPEG）・単発推論
│   │   ├── interruptible.py  Ctrl+F12 で中断可能なクライアントラッパー
│   │   └── action_protocol.py  アクション構文解析・マウス分割・キー定義・タイミング定数
│   └── env/
│       ├── game_env.py       Gymnasium ラッパー：画面取得・フォーカス・高精度 ActionTimer・サブステップ補間
│       ├── window_crop.py    クライアント領域切り抜き（`GetClientRect` / `ClientToScreen`）・DPI 対応・`--mouse-scale`
│       ├── mouse_motion.py   80–120 Hz マウス補間分割・ハンドオフグレース計算・指数減衰慣性
│       ├── windows_input.py  SendInput ベースのキーボード・マウスボタン・相対移動・ホイール入力
│       └── stop_hotkey.py    Ctrl+F12 緊急停止監視
├── prompts/          ゲームプロンプト・モード別テンプレート
├── config.json       ユーザー設定
├── docs/             インストール・設定ガイド
├── tests/            ユニットテスト
└── run.py            CLI 起動スクリプト
```

</details>

## 5. ライセンス

Lumine 2 のコードおよびドキュメントは [Apache License 2.0](LICENSE) の下で提供されています。サードパーティ製依存パッケージの権利帰属は各ライセンスに従います。
