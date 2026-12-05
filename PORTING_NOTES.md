# Lumine 2 Server (`server/sash/`) SM80+ & W4A16 (4-bit) 移植調査ノート (`PORTING_NOTES.md`)

- **対象リポジトリ**: `LumineResearch/Lumine2`
- **調査時点コミット**: `64db61db5d1f31d85a278dbfbb6a11960ba68566`
- **ターゲットアーキテクチャ**: SM80 (A100), SM86 (RTX 30系), SM89 (L4 / RTX 40系)
- **互換性制約**: 既存の SM90 (H100) / SM120 (RTX 5090 / RTX PRO 6000) 向け FP8 パスは無変更・非破壊で維持する。

---

## 1. `server/sash/` ファイル構成一覧

| パス | 行数 | 役割 | SM80+ / W4A16 移植での影響度 |
|---|---:|---|---|
| [server/sash/__init__.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/__init__.py) | 5 | `ENGINE = "sash"` 定義 | 変更なし |
| [server/sash/config.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/config.py) | 647 | 全環境変数レジストリ (`SETTINGS`)、検証、`recommended_backend()`、`CONFIGURATION.md` 生成 | **高**: `WEIGHT_QUANT` 等追加、`KV_CACHE_DTYPE` フォールバック連携 |
| [server/sash/check_install.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/check_install.py) | 365 | `--imports-only`, `--smoke`, `--verify-warmup` チェック | **中**: `--smoke` が SM80/SM86 で非対応な FP8 paged KV テストを無条件実行するため分岐が必要 |
| [server/sash/engine.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/engine.py) | 2571 | 重みロード (`load_weights`)、Prefill / Decode / MTP / ViT、`GraphExecutor`、CUDA Graph | **最高**: W4A16 ローダー、BF16 prefill/ViT/head パス、Marlin 線形層ディスパッチ |
| [server/sash/server.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/server.py) | 2596 | FastAPI OpenAI 互換 API (`/v1/chat/completions`, `/reset`, `/health`)、セッション管理、warmup 呼出 | **低〜中**: `/health` や startup ログへの量子化・KV 状態出力追加程度 |
| [server/sash/special_tokens.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/special_tokens.py) | 65 | 特殊トークン ID 定数と検証 (`validate`) | 変更なし（量子化時に語彙が変わらないことの確認に利用） |
| [server/sash/vision_cache.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/vision_cache.py) | 171 | ViT 特徴量キャッシュ | 変更なし |
| [server/sash/cpu_layout.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/cpu_layout.py) | 53 | `compute_prefill_position_ids` 等のラッパー | 変更なし |
| [server/sash/kernels/arch_profile.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/arch_profile.py) | 130 | GPU capability 取得、`ArchProfile` 解決 | **高**: `sm80` / `sm86` / `sm89` プロファイル追加、FP8 機能可否判定 |
| [server/sash/kernels/attention_backend.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/attention_backend.py) | 26 | `fa3` / `fa2` 明示ディスパッチ | 変更なし（SM80+ は `fa2` に解決される） |
| [server/sash/kernels/kv_backend.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/kv_backend.py) | 452 | `SM90ContigFP8VTBackend`, `PagedFP8Backend`, `ContigBF16Backend` | **中**: SM80/SM86 で `bf16` へ自動フォールバック、SM89 は `bf16` 安全デフォルト |
| [server/sash/kernels/paged_kv.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/paged_kv.py) | 437 | 128-token paged FP8 KV カーネル (`tl.float8e4nv` 使用) | 変更なし（SM80/SM86 では呼ばれないようガード） |
| [server/sash/kernels/sm90_fp8_kv.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/sm90_fp8_kv.py) | 851 | Hopper SM90 専用 TMA/WGMMA FP8 KV | 変更なし（SM90 専用） |
| [server/sash/kernels/sm120_fmha.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/sm120_fmha.py) | 710 | Blackwell SM120 専用 CuTeDSL FMHA | 変更なし（SM120 専用・遅延インポート済み） |
| [server/sash/kernels/sm120_fmha_prefill_fp8_tma.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/sm120_fmha_prefill_fp8_tma.py) | 3029 | SM120 CuTeDSL カーネル本体 | 変更なし |
| [server/sash/kernels/kernels.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/kernels.py) | 1601 | GemmaRMSNorm, SiLU/Sigmoid/GDN 融合カーネル, `fp8w_bf16a_gemm`, `fused_decode_attn` | **低**: BF16 版 GDN gated RMSNorm（または既存カーネル流用）の追加検討 |
| [server/sash/kernels/decode_dequant.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/decode_dequant.py) | 69 | FP8->BF16 bit trick (`mul.rn.bf16x2` 等、SM80+対応) | 変更なし |
| [server/sash/kernels/decode_gemm_bk.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/decode_gemm_bk.py) | 531 | SM90/SM120 チューニング済み FP8 decode GEMM & Split-K epilogue | 変更なし（`fused_fp8_decode=False` で非 SM90 は `_original` / 非融合経路を使用） |
| [server/sash/kernels/decode_preamble_graph.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/decode_preamble_graph.py) | 505 | 投機デコード CUDA Graph 構築 (`spec_preamble_graph`, `unified_decode_graph`) | **低〜中**: `W4A16` / `BF16` 時のグラフ互換確認（グラフキャプチャ内の動的確保禁止チェック） |
| [server/sash/kernels/vit_fp8.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/vit_fp8.py) | 520 | 融合 FP8 ViT ブロック (`torch._scaled_mm` + `tl.float8e4nv`) | 変更なし（`vit_fp8_opt=False` 時不使用） |
| [server/sash/kernels/phase_draft_head.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/phase_draft_head.py) | 148 | Phase-adaptive MTP / sparse target head (FP8 重み前提) | **中**: BF16 `lm_head` 向けの BF16 パス（または分岐）追加が必要 |
| [server/sash/kernels/action_grammar_gpu.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/action_grammar_gpu.py) | 237 | GPU DFA アクション文法制約 (`DeviceActionGrammar`) & sparse head | **中**: `GRAMMAR_SPARSE_HEAD=1` 時に `weights.lm_fp8` を直接参照しているため BF16 対応が必要 |
| [server/sash/kernels/gdn_t4.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/gdn_t4.py) | 246 | T=4 GDN recurrence, `causal_conv1d_t4`, `fused_rms_norm_gated_t4` | 変更なし（純粋 BF16/FP32 Triton カーネルで SM80+ 互換） |
| [server/sash/kernels/gdn_prefill_gva.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/gdn_prefill_gva.py) | 90 | GVA GDN prefill 前処理 | 変更なし（純粋 BF16/FP32 Triton カーネル） |
| [server/sash/kernels/phase_temperature.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/phase_temperature.py) | 285 | フェーズ別温度・Top-P カーネル | 変更なし |
| [server/sash/kernels/phase_bf16_top_p.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/phase_bf16_top_p.py) | 222 | BF16 基数ヒストグラム Top-P | 変更なし |
| [server/sash/kernels/phase_segmented_sort.{py,cpp,cu}](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/phase_segmented_sort.py) | 92 | CUB セグメントソート (CUDA 拡張) | 変更なし |
| [server/sash/kernels/mtp_temperature.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/mtp_temperature.py) | 37 | MTP ドラフト温度スケーリング | 変更なし |
| [server/sash/kernels/spec_sampler_exact_parallel.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/spec_sampler_exact_parallel.py) | 128 | Gumbel-max 並列棄却サンプラー | 変更なし |
| [server/sash/kernels/speculative_rng.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/speculative_rng.py) | 34 | Philox 乱数生成 | 変更なし |
| [server/sash/kernels/triton_jit_guard.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/triton_jit_guard.py) | 415 | Warmup 後の Triton 再コンパイル監視ガード | 変更なし |
| [server/sash/kernels/tp2_p2p.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/tp2_p2p.py) / [tp2_p2p_ext.cu](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/tp2_p2p_ext.cu) / [tp2_runtime.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/tp2_runtime.py) | 2650 | SM90 TP2 P2P 拡張・ワーカーランタイム | 変更なし（TP1 前提、TP2 は SM90 専用） |
| [server/sash/protocol/](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/protocol/) | 704 | `action_grammar.py`, `action_only.py`, `action_validation.py`, `reasoning_history.py` | 変更なし |
| [server/sash/diagnostics/](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/diagnostics/) | 249 | `mtp_phase_metrics.py`, `phase_decode_timing.py`, `spec_diag.py` | 変更なし |

---

## 2. コードベース調査結果（6項目の詳細特定）

### 2-1. GPU capability / `arch_profile` 判定箇所

1. **[server/sash/kernels/arch_profile.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/arch_profile.py#L56-L130)**:
   - `resolve_arch_profile()` (L84-123) は現在 `(9, 0)` -> `"sm90"`、`(12, 0)` -> `"sm120"`、その他すべて -> `"generic"` として解決している。
   - `ArchProfile` の主要フラグ:
     - `use_fast_accum`: `is_90` のみ `True`
     - `kv_backend_kind`: `is_90 and SM90_FA3_KV` なら `"sm90_contig_fp8_vt"`、それ以外はすべて `"paged_fp8"`（**注意**: `generic` でもデフォルトが `"paged_fp8"` になっており、`KV_CACHE_DTYPE` の既定値 `"fp8"` と組み合わさると SM80/SM86 でクラッシュする）
     - `decode_nsplit`: 非 SM90 は `FUSED_DECODE_NSPLIT` (既定 `32`)
     - `gdn_bv`: `8 if is_90 else 16`
     - `draft_block_h`: `256 if is_90 else 128`
     - `draft_use_fp16`: `is_90` のみ `True`
     - `vit_attn_mode`: `"sm90_split96_wgmma" if is_90 else "fa_varlen"`
     - `unified_decode_graph` / `fused_fp8_decode` / `vit_fp8_opt`: すべて `is_90` がデフォルト `True`、非 SM90 は `False`（環境変数で上書き可能）
   - 他での参照箇所:
     - [server/sash/config.py#L303-L311](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/config.py#L303-L311): `recommended_backend()` は `(9, 0)` 以外で `"fa2"` を返す（SM80/SM86/SM89 は自動で `"fa2"`）。
     - [server/sash/kernels/attention_backend.py#L4-L25](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/attention_backend.py#L4-L25): `ATTENTION_BACKEND == "fa2"` で `from flash_attn import flash_attn_func, flash_attn_with_kvcache`。
     - [server/sash/check_install.py#L239-L265](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/check_install.py#L239-L265) / [server/install.sh#L143-L151](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/install.sh#L143-L151): `install.sh` は SM90/SM120 以外で明示的に `fail`。

### 2-2. モデル重みのロード・FP8 量子化／展開箇所

1. **[server/sash/engine.py#L185-L247](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/engine.py#L185-L247)**:
   - 起動時に BF16 チェックポイントを CPU に読み、GPU へ転送しながらオンラインで FP8 (`float8_e4m3fn`) へ量子化している:
     - `fp8_quant_w(w)`: LLM 本体・MTP・`lm_head` 用（per-tensor `amax / 448.0` を計算し、`scale_s` は `[1, N]` に expand）。
     - `fp8_quant_w_tensor(w)`: ViT 用（スカラー `scale_s` `[1]`）。
     - `fp8_quant_act(x)` / `fp8_linear_tensor()` / `fp8_linear()` / `_fp8_mm_raw()`: すべて **`torch._scaled_mm`** と `torch.float8_e4m3fn` を使用。
2. **[server/sash/engine.py#L432-L601](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/engine.py#L432-L601) (`load_weights`)**:
   - `*.safetensors` をすべて読み、`W` オブジェクトへ格納:
     - `w.embed`: BF16 (`model.language_model.embed_tokens.weight`)
     - `w.norm`: BF16 (`model.language_model.norm.weight`)
     - `w.lm_fp8, w.lm_s`: `lm_head.weight`（無ければ `embed_tokens`）を `fp8_quant_w`
     - `_load_draft_head()` (L344-384) / `_load_reasoning_draft_head()` (L386-430): `lm_fp8` / `lm_s` から shortlist ID をインデックス抽出して `w.draft_lm_fp8`, `w.reason_draft_lm_fp8` を作成
     - 32層ループ (`w.layers`, L475-515):
       - `norm1`, `norm2`: BF16
       - `gate_proj` + `up_proj` -> `lw.gateup_fp8` (`[24576, 4096]` 等), `down_proj` -> `lw.down_fp8`
       - Attention 層 (`i in ATTN_LAYERS`, 8層): `q_proj`+`k_proj`+`v_proj` -> `lw.qkv_fp8`, `o_proj` -> `lw.o_fp8`, `qn`/`kn` は BF16
       - GDN 層 (`24`層): `conv_w`, `A_log`, `dt`, `normw` は BF16; `in_proj_qkv`+`in_proj_z`+`in_proj_b`+`in_proj_a` -> `lw.in_fp8` (`in_split=(qkv, z, b)`), `out_proj` -> `lw.out_fp8`
     - MTP 層 (`w.mtp`, L518-539): `pre_fc_norm_h`, `pre_fc_norm_e`, `norm1`, `norm2`, `qn`, `kn`, `norm` は BF16; `fc`, `qkv`, `o`, `gateup`, `down` は FP8
     - ViT (`w.vit`, L542-598): `patch_w/b`, `pos_emb`, `norm1/2`, `merger.norm` は BF16; 27ブロックの `qkv`, `proj`, `fc1`, `fc2` および `merger.linear_fc1/2` は `fp8_quant_w_tensor` で FP8 化（`fc2` の入力次元は 128 の倍数へ zero-pad）

> **重要な発見 (GDN `in_proj_a` / `in_proj_b` の形状)**:
> Qwen3.5-9B の GDN 層では `in_proj_qkv` (`8192 x 4096`) と `in_proj_z` (`4096 x 4096`) に対し、`in_proj_b` と `in_proj_a` は `32 x 4096`（`N = DN_VAL_HEADS = 32`）の極小テンソルである（24層合計でわずか約 6 MB in BF16）。Marlin カーネルは通常 `N % 64 == 0`（または 16 の倍数）を要求し、かつ GDN のゲート減衰率・更新率 (`g`, `beta`) を支配する高感度層であるため、**`in_proj_a` / `in_proj_b` は BF16 保護対象に含め、`in_proj_qkv` + `in_proj_z` のみを 4-bit 量子化するのが最適**である。

### 2-3. 線形層（Linear / MLP / Attention / GDN / ViT / MTP）の実装箇所

既存の `engine.py` には PyTorch `nn.Linear` ラッパーがなく、すべての線形演算が以下の関数呼出で直接記述されている:

1. **LLM 本体 Prefill** ([server/sash/engine.py#L622-L723](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/engine.py#L622-L723)):
   - `attn_prefill`: `fused_rms_norm_fp8` / `fused_add_rms_norm_fp8*` -> `fp8_linear(..., lw.qkv_fp8)` -> `fused_sigmoid_mul_fp8` -> `_fp8_linear_or_raw(..., lw.o_fp8)`
   - `dn_prefill`: `fp8_linear(..., lw.in_fp8)` -> `causal_conv1d_fn` -> `gdn_prefill_preprocess*` -> `chunk_gated_delta_rule` -> `fused_rms_norm_gated_fp8` -> `_fp8_linear_or_raw(..., lw.out_fp8)`
   - `_layer_prefill_step` (MLP): `_fp8_mm_raw` / `fp8_linear(..., lw.gateup_fp8)` -> `fused_silu_mul_fp8*` -> `fp8_linear(..., lw.down_fp8)`
   - **SM80/SM86 での重大ブロッカー**: Prefill 経路が全面的に `torch._scaled_mm` + `tl.float8e4nv` に依存しているため、**SM80/SM86 ではそのままでは実行不可**。W4A16 時は活性化を **BF16 のまま**通し、`gemma_rms_norm` / `fused_add_gemma_rms_norm` / `fused_sigmoid_mul_bf16` / `fused_silu_mul_bf16` + `W4A16MarlinLinear` を呼ぶBF16活性化プレフィル経路（`T <= 2048`）へ分岐する必要がある。
2. **LLM 本体 Decode (`T=4`)** ([server/sash/engine.py#L885-L1008](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/engine.py#L885-L1008)):
   - `decode_trunk_forward`: `fused_fp8_decode=False`（非 SM90 の標準）時は `layer_decode` を呼ぶ。
   - `layer_decode` / `attn_decode` / `dn_decode_spec_t4`: **活性化・Norm・SiLU・Sigmoid・GDN norm4 は既にすべて BF16 (`gemma_rms_norm`, `fused_add_gemma_rms_norm`, `fused_sigmoid_mul_bf16`, `fused_silu_mul_bf16`, `gdn_norm4_contiguous`)** であり、線形演算のみ `fp8w_bf16a_gemm` を呼んでいる！そのため W4A16 への差し替え性が極めて高い。
3. **`lm_head` / Target Head** ([server/sash/engine.py#L882](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/engine.py#L882), [L1339-L1355](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/engine.py#L1339-L1355)):
   - Prefill 末尾・`_target_head` は `fp8w_bf16a_gemm` または `action_grammar.project` ([action_grammar_gpu.py#L204-L227](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/action_grammar_gpu.py#L204-L227) -> `phase_adaptive_draft_head`) を呼ぶ。
   - BF16 保護時（SM80/SM86 必須、SM89 デフォルト推奨）は `F.linear` / BF16 sparse head で計算する分岐が必要。
4. **MTP ドラフトヘッド** ([server/sash/engine.py#L741-L774](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/engine.py#L741-L774), [L1010-L1130](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/engine.py#L1010-L1130)):
   - `_populate_mtp_prefill_chunk` (L763-766) は `fp8_quant_act` + `fp8_linear` を呼んでおり、SM80/SM86 では BF16 `F.linear` 化が必須。
   - `_mtp_fc`, `_mtp_attn`, `_mtp_body` は `fp8w_bf16a_gemm` と `phase_adaptive_draft_head` を使用。BF16 保護時は BF16 `F.linear` および BF16 版 `phase_adaptive_draft_head` に分岐する。
5. **ViT & Multimodal Projector** ([server/sash/engine.py#L1234-L1290](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/engine.py#L1234-L1290)):
   - `vit_fp8_opt=False`（非 SM90 の標準）時は `_vit_block` + `_vit_forward_eager` を通るが、そこでも `fused_layer_norm_fp8_tensor`, `fp8_linear_tensor`, `fp8_quant_tensor`, `fused_bias_gelu_fp8q` が直接呼ばれており、SM80/SM86 では動作しない。W4A16/SM80+ では BF16 の `_vit_block_bf16` / `_vit_forward_eager_bf16` パス（`F.layer_norm` + `F.linear` + `fused_vit_qkv_bias_rope` + `flash_attn_func` + `F.gelu(..., approximate="tanh")`）を追加する。

### 2-4. KV キャッシュ (`KV_CACHE_DTYPE`) の確保・読み書き箇所

1. **設定・生成箇所**:
   - [server/sash/config.py#L165-L170](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/config.py#L165-L170): `KV_CACHE_DTYPE` の既定値は `"fp8"`。
   - [server/sash/engine.py#L1406-L1418](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/engine.py#L1406-L1418): `make_kv_backend(self.arch, ..., config.get_str("KV_CACHE_DTYPE"))` でバックエンドを生成し、`self.kv[i] = self.kv_backend.alloc(max_len, DEVICE)` で確保。
   - MTP KV (`self.mtp_kc`, `self.mtp_vc`, L1437-1438): 常に BF16（`MTP_KV_LEN=16384`、約 67 MB）。
2. **バックエンド実装** ([server/sash/kernels/kv_backend.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/kv_backend.py)):
   - `PagedFP8Backend` (L203-357): `paged_kv.py` の `tl.float8e4nv` を使用。**SM80/SM86 は FP8 命令非対応のため実行不可**。SM89 (L4 / RTX 40系) では `uses_sm120_prefill=False` となり、`prefill_attn` は `paged_gather_tokens(...).to(bf16)` -> `flash_attn_func`、`decode_attn` は `fused_decode_attn_fp8_paged`（Triton）を通る。
   - `ContigBF16Backend` (L359-436): 連続 BF16 バッファ `[1, max_seq_len, 4, 256]` を確保し、Prefill は `flash_attn_func`、Decode は `flash_attn_with_kvcache`、Evict/Slide は純 PyTorch `copy_()` + `_spin_back()` を使用。**SM80 / SM86 / SM89 すべてで追加の FP8 カーネル無しにそのまま動作する**。
3. **VRAM バジェット試算 (`MAX_LEN=32768`, 8 Attention 層, `KV_HEADS=4`, `HEAD_DIM=256`)**:
   - **W4A16 32層 LLM 本体** (24 GDN + 8 Attn、ただし `in_proj_a/b` 除外): 約 **3.56 GB**
   - **BF16 保護層**:
     - `embed_tokens` (`248320 x 4096`): **2.03 GB**
     - `lm_head` (`248320 x 4096`): tied なら **0 GB**（共有）、untied なら **2.03 GB**（SM89 では `HEAD_QUANT=fp8` なら **1.02 GB**）
     - `ViT` + `merger` (`27`層): **0.86 GB**（SM89 で `VIT_QUANT=fp8` なら 0.43 GB）
     - `MTP` 層 (`1`層): **0.49 GB**
   - **KV / State**:
     - `ContigBF16Backend` (`MAX_LEN=32768`): **1.07 GB** (`MAX_LEN=65536` なら **2.15 GB**)
     - `PagedFP8Backend` (SM89 オプション, `MAX_LEN=32768`): **0.54 GB**
     - `MTP KV` (`16384`): **0.07 GB**
     - `GDN conv/rec + 3x snapshots`: **0.25 GB**
   - **合計静的 VRAM (`MAX_LEN=32768`, `KV_CACHE_DTYPE=bf16`)**:
     - `lm_head` tied の場合: **約 8.33 GB**（ワークスペース・CUDA Graph 込みでも **10 GB 以下**）
     - `lm_head` untied + BF16 の場合: **約 10.36 GB**（L4 24 GB では余裕。RTX 4070 12 GB で 10 GB 以下に収めるには `lm_head` が untied の場合は Phase 2 で重み実確認の上、SM89 ではオプションで `lm_head` FP8 / `KV_CACHE_DTYPE=fp8` / ViT CPU オフロード等の余地を検討する必要あり）

### 2-5. CUDA Graph キャプチャおよびウォームアップ (`SKIP_ENGINE_WARMUP`) 箇所

1. **ウォームアップ制御**:
   - [server/sash/config.py#L161-L163](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/config.py#L161-L163): `SKIP_ENGINE_WARMUP` (既定 `"0"`)。
   - [server/sash/server.py#L447-L470](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/server.py#L447-L470): `_warmup_and_arm_executor()` が `SKIP_ENGINE_WARMUP=0` のときに `_executor.warmup()` を実行し、`triton_jit_guard.arm_guard()` を有効化。
   - [server/sash/engine.py#L1999-L2161](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/engine.py#L1999-L2161): `GraphExecutor.warmup()` が ViT / Prefill 各種チャンク長 / Slide / Decode / Grammar の直交 Triton スペシャライゼーションをウォームアップする。
2. **CUDA Graph キャプチャ箇所**:
   - **ViT CUDA Graph** ([server/sash/engine.py#L1296-L1335](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/engine.py#L1296-L1335)): `vit_forward()` が単一画像グリッド（最大 `VIT_GRAPH_MAX_SHAPES=2` 形状）を `torch.cuda.CUDAGraph()` でキャプチャ。
   - **Decode / MTP ベースグラフ** ([server/sash/engine.py#L1781-L1842](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/engine.py#L1781-L1842)): `setup_graph()` が `g1` (T=4 main decode + `_target_head`) と `g2` (T=1 `_mtp_forward` + `_draft_sample`) をキャプチャ。
   - **Speculative Preamble Graph** ([server/sash/kernels/decode_preamble_graph.py#L247-L505](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/decode_preamble_graph.py#L247-L505)): `install(ex)` が `spec_preamble_graph` (3-hop) と `spec_preamble_graph_r2` (2-hop) をキャプチャ。
   - **Eager モード（CUDA Graph 無効化）用フック**: 現在 `setup_graph()` は `run_setup_graph=True`（`GraphExecutor.__init__` L1361）で強制実行され、`decode_step_spec4()` は `spec_preamble_graph.replay()` と `mtp_graph.replay()` のみを前提としている。Phase 3 では検証用に `DISABLE_CUDA_GRAPH=1`（仮）で Eager 実行できるフォールバックパスを追加し、1-1. ステップ目（数値整合性 & 特殊トークン確認）→ 2. CUDA Graph 有効化、の段階検証を可能にする。

### 2-6. `server/pyproject.toml` の Colab (CUDA 12.x / Python 3.11–3.13) 衝突箇所

[server/pyproject.toml](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/pyproject.toml) の全依存関係のうち、以下が Colab 環境と衝突する:

| 項目 | 現行指定 | 衝突理由 | SM80+ / Colab 対応方針 |
|---|---|---|---|
| `requires-python` | `>=3.13` | Google Colab 標準は Python 3.11 / 3.12 | `>=3.11`（または別 `requirements-sm80.txt` + `pip install --no-deps -e .`） |
| `torch` / `torchvision` / `triton` | `torch==2.12.0`, `torchvision==0.27.0`, `triton==3.7.0` | `install.sh` が CUDA 13.0 (`cu130`) 前提。Colab は CUDA 12.4–12.8 (`cu124`/`cu126`/`cu128`) プリインストール | Colab 既存の `torch` / `torchvision` / `triton` (`>=2.5`, `triton>=3.1`) を利用 |
| SM120 CuTeDSL 群 | `nvidia-cutlass-dsl==4.8.1`, `apache-tvm-ffi==0.1.15.post2`, `cuda-bindings==13.3.1` | CUDA 13.3 バインディングが CUDA 12.x と衝突。SM80/86/89 では全く不要（`sm120_fmha.py` は遅延インポート） | SM120 オプション依存 (`[sm120]`) へ分離するか、`requirements-sm80.txt` から除外 |
| CUDA 拡張群 | `flash-attn==2.8.3`, `causal-conv1d==1.6.2.post1` | ソースビルドが Colab 上で非常に重い（特に `flash-attn` は 20〜40 分） | Colab の PyTorch / CUDA バージョンに合うプリビルド wheel を自動選択するセットアップセルを用意 |
| `transformers` ほか厳密ピン | `transformers==5.14.1`, `numpy==2.4.6`, `packaging==26.2` 等 | Colab プリインストールや量子化ライブラリ (`llm-compressor` 等) の依存範囲と衝突しやすい | `requirements-sm80.txt` で互換範囲（Qwen3.5 サポート版 `transformers` 等）を指定 |

---

## 3. 変更対象ファイルと非破壊設計（Phase 3 予定）

1. **[server/sash/config.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/config.py)** (+ `docs/CONFIGURATION*.md` 同期 — `test_config.py` が整合性をテストするため必須):
   - `WEIGHT_QUANT` (`"auto" | "fp8" | "w4a16"`, 既定 `"auto"`: `quant_config.json` 検出時は `w4a16`、それ以外は `fp8`)
   - `DISABLE_CUDA_GRAPH` (`bool`, 既定 `"0"`, advanced): Eager 検証用
   - `KV_CACHE_DTYPE` の解決ロジック追加: SM80/SM86 では `fp8` 指定時でも安全に `bf16` へ自動フォールバック（警告ログ出力）。SM89 では明示指定がない限り安全デフォルトとして `bf16` を採用し、`KV_CACHE_DTYPE=fp8` 指定時のみ `PagedFP8Backend` を有効化。
2. **[server/sash/kernels/arch_profile.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/arch_profile.py)**:
   - `(8, 0)` -> `"sm80"`, `(8, 6)` -> `"sm86"`, `(8, 9)` -> `"sm89"` を追加。
   - すべて `use_fast_accum=False`, `vit_attn_mode="fa_varlen"`, `unified_decode_graph=False`, `fused_fp8_decode=False`, `vit_fp8_opt=False`（さらに SM80/SM86 ではハードウェア FP8 非対応フラグ `supports_fp8=False` を明示）。
   - SM90 / SM120 の既存プロファイル・値は一切変更しない。
3. **[server/sash/kernels/kv_backend.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/kv_backend.py)**:
   - `make_kv_backend()` で `not arch.supports_fp8` (SM80/SM86) の場合は `ContigBF16Backend` へ強制フォールバック。
4. **新規: `server/sash/kernels/w4a16_marlin.py` (+ `marlin_w4a16.cu` / `marlin_w4a16.cpp`)**:
   - `W4A16Weight` データクラス & `marlin_w4a16_gemm(x_bf16, w_marlin)` & `marlin_repack_from_gptq(...)`。
   - SM90/SM120 ではインポートもコンパイルも走らない（`WEIGHT_QUANT=w4a16` ロード時のみコンパイル）。
5. **[server/sash/engine.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/engine.py)**:
   - `load_weights()`: `quant_config.json`（または `WEIGHT_QUANT`）に応じて FP8 パスと W4A16+BF16 パスを綺麗に分離。
   - `attn_prefill`, `dn_prefill`, `_layer_prefill_step`, `_populate_mtp_prefill_chunk`, `_vit_block`, `_vit_forward_eager`, `_target_head`, `_mtp_*`: BF16 活性化 & W4A16/BF16 重み対応ヘルパー (`linear_prefill`, `linear_decode`, `linear_head`) 経由で分岐し、**既存の FP8 関数・フローは完全にそのまま維持**。
   - `GraphExecutor`: `DISABLE_CUDA_GRAPH=1` 用の Eager `decode_step_spec4` / `vit_forward` フォールバック対応。
6. **[server/sash/kernels/phase_draft_head.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/phase_draft_head.py)** & **[server/sash/kernels/action_grammar_gpu.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/kernels/action_grammar_gpu.py)**:
   - BF16 `lm_head` 時の `phase_adaptive_draft_head_bf16` と `DeviceActionGrammar` の BF16 `short_w` 保持対応。
7. **[server/sash/check_install.py](file:///c:/Users/shohei/Downloads/lumine2%204bit/server/sash/check_install.py)**:
   - `--smoke` 時に `arch.supports_fp8` に応じて `PagedFP8Backend` テストと `ContigBF16Backend` テストを切り替え。
8. **テスト追加** (`server/tests/test_sm80_w4a16.py`, 既存 `test_arch_profile.py` / `test_kv_backend_bf16.py` の確認):
   - CPU モックでの `sm80`/`sm86`/`sm89` `ArchProfile`・`KV_CACHE_DTYPE` フォールバック・`W4A16` 線形ディスパッチ単体テスト。

---

## 4. 技術リスクと対策

1. **チェックポイント内の `mtp.*` 欠落リスク（最重要）**:
   - HF 標準の `Qwen3_5ForConditionalGeneration` は `mtp.*` 重みをモデル定義に含まない可能性が高い。量子化スクリプト (`llm-compressor` / `gptqmodel`) が `model.save_pretrained()` で再保存すると **`mtp.*` が丸ごと消える**恐れがある。
   - **対策**: Phase 2 の量子化スクリプトで、元チェックポイントの `*.safetensors` から `mtp.*` テンソル（および除外層のオリジナル BF16 テンソル）を明示的に検証・コピーして最終チェックポイントへ同梱する。
2. **GDN `in_proj_a` / `in_proj_b` (`N=32`) の量子化不可・精度劣化リスク**:
   - Marlin は `N % 64 == 0` を要求し、`in_proj_a/b` は GDN の減衰係数に直結する。
   - **対策**: 量子化時に `in_proj_a`, `in_proj_b` を除外（BF16 保持）し、推論時は `in_proj_qkv` + `in_proj_z` の結合行列を Marlin W4A16、`in_proj_b` + `in_proj_a` (`64 x 4096`) を BF16 `F.linear` で実行する。
3. **12 GB VRAM (RTX 4070) における `lm_head` のメモリ収支**:
   - `Lumine2-EN` の `lm_head.weight` が `embed_tokens` と非共有 (untied) の場合、BF16 で `+2.03 GB` となり、`MAX_LEN=32768` + `KV_CACHE_DTYPE=bf16` での静的総量が約 `10.36 GB` に達する。
   - **対策**: Phase 2 で元モデルの `lm_head.weight` 共有有無を確認する。非共有だった場合は SM80/86/89 の基本構成を忠実に BF16 保護としつつ、SM89 (RTX 4070 12 GB) 向けにオプションで `HEAD_QUANT=fp8` や `KV_CACHE_DTYPE=fp8` で 10 GB 以下へ余裕を持たせられる設計も併設する。
4. **`flash_attn_with_kvcache` の CUDA Graph 互換性 (`ContigBF16Backend`)**:
   - `ContigBF16Backend.decode_attn` は `flash_attn_with_kvcache(..., cache_seqlens=kv_len_dev)` を呼び出す。`flash-attn` 2.x ではデバイススカラー `cache_seqlens` が CUDA Graph 対応だが、Colab 上の特定バージョンで検証が必要。
   - **対策**: 指示書通り、まず `DISABLE_CUDA_GRAPH=1`（Eager モード）で `<|thought_start|>` / `<|action_start|>` 出力と数値整合性を確認した後、CUDA Graph を有効化して検証する。
5. **Post-warmup Triton JIT コンパイル**:
   - Prefill BF16 経路や Eager 経路で新しい形状の Triton カーネルが warmup 外でコンパイルされる可能性がある。
   - **対策**: `GraphExecutor.warmup()` が W4A16/BF16 経路でも同じ直交マトリクスを通すようにする。

---

## 5. W4A16 量子化ツールと Marlin カーネルの選定案（ユーザー確認事項）

### 5-1. W4A16 量子化ツール選定案

- **第一推奨: `llm-compressor`（GPTQ W4A16: `INT4`, `symmetric=True`, `group_size=128`）**
  - **理由**:
    1. `transformers` 5.x 系の新アーキテクチャ（Qwen3.5 VL + GatedDeltaNet）への追従が最も速く、`AutoModelForImageTextToText` / `Qwen3_5ForConditionalGeneration` を直接扱える。
    2. `ignore` リストに正規表現を使えるため、`model.visual.*`、`embed_tokens`、`lm_head`、`mtp.*`、`*norm*`、`*in_proj_a*`、`*in_proj_b*` を確実に BF16 保護できる。
    3. `GPTQModifier` は `group_size=128`, `sym=True` の標準 INT4 (`compressed-tensors` `pack-quantized`) を生成し、キャリブレーションによる精度劣化が極めて小さい（必要に応じて `AWQModifier` への切替も同一スクリプト構成で容易）。
    4. `mtp.*` が HF モデルクラスに読み込まれない場合でも、出力 safetensors へ元チェックポイントから直接マージする後処理をスクリプトに組み込むことで 100% 欠損を防げる。
- **代替案**: `gptqmodel`（`llm-compressor` が Colab 上で Qwen3.5 の GDN モジュール認識に失敗した場合のフォールバック。`autoawq` は非推奨・最新 Qwen3.5 非対応のため不採用）。

### 5-2. Marlin W4A16 カーネル選定案

- **第一推奨: vLLM 由来 BF16 対応 Marlin CUDA カーネルを `server/sash/kernels/` に最小構成でベンダー組み込み (`marlin_w4a16.cu` + `torch.utils.cpp_extension.load`)**
  - **理由**:
    1. **SM80 / SM86 / SM89 全対応 & BF16 ネイティブ**: 原典 IST-DASLab/Marlin は FP16 専用だが、vLLM 版 Marlin（Apache-2.0）は `nv_bfloat16` 活性化 + symmetric INT4 (`group_size=128`) にネイティブ対応し、SM80/SM86/SM89 の `mma.sync.aligned.m16n8k16...bf16` 命令で動作する。
    2. **依存衝突ゼロ**: `vllm` 本体をインストールすると `torch` / `transformers` / CUDA 12.x 依存が Colab 環境と大規模衝突する。`sash/kernels/phase_segmented_sort.cu` と同様に単一 `.cu` 拡張として組み込めば、Colab の PyTorch に対して約 20 秒で JIT ビルドでき、事前配布 wheel に依存しない。
    3. **CUDA Graph 完全対応**: 固定長 `workspace` バッファを事前確保することで、`decode_trunk_forward`（`T=4`）および `spec_preamble_graph` 内のホスト同期・動的確保が一切発生しない。
    4. **Prefill & Decode 両対応**: `M=1..4` (Decode) から `M=2048` (Prefill チャンク) まで同一のカーネル・レイアウトで高速処理可能。
- **代替案**: `gptqmodel` の `marlin_cuda` 拡張パッケージ（Colab の `torch` バージョンに合う wheel が即座に入る場合は利用可。ただし ABI 不一致リスクがあるため、自前 JIT `.cu` が最も堅牢）。

---

**次フェーズ進行前の確認事項**:
上記の **W4A16 量子化ツール（`llm-compressor` GPTQ W4A16 + `mtp.*` / `in_proj_a/b` 保護マージ）** および **Marlin カーネル（BF16 対応 Marlin CUDA 拡張の `sash/kernels/` 組み込み）** の方針で Phase 2（Colab 用 4-bit 量子化ノートブック作成）へ進んでよろしいでしょうか？
