# p100-ternary-swar

[English](README.md) | **日本語**

**NVIDIA Tesla P100（16 GB HBM2, Pascal `sm_60`, Tensor Core 非搭載・`__dp4a` 非搭載）** の性能を極限まで引き出すためにゼロから設計・実装した、**RAM 退避ゼロ（100% VRAM 常駐）の Rust + CUDA 製 3 値（1.58-bit）LLM 推論エンジン**および **OpenAI 互換 API サーバー**です。

2016 年製 Tesla P100 単機上で、**27B〜30B クラスの最新 3 値モデル 3 構成**を高速に動作させます：

### 1. `Ternary-Bonsai-2.5-27B`（64 層 Qwen3.5 ハイブリッド: 48 層 GDN SSM + 16 層 Full Attention）
- **短文 Decode（Batch=1, Greedy）**: **`55.98 tok/s`**（公式 `llama.cpp-prism` 比 **2.20 倍**）
- **長文 Chunked Prefill**: **`243.49 tok/s`**（P100 FP16 理論ピーク 18.7 TFLOPS の **98.3%**、実測 18.39 TFLOPS）
- **超長文コンテキスト（16 GB VRAM 単機完結）**: **128K で `42.17 tok/s`** / **256K で `39.58 tok/s`**（Q4_0 KV + Quest Page-Level Sparse Attention）
- **無劣化・投機的デコード（48 層 GDN 厳密ロールバック）**: **最大 `92.84 tok/s`（3.66 倍）**、後付け Bottleneck EAGLE で **コード `88.11 tok/s` / 未知日本語 QA `56.87 tok/s`**

### 2. `Muse-Glimmer-1.5-30B` + 3 値 `DFlash-2`（52 層 3:1 Sliding/NoPE ハイブリッド + 5 層並列ブロックドラフト）
- **並列ブロック投機 Decode（`blk=4, vk=3`, CUDA Graph）**: CLI **`53.06 tok/s`** / OpenAI SSE **`56.84 tok/s`**（単体比 **1.87 倍**・**100% ビット一致の無劣化検証**）
- **長文 Chunked Prefill & RAM 退避ゼロ**: **`149.1 tok/s`**（逐次比 **9.15 倍**）、32K コンテキスト常駐で **`15.5 GiB / 16 GiB` VRAM**・**ホスト RAM `330 MiB`（Swap `0`）**
- **実用タスク高速応答**: 厳密ツール JSON **`43.93 tok/s`**、思考あり（`to=self`）**`42.70 tok/s`**、6.8K 長文マルチターン **`33.04 tok/s`**（NIAH 100% 正答・$O(N \log N)$ 高速 BPE により 6.8K プロンプトを `< 0.1 秒` でトークン化）

### 3. `Loyal-Puli-1.5-30B`（`TQ1_G`, 7.6 GB）+ 3 値 `DFlash-2`（**131K フルコンテキスト** 16 GB 単機完結）
- **GGML `TQ1_G`（type 144）**・`Q4_1`・`Q8_0`・Per-channel `in_scale` `FWHT-512` にネイティブ対応。自作 **Column-Major Pos/Neg 16-entry LUT** カーネル（MLP で最大 **`421.7 GB/s`**、全 18 カーネル **`0 bytes spill`**）を搭載
- **単体 Decode `31.6〜32.1 tok/s`** / Prefill **`123.0 tok/s`**、自作 3 値 `DFlash-2`（`blk=4, vk=3`）併用で **`41.92〜44.65 tok/s`**（受理率 **75.3〜88.9%**・**100% ビット一致**）
- モデル最大長の **131,072 トークン（131K）** を RAM 退避ゼロで単機 P100 16GB に完全収容（単体 **`11.06 GiB`** / DFlash-2 併用 **`約 13.0 GiB`**、ホスト RAM `282 MiB`、Swap `0`）。NAL 第 10 条クレジット表示・`X-Model-Attribution` ヘッダを自動付与

### 共通 OpenAI 互換 API サーバー
- **Rust ネイティブ OpenAI 互換 API サーバー（`ternary-swar-server`, 約 3.7 MB）**: SSE ストリーミング、UTF-8 文字化け防止、マルチターン Prefix KV/GDN キャッシュ再利用、`temperature`/`top_p` サンプリング、`<think>` および Muse Glimmer `to=self` の `split`/`strip` 分離フィルタ、FIFO キュー＆OpenAI エラー JSON 完備

---

## 実測ベンチマーク（Tesla P100-SXM2-16GB 単機）

Ubuntu 24.04 / CUDA 12.6 / ドライバ 580 系で計測。全構成で **ホスト RAM 退避ゼロ（100% VRAM 常駐）** です。

### `Ternary-Bonsai-2.5-27B`（`PQ2_0`, 6.8 GB, 約 51〜64 W, 56〜65°C）

| 評価項目 | 公式 `llama.cpp-prism` (`sm_60`) | **`p100-ternary-swar`** | 備考・倍率 |
|---|---:|---:|---|
| 短文 Decode (Batch=1, Greedy) | 25.4〜25.8 tok/s | **`55.98 tok/s`** (`17.86 ms/tok`) | **公式比 2.17〜2.20 倍** |
| 長文 Prefill (512 tok) | 約 50 tok/s 帯 | **`243.49 tok/s`** (`2.10 s`) | 逐次比 **4.58 倍** / FP16 ピーク 98.3% |
| 長文 Prefill (4,560 tok NIAH) | 約 50 tok/s 帯 | **`224.15 tok/s`** (`20.34 s`) | NIAH 100% 正答 |
| 128K Decode (Q4_0 Dense) | 16.12 tok/s *(FP16 KV)* | **`27.38 tok/s`** | Q4_0 KV 2.42 GB |
| 128K Decode (Quest 16K) | — | **`42.17 tok/s`** | 16K〜128K まで 42〜45 tok/s 維持 |
| 256K Decode (Q4_0 Dense) | OOM | **`18.50 tok/s`** | Q4_0 KV 4.83 GB（16 GB に収容） |
| 256K Decode (Quest 32K / 16K) | OOM | **`36.25 / 39.58 tok/s`** | 4.5K NIAH 100% 正答 |
| 投機的デコード (仕様書編集) | — | **`92.84 tok/s`** (`10.77 ms/tok`) | **公式比 3.66 倍**・受理率 91.8%・0 diff |
| 投機的デコード (Rust コード / EAGLE) | — | **`88.11 tok/s`** (`11.35 ms/tok`) | **公式比 3.47 倍**・受理率 91.1%・0 diff |
| 投機的デコード (未知 日本語 QA / EAGLE) | — | **`56.87 tok/s`** (`17.58 ms/tok`) | 確信度ゲーティング＋PHOTON Cosine 損失 |

### `Muse-Glimmer-1.5-30B` + 3 値 `DFlash-2`（ハイブリッド 22 層 Q4 + 30 層 `PQ2_0` STE-QAT、`--attn-q8`）

32K コンテキスト常駐（`--dflash-block 4 --dflash-verify 3`）時の実測メモリ: **VRAM `15,859 / 16,384 MiB`**、**ホスト RAM `330 MiB`（Swap `0`）**。

| 評価項目 | 単体 (Batch=1) | **`+ DFlash-2` (CUDA Graph)** | 備考・品質 |
|---|---:|---:|---|
| Python コード生成 (`is_prime`, CLI) | 28.31 tok/s | **`53.06 tok/s`** (`18.85 ms/tok`) | **1.87 倍**・受理率 82.4% (`3.47 tok/step`)・**100% ビット一致** |
| Python コード生成 (OpenAI SSE API) | — | **`56.84 tok/s`** | `/v1/chat/completions` 実ストリーム計測 |
| 厳密ツール JSON (`run_pytest`) | — | **`43.93 tok/s`** | 1 行厳密 JSON 出力＋即座に停止 |
| 思考あり (`enable_thinking: true`) | — | **`42.70 tok/s`** | `to=self` 思考過程＋`split`/`strip` 分離対応 |
| 英語論理推論 | 28.81 tok/s | **`40.76 tok/s`** | 単体 Greedy と完全一致 |
| Rust コード生成 | 28.31 tok/s | **`36.66 tok/s`** | そのままコンパイル可能な実装を出力 |
| 日本語算数 QA（和差算） | — | **`34.99 tok/s`** | 途中式・検算含め正確に日本語回答 |
| 長文 Chunked Prefill (4K〜6.7K) | 約 16.3 tok/s *(逐次)* | **`149.1 tok/s`** | 逐次比 **9.15 倍**（6.7K 高速 BPE 処理 `0.14 秒`） |
| 6.8K 長文マルチターン (`cache_hit=6,734`) | — | **`33.04 tok/s`** *(冷却時)* / **`23.19 tok/s`** *(連続負荷時)* | 総応答 **`3.58 秒`**・NIAH 100% 正答（2.4K / 4.4K / 6.7K） |

### `Loyal-Puli-1.5-30B`（`TQ1_G`, 7.6 GB）+ 3 値 `DFlash-2`（**64K〜131K フルコンテキスト**・100% VRAM 常駐）

公式 3 値 QAT モデル（`LoyalAI/Loyal-Puli-1.5-30B-GGUF`）を Column-Major Pos/Neg 16-entry LUT カーネル（`puli_ops.cu`）で実行。**131K フルコンテキスト** で単体 **VRAM `11,059 / 16,384 MiB`**（ホスト RAM `282 MiB`、Swap `0`）、3 値 DFlash-2 併用でも **VRAM `約 13.0 GiB`** に余裕で収容。

| 評価項目 | 単体 (Batch=1) | **`+ DFlash-2` (`blk=4, vk=3`)** | 備考・品質 |
|---|---:|---:|---|
| 日本語 QA + Python (`is_prime`, 32K) | **`32.08 tok/s`** (`31.17 ms/tok`) | — | Prefill **`122.96 tok/s`**・日本語・コードとも高精度 |
| Python コード + 計算量解説 (**131K ctx**) | **`31.57 tok/s`** (`31.68 ms/tok`) | **`41.92 tok/s`** (`23.86 ms/tok`) | 受理率 **75.3%** (`3.27 tok/step`)・**100% ビット一致** |
| 厳密ツール呼び出し JSON (32K) | — | **`44.65 tok/s`** (`22.40 ms/tok`) | 受理率 **88.9%** (`3.50 tok/step`)・1 行厳密 JSON 出力 |

---

## 主な技術的特徴

1. **5 要素 1 バイト T-MAC 共有メモリ LUT（`--planes 3`）**:
   - 5 つの 3 値重みを 1 バイト（$3^5 = 243 \le 256$, スケール込み 1.75 bpw）に極限パックし、反対称 2 チーム LUT 構築（$\text{LUT}[242 - k] = -\text{LUT}[k]$）・奇数ストライド共有メモリ（`[26][244]`）・3-LDG スケール統合により、LM Head で **`551 GB/s`**（P100 HBM2 実測天井 `602.7 GB/s` の **91.4%**）を達成。P100 倍速 `half2`（`--planes 2`）および純 INT32 SWAR（`--planes 1`）も搭載。
2. **Outer-Product v2 Q4/Q8 GEMV & 1-Load Batch-4/8 T-MAC（`dflash2_ops.cu`）**:
   - `Muse-Glimmer-1.5-30B` のハイブリッド Q4/Q8 層および DFlash-2 検証パス（`K=4`）向けに、`__hfma2` + PTX `prmt` 展開、バンク競合回避 Swizzled SMEM（`[16][34]` / `[32][34]`）、Chunk-4 `uint4` ロード、単一重みロード Batch-4/8 T-MAC 検証カーネルを実装。全 20 カーネルで **`sm_60` レジスタスピル `0 bytes`** を達成。
3. **検証パス & 長文向け Split-KV FlashAttention**:
   - `Muse-Glimmer-1.5` の検証アテンション（`K=4` Causal + Sliding Window 2048 + 13 層 NoPE Full Attention）および `DFlash-2` 非因果アテンションの双方で KV キャッシュを SM 横断分割（`SPLIT_KV`）し、長文時のシリアル走査ボトルネックを解消。
4. **全層 CUDA Graph ＋ 極限カーネル融合**:
   - Bonsai 64 層デコードだけでなく、Muse Glimmer 単一トークンデコード・DFlash-2 ドラフト・DFlash-2 検証パスもデバイス側動的状態（`_dpos` / `_dctx` / `_danchor`）による CUDA Graph 1 本起動へ集約。Embedding Lookup を含め 100% GPU VRAM 内で完結。
5. **Hybrid Chunked Prefill**:
   - T-MAC / Q4 / Q8 重みを 2 ストリーム非同期でダブルバッファ展開しつつ P100 の倍速 `cublasGemmEx`（FP16 18.7 TFLOPS）へ投入し、Causal FlashAttention とチャンク GDN 更新を結合。
6. **16 GB VRAM での 256K 超長文推論（Bonsai）& 32K RAM 退避ゼロ（Muse Glimmer）**:
   - グループ 32 Head-Major `Q4_0` KV キャッシュ（Bonsai 256K 時 `4.83 GB`、Muse Glimmer 32K 時 `約 0.96 GB`）＋ **Quest Page-Level Sparse Attention**（`page_size = 128`, 厳密 `[k_min, k_max]` 上界ページ選択、CUDA Graph 完全対応）。
7. **無劣化・投機的デコード（GDN ロールバック / EAGLE / 3 値 DFlash-2）**:
   - **Bonsai 2.5**: Batch-2/4 `__half2` T-MAC 検証＋83 MB 非同期 D2D GDN スナップショット（`~0.5 ms` ロールバック）。追加重み不要の Adaptive Prompt Lookup（`--speculative`）と、P100 単機蒸留可能な 47 MB Bottleneck EAGLE ヘッド（`--eagle`）＋ GPU Softmax 確信度ゲーティング（`--eagle-thresh`）に対応。
   - **Muse Glimmer 1.5**: 5 層 3 値 `DFlash-2` 並列ブロックドラフター（`--dflash-draft`）を完全 GPU 実装（Dynamic Grouped Conv、2 段階厳密 Top-16 選択、Q8 CandidateSelector Walk）。
8. **$O(N \log N)$ 高速 BPE トークナイザー & プリパックキャッシュ（`MG_PACK_CACHE`）**:
   - 整数 ID 二重連結リスト＋最小ヒープによる $O(N \log N)$ BPE エンコーダで 6.8K〜30K プロンプトを `< 0.1 秒` で処理（素朴 BPE 比 380 倍以上高速化）。`MG_PACK_CACHE` を設定するとパック済み Muse Glimmer / Loyal Puli 重みをディスクキャッシュし、再起動時間を大幅に短縮できます。
9. **Column-Major Pos/Neg 16-Entry LUT による `TQ1_G` 超高速推論（`puli_ops.cu`）**:
   - 58 バイトの `GGML_TYPE_TQ1_G` ブロック（256 重み・16 サブグループ 2-bit ゲイン・2 ブロックスケール）を VRAM 増量ゼロのまま Column-Major `[K/128, M]` の `pos/neg` ビットマスク（`w_lo`, `w_hi`, `meta`）へ再パックし、ロード時に `attn_q`/`attn_k` の `GGML_ROPE_TYPE_NORM → NEOX` 行順復元を 0 コスト実施。MLP で **`421.7 GB/s`**、`Q4_1` LM Head で **`451.6 GB/s`**、全 18 カーネル **`0 bytes spill`** を達成。

---

## 動作要件・ビルド方法

- **GPU**: NVIDIA Tesla P100（`sm_60`, 16 GB VRAM）。他の NVIDIA GPU 向けは `CUDA_ARCH=sm_XX` で指定可能。
- **CUDA Toolkit**: CUDA 12.x（CUDA 12.6 + ドライバ 580 系で検証済み。`sm_60` 対応のツールキット／ドライバが必要）
- **Rust**: 1.80 以上（Rust 1.100 で検証済み）
- **OS**: Linux（Ubuntu 24.04 で検証済み）

```bash
# リリースビルド（CUDA_HOME / PATH 上の nvcc / /usr/local/cuda を自動検出）
cargo build --release

# CUDA パスやターゲットアーキテクチャを明示する場合
CUDA_HOME=/usr/local/cuda-12.6 CUDA_ARCH=sm_60 cargo build --release

# 単体テスト（CUDA 有効）
cargo test --lib

# GPU / nvcc なし環境での API・トークナイザー・サンプリング・キュー・HTTP/SSE モックテスト
cargo test --lib --no-default-features
```

---

## モデルの入手

GGUF メタデータからアーキテクチャ（`qwen35` / `muse_glimmer` / `muse-glimmer`）を自動判別してロードします：

- **Ternary-Bonsai-2.5-27B**: [`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)（`PQ2_0` 形式、例: `Ternary-Bonsai-2.5-27B-Unlock.gguf`）
- **Muse-Glimmer-1.5-30B + DFlash-2**: 量子化済み `FWHT-512` `PQ2_0` / ハイブリッド 22 層保護 + STE-QAT 本体 GGUF および 3 値 DFlash-2 ドラフトモデルを Hugging Face にて公開しています: [`Ryma/Muse-Glimmer-1.5-30B-p100-ternary-GGUF`](https://huggingface.co/Ryma/Muse-Glimmer-1.5-30B-p100-ternary-GGUF)（`meta-models/Muse-Glimmer-1.5-30B` / `Muse-Glimmer-1.5-30B-assistant` 派生、Apache 2.0）:
  ```bash
  hf download Ryma/Muse-Glimmer-1.5-30B-p100-ternary-GGUF --local-dir ./models/muse-glimmer-p100
  ```
- **Loyal-Puli-1.5-30B（`TQ1_G`, 7.6 GB）**: [`LoyalAI/Loyal-Puli-1.5-30B-GGUF`](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF)（`Loyal-Puli-1.5-30B-TQ1_G.gguf`、上記 3 値 `DFlash-2` ドラフトとそのまま併用可能で 131K・42〜45 tok/s を実現）。※ Loyal Puli 1.5 のモデル重みは Loyal AI の No Anthropic License v1.0（NAL）が適用されます。本エンジンは起動バナーおよび API レスポンスヘッダ `X-Model-Attribution: Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)` を自動付与します。

モデルパスは `--model /path/to/model.gguf` または環境変数 `BONSAI_MODEL_PATH` で指定します。

---

## クイックスタート

### 1. スタンドアロン CLI（`bonsai_cli`）

```bash
# --- Ternary-Bonsai-2.5-27B ---

# 短文高速生成（T-MAC LUT + CUDA Graph）
./target/release/bonsai_cli \
  --model /path/to/Ternary-Bonsai-2.5-27B-Unlock.gguf \
  --planes 3 --max-ctx 4096 \
  --prompt "Tesla P100 が 3 値 LLM 推論に向いている理由を簡潔に説明してください。" \
  --max-tokens 128

# Adaptive Prompt Lookup 投機的デコード（追加重み不要）
./target/release/bonsai_cli \
  --model /path/to/Ternary-Bonsai-2.5-27B-Unlock.gguf \
  --planes 3 --max-ctx 4096 --speculative \
  --prompt "以下の仕様書を整理して..." --max-tokens 128

# 長文コンテキスト速度スイープ（128 〜 256K）
./target/release/bonsai_cli \
  --model /path/to/Ternary-Bonsai-2.5-27B-Unlock.gguf \
  --planes 3 --max-ctx 262144 --sparse-budget 16384 --bench-ctx 0

# Chunked Prefill ベンチマーク（512 / 2048 / 4096 トークン）
./target/release/bonsai_cli \
  --model /path/to/Ternary-Bonsai-2.5-27B-Unlock.gguf \
  --planes 3 --max-ctx 8192 --bench-prefill 2048

# --- Muse-Glimmer-1.5-30B + 3 値 DFlash-2 ---

# 32K 高速推論（3 値 DFlash-2 + Q8 Attention・RAM 退避ゼロ）
./target/release/bonsai_cli \
  --model /path/to/Muse-Glimmer-1.5-30B-PQ2_0-fwht512-mlp30q4_22-denseF16-steqat.gguf \
  --dflash-draft /path/to/Muse-Glimmer-1.5-30B-assistant-PQ2_0-fwht512-mlp3-denseF16.gguf \
  --dflash-block 4 --dflash-verify 3 \
  --attn-q8 --max-ctx 32768 \
  --prompt "Write a clean Python function is_prime(n) with docstring." \
  --max-tokens 256

# --- Loyal-Puli-1.5-30B (TQ1_G, 7.6 GB) + 3 値 DFlash-2（最大 131K コンテキスト！） ---
./target/release/bonsai_cli \
  --model /path/to/Loyal-Puli-1.5-30B-TQ1_G.gguf \
  --dflash-draft /path/to/Muse-Glimmer-1.5-30B-assistant-PQ2_0-fwht512-mlp3-denseF16.gguf \
  --dflash-block 4 --dflash-verify 3 \
  --max-ctx 131072 \
  --prompt "Write a concise Python function is_prime(n) with edge cases handled." \
  --max-tokens 256
```

### 2. OpenAI 互換 API サーバー（`ternary-swar-server`）

```bash
# --- Ternary-Bonsai-2.5-27B（通常 32K 運用; 学習済み EAGLE がある場合は --eagle <path> --eagle-thresh 0.50 を追加） ---
./target/release/ternary-swar-server \
  --model /path/to/Ternary-Bonsai-2.5-27B-Unlock.gguf \
  --model-name ternary-bonsai-2.5-27b \
  --host 0.0.0.0 --port 8080 \
  --planes 3 --max-ctx 32768 \
  --speculative \
  --think-mode passthrough \
  --max-queue 8 --queue-timeout 60 --request-timeout 300

# --- Ternary-Bonsai-2.5-27B（128K / 256K 超長文運用・Quest Sparse Attention） ---
./target/release/ternary-swar-server \
  --model /path/to/Ternary-Bonsai-2.5-27B-Unlock.gguf \
  --host 0.0.0.0 --port 8080 \
  --planes 3 --max-ctx 131072 --sparse-budget 16384

# --- Muse-Glimmer-1.5-30B + 3 値 DFlash-2（32K・RAM 退避ゼロ・約 15.5 GiB VRAM） ---
MG_PACK_CACHE=/path/to/cache/muse_glimmer_q8.mgcache \
./target/release/ternary-swar-server \
  --model /path/to/Muse-Glimmer-1.5-30B-PQ2_0-fwht512-mlp30q4_22-denseF16-steqat.gguf \
  --dflash-draft /path/to/Muse-Glimmer-1.5-30B-assistant-PQ2_0-fwht512-mlp3-denseF16.gguf \
  --dflash-block 4 --dflash-verify 3 \
  --model-name muse-glimmer-1.5-30b-ternary \
  --host 0.0.0.0 --port 8080 \
  --attn-q8 --max-ctx 32768 \
  --think-mode passthrough \
  --max-queue 8 --queue-timeout 60 --request-timeout 300

# --- Loyal-Puli-1.5-30B (TQ1_G) + 3 値 DFlash-2（64K〜131K・RAM 退避ゼロ） ---
MG_PACK_CACHE=/path/to/cache/loyal_puli_tq1g.mgpl4 \
./target/release/ternary-swar-server \
  --model /path/to/Loyal-Puli-1.5-30B-TQ1_G.gguf \
  --dflash-draft /path/to/Muse-Glimmer-1.5-30B-assistant-PQ2_0-fwht512-mlp3-denseF16.gguf \
  --dflash-block 4 --dflash-verify 3 \
  --model-name loyal-puli-1.5-30b-ternary \
  --host 0.0.0.0 --port 8080 \
  --max-ctx 65536 \
  --enable-thinking --think-mode split \
  --max-queue 8 --queue-timeout 60 --request-timeout 300
```

---

## OpenAI 互換 API 仕様

`openai` Python SDK / LiteLLM / CrewAI / Open WebUI / Cursor / Continue 等から `base_url` を指定するだけで接続できます。

### 対応エンドポイント

| メソッド | パス | 用途 |
|---|---|---|
| `GET` | `/health`（および `/`） | 稼働状態・キャッシュ長・キュー状況の確認 |
| `GET` | `/v1/models` | モデル一覧 |
| `GET` | `/v1/models/<id>` | 単一モデル情報 |
| `POST` | `/v1/chat/completions` | チャット補完（非ストリーム JSON / `stream: true` SSE 両対応） |
| `POST` | `/v1/completions` | テキスト補完（JSON / SSE 両対応） |
| `OPTIONS` | `*` | CORS プリフライト |

### 主なパラメータ（`POST /v1/chat/completions`）

- `messages`: `system` / `developer`（`system` に正規化）/ `user` / `assistant`、文字列および配列パーツ形式に対応
- `temperature` (`[0.0, 2.0]`, 既定 `0.0`) / `top_p` (`(0.0, 1.0]`, 既定 `1.0`) / `seed`（任意）:
  - `temperature <= 0.0`: 決定論的 Greedy デコード（CUDA Graph + Prompt Lookup / EAGLE / DFlash-2 投機デコードがフル稼働し最速）
  - `temperature > 0.0`: GPU 計算済み FP32 logits を用いた厳密な Nucleus サンプリング（Batch=1 CUDA Graph 経路へ自動切替）
- `max_tokens` / `max_completion_tokens`、`stop`（SSE 時の途中漏れを防ぐスライディングバッファ付き）、`stream`、`stream_options.include_usage`
- `usage`: 非ストリーム時は常時返却（SSE 時は `stream_options.include_usage: true` で返却）
- `response_format`: `text` / `json_object` / `json_schema` を安全受理（※ 現在は文法制約デコード未実装、プロンプト指示ベース）

### 思考・推論の分離（`<think>` および Muse Glimmer `to=self` 両対応）

Qwen3.5/Bonsai の `<think>...</think>` と Muse Glimmer 1.5 の `to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>` の双方について、JSON・SSE ストリーミングともにサーバー側分離に対応しています：

1. **思考生成の既定（`--enable-thinking` / リクエスト `enable_thinking`）**:
   - 既定は `false`:
     - **Bonsai 2.5**: プロンプト末尾へ空の `<think>\n\n</think>\n\n` を付与して高速・簡潔に応答、マルチターン Prefix KV+GDN キャッシュを 100% ヒット。
     - **Muse Glimmer 1.5**: `Reasoning strength: 8.` を設定し `<|start|>assistant to=user<|message|>` から即座に本回答を開始。
   - `--enable-thinking` またはリクエスト内 `"enable_thinking": true` で思考過程を生成します（Muse Glimmer では `Reasoning strength: 256.` + `to=self` ルーティング）。
2. **出力フィルタ（`--think-mode <MODE>` / リクエスト `think_mode` または `separate_thinking`）**:
   - `passthrough`（既定）: モデルの生出力をそのまま `content` に素通しで返却。
   - `split`: `<think>...</think>` または `to=self<|message|>...<|eom|>` を `reasoning_content`（SSE では `delta.reasoning_content`）へ分離し、`to=user` / 思考後の本回答のみ `content` に返却。
   - `strip`: `<think>...</think>` または `to=self` ブロックをサーバー側で除去し、本回答のみ `content` に返却。

### 同時リクエスト FIFO キュー・タイムアウト・エラー仕様

単一 GPU の KV / GDN 状態を保護するため、推論実行は **FIFO キューで直列化**されます。入力検証・コンテキスト長チェック・キュー取得を **SSE `200 OK` ヘッダー送出前** に行うため、ストリーミング時でも混雑・入力エラーが正しい HTTP ステータス＋OpenAI 形式 JSON（`{"error": {"message", "type", "param", "code"}}`）で返ります。

| 状況 | HTTP ステータス | `error.type` | `error.code` | 備考 |
|---|---|---|---|---|
| 不正 JSON / 空 `messages` / 範囲外パラメータ | `400 Bad Request` | `invalid_request_error` | `invalid_json` / `invalid_parameter` | `param` 付き |
| プロンプト長 $\ge$ `--max-ctx` | `400 Bad Request` | `invalid_request_error` | `context_length_exceeded` | SSE 送出前に返却 |
| 未知エンドポイント / 未知モデル ID | `404 Not Found` | `invalid_request_error` | `not_found` / `model_not_found` | |
| 待機キューが `--max-queue`（既定 `8`）に到達 | `429 Too Many Requests` | `rate_limit_error` | `server_busy` | `Retry-After: 5` |
| キュー待機が `--queue-timeout`（既定 `60s`）を超過 | `503 Service Unavailable` | `server_error` | `queue_timeout` | `Retry-After: 5` |
| 単一推論が `--request-timeout`（既定 `300s`）を超過 | `200 OK`（途中打切） | — | — | `finish_reason: "length"` で解放 |

### クライアント接続例 & 疎通テスト

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="sk-local")
resp = client.chat.completions.create(
    model="muse-glimmer-1.5-30b-ternary",  # または "ternary-bonsai-2.5-27b"
    messages=[{"role": "user", "content": "こんにちは！"}],
    temperature=0.0,
    max_tokens=128,
    extra_body={"enable_thinking": True, "think_mode": "split"},
)
print("思考:", getattr(resp.choices[0].message, "reasoning_content", None))
print("回答:", resp.choices[0].message.content)
```

```bash
pip install openai
python tests/test_openai_compat.py --base-url http://127.0.0.1:8080/v1
```

常駐運用用の systemd ユニット雛形：
- [deploy/ternary-swar-server.service](deploy/ternary-swar-server.service)（Bonsai 2.5 27B）
- [deploy/ternary-swar-server-muse-glimmer.service](deploy/ternary-swar-server-muse-glimmer.service)（Muse Glimmer 1.5 30B + DFlash-2, 32K）
- [deploy/ternary-swar-server-loyal-puli.service](deploy/ternary-swar-server-loyal-puli.service)（Loyal Puli 1.5 30B `TQ1_G` + DFlash-2, 64K / 最大 131K）

---

## P100 単機での Bottleneck EAGLE ヘッド蒸留手順（Bonsai 2.5）

```bash
# 1. Hadamard 吸収済み FP16 Embedding / LM Head をエクスポート（約 2 秒）
./target/release/bonsai_cli --model /path/to/model.gguf --planes 3 \
  --export-eagle-base ./eagle_work

# 2. テキストコーパスから最終隠れ状態を収集
./target/release/bonsai_cli --model /path/to/model.gguf --planes 3 \
  --dump-eagle-data ./corpus.txt ./eagle_work/train_data.bin

# 3. PHOTON Cosine Distance 損失付きで Bottleneck EAGLE ヘッドを学習（PyTorch + CUDA）
python3 scripts/train_eagle.py \
  --base-dir ./eagle_work \
  --data ./eagle_work/train_data.bin \
  --out ./eagle_work/eagle_head.bin \
  --epochs 8 --cos-alpha 0.3
```

学習済みの `eagle_head.bin` を `--eagle ./eagle_work/eagle_head.bin --eagle-thresh 0.50` で指定して起動します。

---

## プロジェクト構成

```text
p100-ternary-swar/
├── build.rs                                # nvcc 自動検出・CUDA カーネル静的ビルド
├── Cargo.toml
├── cuda/
│   ├── include/                            # 共通 CUDA ヘッダ・C FFI 宣言
│   └── src/
│       ├── tmac_lut_group128.cu            # 5-trit T-MAC 共有メモリ LUT GEMV
│       ├── half2_gemv_group128.cu          # P100 倍速 half2 3 値 GEMV
│       ├── swar_gemv*.cu                   # 純 INT32 SWAR 3 値 GEMV
│       ├── qwen35_ops.cu                   # Qwen3.5/Bonsai GDN, FullAttn, Q4_0 KV, Quest Sparse
│       ├── prefill_kernels.cu              # Hybrid Chunked Prefill + FlashAttention
│       ├── eagle_kernels.cu                # Bottleneck EAGLE MTP カーネル
│       ├── muse_glimmer_ops.cu             # Muse Glimmer FWHT-512, Q4/Q8, Sliding/NoPE Attn
│       ├── dflash2_ops.cu                  # Outer-Product v2, Split-KV Verify, DFlash-2 カーネル
│       └── puli_ops.cu                     # Loyal Puli 1.5 TQ1_G Column-Major LUT16, Q4_1 & FWHT-512
├── src/
│   ├── gguf.rs                             # ゼロコピー GGUF パーサー & PQ2_0 / T-MAC 並列パッカー
│   ├── model.rs                            # 64 層 Qwen3.5/Bonsai GPU エンジン + GDN ロールバック + EAGLE
│   ├── muse_glimmer.rs                     # 52 層 Muse Glimmer 1.5 エンジン + DFlash-2 CUDA Graph
│   ├── tokenizer.rs                        # O(N log N) 高速バイトレベル BPE + UTF-8 安全ストリーム復元
│   ├── sampling.rs                         # FP32 temperature + top_p Nucleus サンプラー
│   ├── openai_api.rs                       # OpenAI HTTP/SSE, <think>/to=self 分離フィルタ, FIFO キュー
│   └── bin/
│       ├── ternary_swar_server.rs          # OpenAI 互換 API サーバー（Bonsai + Muse Glimmer 両対応）
│       ├── bonsai_cli.rs                   # CLI・ベンチマーク・EAGLE データ出力
│       ├── bench_bonsai27b.rs              # 実重みレイヤー DSE マイクロベンチマーク
│       └── bench_gemv.rs                   # GEMV vs cuBLAS マイクロベンチマーク
├── scripts/
│   └── train_eagle.py                      # P100 単機 EAGLE ドラフトヘッド蒸留スクリプト
├── deploy/
│   ├── ternary-swar-server.service
│   ├── ternary-swar-server-muse-glimmer.service
│   └── ternary-swar-server-loyal-puli.service
└── tests/
    ├── correctness.rs                      # CUDA カーネル整数/FP32 厳密一致テスト
    └── test_openai_compat.py               # OpenAI Python SDK エンドツーエンド疎通テスト
```

---

## ライセンス

以下のいずれかのライセンス（デュアルライセンス）の下で利用できます：

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))
