# p100-ternary-swar

**English** | [日本語](README.ja.md)

A standalone **Rust + CUDA (`sm_60`)** ternary (1.58-bit) LLM inference engine and OpenAI-compatible API server built from scratch for **NVIDIA Tesla P100 (16 GB HBM2, Pascal, no Tensor Cores, no `__dp4a`)** — designed for **zero host-RAM offload (100% VRAM resident)**.

Supports **three frontier 27B–30B ternary model configurations** on a single 2016 Tesla P100:

### 1. `Ternary-Bonsai-2.5-27B` (64-layer Qwen3.5 Hybrid: 48 GDN SSM + 16 Full Attention)
- **55.98 tok/s** pure Batch=1 decode (**2.20×** faster than official `llama.cpp-prism` on `sm_60`)
- **243.49 tok/s** chunked prefill (**98.3%** of P100 FP16 peak compute, 18.39 TFLOPS)
- **42.17 tok/s @ 128K** and **39.58 tok/s @ 256K** context on a single 16 GB P100 (Q4_0 KV + Quest Page-Level Sparse Attention)
- **88.11–92.84 tok/s** (**3.47–3.66×**) with lossless 48-layer GDN rollback speculative decoding (Adaptive Prompt Lookup + Bottleneck EAGLE MTP head)

### 2. `Muse-Glimmer-1.5-30B` + `DFlash-2` (52-layer 3:1 Sliding/NoPE Hybrid + 5-layer Parallel Block Draft)
- **53.06 tok/s** CLI / **56.84 tok/s** SSE decode (**1.87×** over single-token baseline, **100% bit-exact** lossless verification) using ternary `DFlash-2` (`blk=4, vk=3`) + single-launch CUDA Graphs
- **149.1 tok/s** chunked prefill (**9.15×** vs sequential) with **zero host-RAM offload** (`15.5 GiB / 16 GiB` VRAM @ 32K context, `330 MiB` host RAM, `0` Swap)
- **43.93 tok/s** strict tool-calling JSON, **42.70 tok/s** chain-of-thought (`to=self`), and **33.04 tok/s** at 6.8K context with 100% Needle-in-a-Haystack pass and $O(N \log N)$ fast BPE tokenization (`< 0.1 s` for 6.8K prompts)

### 3. `Loyal-Puli-1.5-30B` (`TQ1_G`, 7.6 GB) + Ternary `DFlash-2` (Full **131K Context** in 16 GB VRAM)
- Native **GGML `TQ1_G` (type 144)** + `Q4_1` + `Q8_0` + per-channel `in_scale` `FWHT-512` support with custom **Column-Major Pos/Neg 16-entry LUT** CUDA kernels (**421.7 GB/s** on MLP projections, **0 bytes spill** across all 18 kernels)
- **31.6–32.1 tok/s** single-token decode and **123.0 tok/s** chunked prefill; **41.92–44.65 tok/s** (**100% bit-exact**, **75.3–88.9% acceptance**) when paired with the ternary `DFlash-2` drafter (`blk=4, vk=3`)
- Fits the **entire 131,072-token (131K) full context** inside a single 16 GB P100 with zero host-RAM offload (**11.06 GiB** single / **~13.0 GiB** with DFlash-2, `282 MiB` host RAM, `0` Swap) and automatically attaches NAL Section 10 attribution headers (`X-Model-Attribution`)

### Shared Native API Server
- Zero-dependency native **OpenAI-compatible HTTP/SSE API server** (`ternary-swar-server`, ~3.7 MB binary) with multi-turn Prefix KV/GDN cache reuse, `temperature`/`top_p` sampling, `<think>` & Muse Glimmer `to=self` `split`/`strip` filtering, and FIFO request queuing.

---

## Benchmarks (Single Tesla P100-SXM2-16GB)

Measured on Ubuntu 24.04 / CUDA 12.6 / NVIDIA Driver 580.x. Zero host-RAM offload across all configurations.

### `Ternary-Bonsai-2.5-27B` (`PQ2_0`, 6.8 GB, ~51–64 W, 56–65°C)

| Workload | `llama.cpp-prism` (`sm_60`) | **`p100-ternary-swar`** | Notes |
|---|---:|---:|---|
| Short Decode (Batch=1, Greedy) | 25.4–25.8 tok/s | **55.98 tok/s** (`17.86 ms/tok`) | **2.17–2.20×** speedup, 0 diff |
| Chunked Prefill (512 tok) | ~50 tok/s | **243.49 tok/s** (`2.10 s`) | **4.58×** vs sequential, 98.3% FP16 peak |
| Chunked Prefill (4,560 tok NIAH) | ~50 tok/s | **224.15 tok/s** (`20.34 s`) | 100% Needle-in-a-Haystack pass |
| 128K Context Decode (Q4_0 Dense) | 16.12 tok/s *(FP16 KV)* | **27.38 tok/s** | 2.42 GB KV cache |
| 128K Context Decode (Quest 16K) | — | **42.17 tok/s** | 42–45 tok/s flat across 16K–128K |
| 256K Context Decode (Q4_0 Dense) | OOM | **18.50 tok/s** | 4.83 GB KV cache (fits in 16 GB VRAM) |
| 256K Context Decode (Quest 32K / 16K) | OOM | **36.25 / 39.58 tok/s** | 100% 4.5K NIAH pass |
| Speculative Decode (Spec Editing) | — | **92.84 tok/s** (`10.77 ms/tok`) | **3.66×**, 91.8% accept, 0 diff bytes |
| Speculative Decode (Rust Code, EAGLE) | — | **88.11 tok/s** (`11.35 ms/tok`) | **3.47×**, 91.1% accept, 0 diff bytes |
| Speculative Decode (Unseen JA QA, EAGLE) | — | **56.87 tok/s** (`17.58 ms/tok`) | Confidence gating + PHOTON cosine loss |

### `Muse-Glimmer-1.5-30B` + Ternary `DFlash-2` (`hybrid22 Q4 + 30L PQ2_0 STE-QAT`, `--attn-q8`, 100% VRAM Resident)

32K context deployment with DFlash-2 (`--dflash-block 4 --dflash-verify 3`): **`15,859 / 16,384 MiB` VRAM**, **`330 MiB` host RAM (`0` Swap)**.

| Workload | Baseline (Batch=1) | **`+ DFlash-2` (CUDA Graph)** | Notes |
|---|---:|---:|---|
| Python Code Generation (`is_prime`, CLI) | 28.31 tok/s | **53.06 tok/s** (`18.85 ms/tok`) | **1.87×**, 82.4% accept (`3.47 tok/step`), **100% bit-exact** |
| Python Code Generation (OpenAI SSE API) | — | **56.84 tok/s** | Live `/v1/chat/completions` streaming |
| Tool-Calling Strict JSON (`run_pytest`) | — | **43.93 tok/s** | Clean single-line JSON + immediate stop |
| Chain-of-Thought (`enable_thinking: true`) | — | **42.70 tok/s** | Verified `to=self` reasoning + `split`/`strip` |
| English Reasoning / Logic | 28.81 tok/s | **40.76 tok/s** | Exact greedy match vs baseline |
| Rust Code Generation | 28.31 tok/s | **36.66 tok/s** | Compilable implementation |
| Japanese Arithmetic QA | — | **34.99 tok/s** | Correct step-by-step Japanese reasoning |
| Chunked Prefill (4K–6.7K) | ~16.3 tok/s *(seq)* | **149.1 tok/s** | **9.15×** vs sequential (`0.14 s` fast BPE for 6.7K) |
| 6.8K Long-Context Multi-Turn (`cache_hit=6,734`) | — | **33.04 tok/s** *(cool)* / **23.19 tok/s** *(sustained)* | **3.58 s** total wall time, 100% NIAH pass (2.4K/4.4K/6.7K) |

### `Loyal-Puli-1.5-30B` (`TQ1_G`, 7.6 GB) + Ternary `DFlash-2` (**64K–131K Full Context**, 100% VRAM Resident)

Official ternary QAT model (`LoyalAI/Loyal-Puli-1.5-30B-GGUF`) running with custom Column-Major Pos/Neg 16-entry LUT CUDA kernels (`puli_ops.cu`). Full **131K context** fits in **`11,059 / 16,384 MiB` VRAM** single (`282 MiB` host RAM, `0` Swap) and **`~13.0 / 16.0 GiB` VRAM** with ternary DFlash-2.

| Workload | Baseline (Batch=1) | **`+ DFlash-2` (`blk=4, vk=3`)** | Notes |
|---|---:|---:|---|
| Japanese QA + Python (`is_prime`, 32K) | **32.08 tok/s** (`31.17 ms/tok`) | — | **122.96 tok/s** prefill, accurate JP & Python |
| Python Code + Complexity (**131K ctx**) | **31.57 tok/s** (`31.68 ms/tok`) | **41.92 tok/s** (`23.86 ms/tok`) | **75.3% accept** (`3.27 tok/step`), **100% bit-exact** |
| Strict Tool-Calling JSON (32K) | — | **44.65 tok/s** (`22.40 ms/tok`) | **88.9% accept** (`3.50 tok/step`), clean single-line JSON |

---

## Key Technical Highlights

1. **5-Trit Shared-Memory T-MAC LUT (`--planes 3`)**: Packs 5 ternary weights per byte ($3^5 = 243 \le 256$, 1.75 bpw with FP16 scales), uses antisymmetric 2-team LUT construction ($\text{LUT}[242 - k] = -\text{LUT}[k]$), odd-stride SMEM padding (`[26][244]`), and 3-LDG scale fusion — reaching **551 GB/s** on LM Head (91.4% of P100 measured HBM2 ceiling). Also includes P100 native `half2` (`--planes 2`) and pure INT32 SWAR (`--planes 1`) kernels.
2. **Outer-Product v2 Q4/Q8 GEMV & Single-Load Batch-4/8 T-MAC (`dflash2_ops.cu`)**: For `Muse-Glimmer-1.5-30B` hybrid Q4/Q8 layers and DFlash-2 verification (`K=4`), uses `__hfma2` + PTX `prmt` byte unpacking, swizzled shared memory (`[16][34]` / `[32][34]`), chunk-4 `uint4` loads, and 1-load multi-token T-MAC batch verification — compiling with **0 bytes register spill** across all 20 kernels on `sm_60`.
3. **Split-KV FlashAttention for Verification & Long Context**: Both `Muse-Glimmer-1.5` verification passes (`K=4` causal + Sliding Window 2048 + 13-layer NoPE Full Attention) and `DFlash-2` non-causal context attention partition the KV cache across SMs (`SPLIT_KV`), preventing single-SM serial scan bottlenecks at long contexts.
4. **Full-Layer CUDA Graph + Kernel Fusion**: Captures entire 64-layer Bonsai decode steps as well as Muse Glimmer single-token decode, DFlash-2 draft, and DFlash-2 verify passes into CUDA Graphs (`_dpos`/`_dctx`/`_danchor` device-side dynamic state), eliminating host-to-device launch overhead and keeping token embeddings 100% VRAM-resident.
5. **Hybrid Chunked Prefill**: Unpacks T-MAC / Q4 / Q8 tiles on-the-fly into double-buffered FP16 tiles overlapped across 2 CUDA streams and feeds P100's 2×-rate `cublasGemmEx` (`18.7 TFLOPS` peak), paired with cooperative causal FlashAttention and register-resident chunked GDN updates.
6. **256K Long Context in 16 GB VRAM (Bonsai) & 32K Zero-Offload (Muse Glimmer)**: Head-major group-32 `Q4_0` KV cache (`4.83 GB` @ 256K for Bonsai; `~0.96 GB` @ 32K for Muse Glimmer) + **Quest Page-Level Sparse Attention** (`page_size = 128`, exact element-wise `[k_min, k_max]` upper-bound page selection, CUDA Graph compatible).
7. **Lossless Speculative Decoding (GDN Rollback / EAGLE / Ternary DFlash-2)**:
   - **Bonsai 2.5**: Batch-2/4 `__half2` T-MAC verification with 83 MB async D2D GDN state snapshots (`~0.5 ms` rollback), supporting zero-training Adaptive Prompt Lookup (`--speculative`) and a trainable 47 MB Bottleneck EAGLE MTP head (`--eagle`, `~0.46 ms/draft`) with GPU softmax confidence gating (`--eagle-thresh`).
   - **Muse Glimmer 1.5**: Native 5-layer ternary `DFlash-2` parallel block drafter (`--dflash-draft`) with Dynamic Grouped Convolution, 2-Stage Exact Top-16 selection, and Q8 CandidateSelector Walk, running fully on GPU with zero host-RAM offload.
8. **$O(N \log N)$ Fast BPE Tokenizer & Disk Pre-Pack Cache (`MG_PACK_CACHE`)**: Integer-ID doubly-linked-list + min-heap BPE encoder tokenizes 6.8K–30K prompts in `< 0.1 s` (380×+ faster than naive BPE). Optional `MG_PACK_CACHE` caches pre-packed Muse Glimmer / Loyal Puli weights on disk for faster service restarts.
9. **Column-Major Pos/Neg 16-Entry LUT for `TQ1_G` (`puli_ops.cu`)**: Repacks 58-byte `GGML_TYPE_TQ1_G` (256 weights, 16 sub-group 2-bit gains, 2 block scales) into zero-overhead Column-Major `[K/128, M]` `pos/neg` bitmasks (`w_lo`, `w_hi`, `meta`) and automatically unpermutes `GGML_ROPE_TYPE_NORM → NEOX` rows on `attn_q`/`attn_k` at load time (zero runtime cost), reaching **421.7 GB/s** on MLP projections and **451.6 GB/s** on `Q4_1` LM Head with **0 bytes register spill**.

---

## Requirements & Build

- **GPU**: NVIDIA Tesla P100 (`sm_60`, 16 GB VRAM). Other NVIDIA GPUs can be targeted via `CUDA_ARCH=sm_XX`.
- **CUDA Toolkit**: CUDA 12.x (tested with CUDA 12.6 + driver 580.x; Pascal `sm_60` requires a driver/toolkit supporting `sm_60`)
- **Rust**: 1.80+ (tested with Rust 1.100)
- **OS**: Linux (Ubuntu 24.04 tested)

```bash
# Build release binaries (auto-detects nvcc from CUDA_HOME, PATH, or /usr/local/cuda)
cargo build --release

# Or specify CUDA location / architecture explicitly:
CUDA_HOME=/usr/local/cuda-12.6 CUDA_ARCH=sm_60 cargo build --release

# Run unit tests (with CUDA)
cargo test --lib

# Run CPU-only API / tokenizer / sampling / queue / HTTP+SSE mock tests (no GPU/nvcc required)
cargo test --lib --no-default-features
```

---

## Model Acquisition

This engine auto-detects model architecture from GGUF metadata (`qwen35` / `muse_glimmer` / `muse-glimmer`):

- **Ternary-Bonsai-2.5-27B**: [`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) (use the `PQ2_0` GGUF file, e.g. `Ternary-Bonsai-2.5-27B-Unlock.gguf`)
- **Muse-Glimmer-1.5-30B + DFlash-2**: Pre-quantized `FWHT-512` `PQ2_0` / Hybrid-22-Q4 + STE-QAT GGUF & 3-value DFlash-2 draft weights on Hugging Face: [`Ryma/Muse-Glimmer-1.5-30B-p100-ternary-GGUF`](https://huggingface.co/Ryma/Muse-Glimmer-1.5-30B-p100-ternary-GGUF) (derived from `meta-models/Muse-Glimmer-1.5-30B` & `Muse-Glimmer-1.5-30B-assistant`, Apache 2.0):
  ```bash
  hf download Ryma/Muse-Glimmer-1.5-30B-p100-ternary-GGUF --local-dir ./models/muse-glimmer-p100
  ```
- **Loyal-Puli-1.5-30B (`TQ1_G`, 7.6 GB)**: [`LoyalAI/Loyal-Puli-1.5-30B-GGUF`](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF) (`Loyal-Puli-1.5-30B-TQ1_G.gguf`; can be paired with the ternary `DFlash-2` draft file above for 42–45 tok/s up to 131K context). *Note: Loyal Puli 1.5 weights are governed by Loyal AI's No Anthropic License v1.0 (NAL); `p100-ternary-swar` automatically prints the required attribution banner and attaches `X-Model-Attribution: Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)` to API responses.*

Pass the model path via `--model /path/to/model.gguf` or environment variable `BONSAI_MODEL_PATH`.

---

## Quick Start

### 1. Standalone CLI (`bonsai_cli`)

```bash
# --- Ternary-Bonsai-2.5-27B ---

# Fast short-context generation (T-MAC LUT + CUDA Graph)
./target/release/bonsai_cli \
  --model /path/to/Ternary-Bonsai-2.5-27B-Unlock.gguf \
  --planes 3 --max-ctx 4096 \
  --prompt "Explain why ternary weights fit Tesla P100 well." \
  --max-tokens 128

# With Adaptive Prompt Lookup Speculative Decoding (no extra weights needed)
./target/release/bonsai_cli \
  --model /path/to/Ternary-Bonsai-2.5-27B-Unlock.gguf \
  --planes 3 --max-ctx 4096 --speculative \
  --prompt "Rewrite this specification cleanly..." --max-tokens 128

# Long-context decode sweep (128 .. 256K) with Quest Sparse Attention
./target/release/bonsai_cli \
  --model /path/to/Ternary-Bonsai-2.5-27B-Unlock.gguf \
  --planes 3 --max-ctx 262144 --sparse-budget 16384 --bench-ctx 0

# Chunked prefill benchmark (512 / 2048 / 4096 tokens)
./target/release/bonsai_cli \
  --model /path/to/Ternary-Bonsai-2.5-27B-Unlock.gguf \
  --planes 3 --max-ctx 8192 --bench-prefill 2048

# --- Muse-Glimmer-1.5-30B + Ternary DFlash-2 ---

# High-speed 32K inference with ternary DFlash-2 + Q8 Attention (zero RAM offload)
./target/release/bonsai_cli \
  --model /path/to/Muse-Glimmer-1.5-30B-PQ2_0-fwht512-mlp30q4_22-denseF16-steqat.gguf \
  --dflash-draft /path/to/Muse-Glimmer-1.5-30B-assistant-PQ2_0-fwht512-mlp3-denseF16.gguf \
  --dflash-block 4 --dflash-verify 3 \
  --attn-q8 --max-ctx 32768 \
  --prompt "Write a clean Python function is_prime(n) with docstring." \
  --max-tokens 256

# --- Loyal-Puli-1.5-30B (TQ1_G, 7.6 GB) + Ternary DFlash-2 (up to 131K context!) ---
./target/release/bonsai_cli \
  --model /path/to/Loyal-Puli-1.5-30B-TQ1_G.gguf \
  --dflash-draft /path/to/Muse-Glimmer-1.5-30B-assistant-PQ2_0-fwht512-mlp3-denseF16.gguf \
  --dflash-block 4 --dflash-verify 3 \
  --max-ctx 131072 \
  --prompt "Write a concise Python function is_prime(n) with edge cases handled." \
  --max-tokens 256
```

### 2. OpenAI-Compatible API Server (`ternary-swar-server`)

```bash
# --- Ternary-Bonsai-2.5-27B (32K standard; add --eagle <path> --eagle-thresh 0.50 if trained) ---
./target/release/ternary-swar-server \
  --model /path/to/Ternary-Bonsai-2.5-27B-Unlock.gguf \
  --model-name ternary-bonsai-2.5-27b \
  --host 0.0.0.0 --port 8080 \
  --planes 3 --max-ctx 32768 \
  --speculative \
  --think-mode passthrough \
  --max-queue 8 --queue-timeout 60 --request-timeout 300

# --- Ternary-Bonsai-2.5-27B (128K / 256K long-context with Quest Sparse Attention) ---
./target/release/ternary-swar-server \
  --model /path/to/Ternary-Bonsai-2.5-27B-Unlock.gguf \
  --host 0.0.0.0 --port 8080 \
  --planes 3 --max-ctx 131072 --sparse-budget 16384

# --- Muse-Glimmer-1.5-30B + Ternary DFlash-2 (32K, Zero RAM Offload, ~15.5 GiB VRAM) ---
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

# --- Loyal-Puli-1.5-30B (TQ1_G) + Ternary DFlash-2 (64K–131K, Zero RAM Offload) ---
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

## OpenAI-Compatible API Reference

Compatible with `openai` Python SDK, LiteLLM, CrewAI, Open WebUI, Cursor, Continue, and standard HTTP clients.

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` (and `/`) | Server health, cache stats, queue status, configuration |
| `GET` | `/v1/models` | OpenAI model list |
| `GET` | `/v1/models/<id>` | Single model metadata |
| `POST` | `/v1/chat/completions` | Chat completions (JSON & `stream: true` SSE, UTF-8 safe) |
| `POST` | `/v1/completions` | Legacy text completions (JSON & SSE) |
| `OPTIONS` | `*` | CORS preflight |

### Supported Parameters (`POST /v1/chat/completions`)

- `messages`: `system`, `developer` (normalized to `system`), `user`, `assistant`; supports string and OpenAI content-part arrays.
- `temperature` (`[0.0, 2.0]`, default `0.0`) & `top_p` (`(0.0, 1.0]`, default `1.0`) & optional `seed`:
  - `temperature <= 0.0`: Greedy decoding with full CUDA Graph + Speculative / EAGLE / DFlash-2 acceleration.
  - `temperature > 0.0`: Exact FP32 host-side nucleus sampling over GPU logits (auto-switches to Batch=1 CUDA Graph).
- `max_tokens` / `max_completion_tokens`, `stop` (string or list, leak-free streaming sliding buffer), `stream`, `stream_options.include_usage`.
- `usage`: Always returned in non-streaming responses (`prompt_tokens`, `completion_tokens`, `total_tokens`), and in SSE when `stream_options.include_usage: true`.
- `response_format`: Accepts `text`, `json_object`, and `json_schema` without error (currently unconstrained prompt-guided decoding; invalid types return `400`).

### Thinking & Reasoning Separation (`<think>` and Muse Glimmer `to=self`)

Both Qwen3.5/Bonsai (`<think>...</think>`) and Muse Glimmer (`to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>`) are natively supported in JSON and SSE streaming:

1. **Thinking Generation (`--enable-thinking` / request `enable_thinking`)**:
   - Default `false`:
     - **Bonsai 2.5**: Appends empty `<think>\n\n</think>\n\n` to skip chain-of-thought for minimal latency and 100% multi-turn Prefix KV+GDN cache hits.
     - **Muse Glimmer 1.5**: Uses `Reasoning strength: 8.` and starts directly at `<|start|>assistant to=user<|message|>`.
   - Pass `--enable-thinking` (or `"enable_thinking": true` per request) to enable chain-of-thought (`Reasoning strength: 256.` and `to=self` routing on Muse Glimmer).
2. **Output Filtering (`--think-mode <MODE>` / request `think_mode` or `separate_thinking`)**:
   - `passthrough` *(default)*: Emits raw model output directly inside `content`.
   - `split`: Separates `<think>...</think>` or `to=self<|message|>...<|eom|>` into `reasoning_content` (`delta.reasoning_content` in SSE) and places only the final `to=user` / post-think answer in `content`.
   - `strip`: Removes `<think>...</think>` or `to=self` reasoning blocks server-side and returns only the final answer in `content`.

### Concurrency, Queueing & Error Format

Requests are serialized via a strict **FIFO queue** to protect single-GPU KV / GDN state. Validation, context checks, and queue acquisition occur **before** sending SSE `200 OK` headers, so streaming clients receive proper HTTP error codes in standard OpenAI JSON format (`{"error": {"message", "type", "param", "code"}}`):

| Condition | HTTP Status | `error.type` | `error.code` | Notes |
|---|---|---|---|---|
| Invalid JSON / empty `messages` / out-of-range params | `400 Bad Request` | `invalid_request_error` | `invalid_json` / `invalid_parameter` | Includes `param` |
| Prompt length $\ge$ `--max-ctx` | `400 Bad Request` | `invalid_request_error` | `context_length_exceeded` | Checked before SSE |
| Unknown endpoint or model ID | `404 Not Found` | `invalid_request_error` | `not_found` / `model_not_found` | |
| Waiting queue reaches `--max-queue` (default `8`) | `429 Too Many Requests` | `rate_limit_error` | `server_busy` | `Retry-After: 5` |
| Queue wait exceeds `--queue-timeout` (default `60s`) | `503 Service Unavailable` | `server_error` | `queue_timeout` | `Retry-After: 5` |
| Single inference exceeds `--request-timeout` (default `300s`) | `200 OK` (truncated) | — | — | Stops safely with `finish_reason: "length"` |

### Client Examples

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="sk-local")

# Standard fast call (or enable_thinking + think_mode="split" via extra_body)
resp = client.chat.completions.create(
    model="muse-glimmer-1.5-30b-ternary",  # or "ternary-bonsai-2.5-27b"
    messages=[{"role": "user", "content": "Hello from Tesla P100!"}],
    temperature=0.0,
    max_tokens=128,
    extra_body={"enable_thinking": True, "think_mode": "split"},
)
print("Reasoning:", getattr(resp.choices[0].message, "reasoning_content", None))
print("Answer:", resp.choices[0].message.content)
```

Verify a running server with the bundled OpenAI SDK test suite:

```bash
pip install openai
python tests/test_openai_compat.py --base-url http://127.0.0.1:8080/v1
```

Systemd unit templates are provided at:
- [deploy/ternary-swar-server.service](deploy/ternary-swar-server.service) (Bonsai 2.5 27B)
- [deploy/ternary-swar-server-muse-glimmer.service](deploy/ternary-swar-server-muse-glimmer.service) (Muse Glimmer 1.5 30B + DFlash-2, 32K)
- [deploy/ternary-swar-server-loyal-puli.service](deploy/ternary-swar-server-loyal-puli.service) (Loyal Puli 1.5 30B `TQ1_G` + DFlash-2, 64K / up to 131K)

---

## Training a Custom Bottleneck EAGLE Draft Head (Single P100, Bonsai 2.5)

You can distill a 47 MB Bottleneck EAGLE MTP head directly on a single Tesla P100:

```bash
# 1. Export frozen Hadamard-absorbed FP16 embeddings & LM head (~2s)
./target/release/bonsai_cli --model /path/to/model.gguf --planes 3 \
  --export-eagle-base ./eagle_work

# 2. Collect hidden states from your text corpus (one sample per block separated by blank lines or \n---\n)
./target/release/bonsai_cli --model /path/to/model.gguf --planes 3 \
  --dump-eagle-data ./corpus.txt ./eagle_work/train_data.bin

# 3. Train Bottleneck EAGLE head with PHOTON Cosine Distance recursive loss (PyTorch + CUDA)
python3 scripts/train_eagle.py \
  --base-dir ./eagle_work \
  --data ./eagle_work/train_data.bin \
  --out ./eagle_work/eagle_head.bin \
  --epochs 8 --cos-alpha 0.3
```

Then pass `--eagle ./eagle_work/eagle_head.bin --eagle-thresh 0.50` to `bonsai_cli` or `ternary-swar-server`.

---

## Project Structure

```text
p100-ternary-swar/
├── build.rs                                # nvcc auto-detection & static CUDA kernel build
├── Cargo.toml
├── cuda/
│   ├── include/                            # Common CUDA headers & C FFI declarations
│   └── src/
│       ├── tmac_lut_group128.cu            # 5-trit T-MAC shared-memory LUT GEMV
│       ├── half2_gemv_group128.cu          # P100 native half2 ternary GEMV
│       ├── swar_gemv*.cu                   # Pure INT32 SWAR ternary GEMV kernels
│       ├── qwen35_ops.cu                   # Qwen3.5/Bonsai GDN, FullAttn, Q4_0 KV, Quest Sparse
│       ├── prefill_kernels.cu              # Hybrid chunked prefill + FlashAttention
│       ├── eagle_kernels.cu                # Bottleneck EAGLE MTP kernels
│       ├── muse_glimmer_ops.cu             # Muse Glimmer FWHT-512, Q4/Q8, Sliding/NoPE Attn
│       ├── dflash2_ops.cu                  # Outer-Product v2, Split-KV Verify, DFlash-2 kernels
│       └── puli_ops.cu                     # Loyal Puli 1.5 TQ1_G Column-Major LUT16, Q4_1 & FWHT-512
├── src/
│   ├── gguf.rs                             # Zero-copy GGUF parser & PQ2_0 / T-MAC parallel packer
│   ├── model.rs                            # 64-layer Qwen3.5/Bonsai GPU engine + GDN rollback + EAGLE
│   ├── muse_glimmer.rs                     # 52-layer Muse Glimmer 1.5 engine + DFlash-2 CUDA Graph
│   ├── tokenizer.rs                        # O(N log N) fast byte-level BPE + UTF-8 streaming decode
│   ├── sampling.rs                         # FP32 temperature + top_p nucleus sampler
│   ├── openai_api.rs                       # OpenAI HTTP/SSE handler, <think>/to=self filter, FIFO queue
│   └── bin/
│       ├── ternary_swar_server.rs          # OpenAI-compatible API server (Bonsai + Muse Glimmer)
│       ├── bonsai_cli.rs                   # Standalone CLI, benchmarks & EAGLE data exporter
│       ├── bench_bonsai27b.rs              # Real-weight layer DSE microbenchmark
│       └── bench_gemv.rs                   # GEMV vs cuBLAS microbenchmark
├── scripts/
│   └── train_eagle.py                      # Single-P100 EAGLE draft head distillation script
├── deploy/
│   ├── ternary-swar-server.service
│   ├── ternary-swar-server-muse-glimmer.service
│   └── ternary-swar-server-loyal-puli.service
└── tests/
    ├── correctness.rs                      # CUDA kernel integer/FP32 exactness tests
    └── test_openai_compat.py               # End-to-end OpenAI Python SDK test suite
```

---

## License

Dual-licensed under either:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
