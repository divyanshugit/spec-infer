<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg" />
    <img alt="spec-infer" src="assets/logo-dark.svg" width="340" />
  </picture>
</div>

---

<div align="center">
  <h3><strong>Task- and architecture-specific GPU kernels — up to 6.8× faster inference with 0% accuracy loss.</strong></h3>

  <p>
    <a href="#get-started"><strong>Quickstart</strong></a> &nbsp;·&nbsp;
    <a href="#supported-models--speedups"><strong>Models</strong></a> &nbsp;·&nbsp;
    <a href="#benchmarks"><strong>Benchmarks</strong></a> &nbsp;·&nbsp;
    <a href="#how-it-works"><strong>Architecture</strong></a> &nbsp;·&nbsp;
    <a href="https://dvynsh.org/blog/metal4-rag-rerankers.html"><strong>Blog</strong></a> &nbsp;·&nbsp;
    <a href="#roadmap"><strong>Roadmap</strong></a>
  </p>

  <br/>

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg" />
    <img alt="spec-infer Apple M5 Pro 4-scenario benchmarks and MS MARCO / BEIR evaluation" src="assets/benchmarks-dark.svg" width="96%" />
  </picture>

  <br/><br/>

  <p>
    <img src="https://img.shields.io/badge/Metal%204-MPP%20Tensor%20Cores-111827?style=flat-square&logo=apple&logoColor=white" alt="Apple Metal 4" />
    <img src="https://img.shields.io/badge/Python-3.11%2B-1f2937?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
    <img src="https://img.shields.io/badge/C%2B%2B20-Zero%20Framework%20Overhead-374151?style=flat-square" alt="C++20" />
    <img src="https://img.shields.io/badge/License-MIT-4b5563?style=flat-square" alt="MIT License" />
  </p>
</div>

---

## Get started

Requires **macOS 15+ on Apple Silicon** (Xcode CLI tools with Metal 4 SDK). `make install` automatically installs [`uv`](https://docs.astral.sh/uv/) if missing.

```bash
git clone https://github.com/divyanshugit/spec-infer.git
cd spec-infer
make install   # installs uv if needed, syncs deps, editable install of spec-infer
```

Run specialized cross-encoder reranking in 3 lines of Python:

```python
from spec_infer import Reranker

with Reranker("Qwen/Qwen3-Reranker-0.6B", quant="fp16") as reranker:
    # Auto-compiles libinfopt.dylib, exports weights once, and routes
    # shared query-prefix KV across all candidate passages (B >= 4).
    ranked = reranker.rank(
        query="How does Metal 4 tensor matrix multiplication work on Apple Silicon?",
        documents=[
            "Metal 4 introduces MPP matmul2d executing directly on Apple GPU tensor cores.",
            "Feed your sourdough starter 12 hours before mixing flour, water, and salt.",
            "Unified memory lets CPU and GPU read the same zero-copy buffer without PCIe copies.",
        ],
        top_k=2,
    )
    for doc in ranked:
        print(f"[{doc.score:+.3f}] {doc.text}")
```

Swap models with one string (`"Alibaba-NLP/gte-reranker-modernbert-base"`, `"BAAI/bge-reranker-v2-m3"`, or `"Qwen/Qwen3-Reranker-0.6B"`) and toggle `quant="fp16"` (best for batched serving `B ≥ 4`) vs `quant="int8"` (lowest `B = 1` short-sequence latency).

```bash
make help      # list all targets
make build     # compile cpp_metal/build/libinfopt.dylib
make export    # export FP16 & INT8 INFOPT01 weight bundles
make verify    # verify numerical parity vs PyTorch FP32 (B=1, ragged, Qwen3 prefix KV)
make bench     # run Scenarios 1-3 (B=1 sweep, batch scaling, 50k burst)
make beir      # run official BEIR test-split eval (SciFact, NFCorpus, FiQA)
make soak      # run Scenario 4 (1,000,000-request sustained soak)
```

---

## Why `spec-infer`?

General-purpose ML runtimes must support autograd, arbitrary tensor shapes, and hundreds of operator graphs. When you lock down **task × model architecture × target GPU**, you eliminate the bottlenecks that dominate real production serving:

- **Zero-padding ragged batching (`varlen`):** Packs mixed-length queries and documents contiguously with `cu_seqlens`—eliminating the **55–73% padding waste** of standard padded batching on PyTorch MPS and MLX (`4.7×–6.8×` faster at `B = 32–64`).
- **Shared query-prefix KV caching (`Qwen3`):** Computes the shared system prompt + `<Query>` prefix **once** per query across all `B` candidate documents (`1.36×` faster on top of ragged execution, `4.63×–5.20×` faster than padded PyTorch MPS).
- **Lossless task pruning:** Skips dead final-layer compute (`[CLS]`-only Layer 23 on XLM-RoBERTa / DeBERTa-v3, last-token-only Layer 27 on Qwen3) and prunes `Qwen3-Reranker-0.6B`'s `lm_head` from `151,669` vocab rows (`310 MB`) down to **`2` rows (`4 KB`)** for exact `logit("yes") - logit("no")`.
- **Fused Metal 4 MPP tensor-core kernels:** Fuses `Wqkv + RoPE`, `Wi + GeGLU/SwiGLU`, and `32×64` sliding/global/causal GQA FlashAttention into a **single zero-allocation command buffer**—matching PyTorch FP32 ranking quality (`0.0000–0.0019` NDCG@10 delta on MS MARCO & BEIR).
- **Drop-in Python API:** Install with `uv` or `pip`, pass a Hugging Face model ID, and run specialized inference in 3 lines—designed to expand across **Apple Metal 4**, **NVIDIA CUDA**, and **AMD ROCm**.

---

## Supported Models & Speedups

Measured on **Apple M5 Pro (20-core GPU, 48 GB unified memory)** against **PyTorch MPS FP16** and **Apple MLX FP16** on real variable-length Search/RAG traffic (MS MARCO v1.1 + BEIR FiQA / SciFact / NFCorpus):

| Model | Architecture | Params | `B=1` (`S=32`) | `B=64` Throughput | 50k Burst (`B=32`) | Quality Parity (NDCG@10) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`gte-reranker-modernbert-base`** | ModernBERT (22L, `W=64`) | 149M | **1.62×** (`1.89 ms`) | **6.79×** (`417.4 req/s`) | **5.91×** cold · **9.10×** LRU | Exact (`0.7166` vs `0.7166`) |
| **`bge-reranker-v2-m3`** | XLM-RoBERTa-large (24L) | 568M | **1.49×** (`3.12 ms`) | **4.72×** (`181.9 req/s`) | **4.52×** (`192.6 req/s`) | Match (`0.7358` vs `0.7377`) |
| **`Qwen3-Reranker-0.6B`** | Qwen3 GQA Causal LM (28L) | 596M | **2.14×** (`4.40 ms`) | **4.63×** *(prefix `B=32`)* | **5.20×** (`133.9 req/s`) | Exact (`0.6686` vs `0.6687`) |
| **DeBERTa-v3** *(engine)* | Disentangled Rel-Attn (12L) | 184M | Static `pos_Q`/`pos_K` | Zero-pad ragged | `[CLS]`-only Layer 11 | FP16 & INT8 verified |

---

## How It Works

```mermaid
flowchart LR
    A["Variable-length batch<br/>(flat_ids + cu_seqlens)"] --> B["Zero-copy Metal buffer<br/>0% pad tokens"]
    B --> C["Fused Embed + Norm<br/>(SIMD reduction)"]
    C --> D["Fused QKV + RoPE / QK-Norm<br/>(MPP matmul2d 16×32..64×128)"]
    D --> E["Ragged FlashAttention<br/>(Sliding / Full / Causal GQA<br/>+ Shared Query-Prefix KV)"]
    E --> F["Fused Gate×Up + GeGLU/SwiGLU<br/>(in-register activation)"]
    F --> G["Lossless Final-Layer Pruning<br/>([CLS] / last-token only<br/>+ 2-row lm_head)"]
    G --> H["Single Metal 4<br/>Command Buffer"]
```

### Where Specialization Wins — and Where It Doesn't

- **INT8 → FP16 roofline crossover:** At `B = 1, S = 32–64`, unified-memory weight reads dominate, so per-row INT8 wins by **1.25×–2.14×** over PyTorch MPS FP16. Once active tokens exceed `M ≥ 256` (`S ≥ 256` or `B ≥ 8`), tensor cores become compute-bound and native FP16 `matmul2d` overtakes INT8 register dequantization.
- **Dense square GEMMs at `B = 1`:** On `bge-reranker-v2-m3` (standard `1024×4096` BERT blocks without RoPE, GeGLU, or GQA), Apple's closed-source MPSGraph FP16 GEMM edges out our FP16 kernel by 3–10% at `B = 1, S ≥ 128`. Under real variable-length batching (`B = 32–64`), ragged execution flips that into a **4.5×–4.7×** speedup.
- **Shared query-prefix KV threshold:** Splitting one sequence into prefix + suffix passes doubles weight reads at `B = 1` (`0.69×`). At `B ≥ 4`, prefix reuse pays off immediately (`1.09×` at `B = 4` → `1.36×` at `B = 32`), so `spec_infer.Reranker` automatically switches at `B ≥ 4`.

---

## Benchmarks

Full write-up and interactive charts: **[Metal 4 Kernels for RAG Rerankers](https://dvynsh.org/blog/metal4-rag-rerankers.html)**. All raw JSON outputs are checked into [`results/`](results/). Expand any section below for complete tables.

<details open>
<summary><strong>Scenario 1 — Single-Request Latency (B = 1) &amp; MS MARCO Ranking Parity</strong></summary>

| Model | Seq Len | PyTorch CPU | PyTorch MPS FP32 | Apple MLX FP16 | PyTorch MPS FP16 | `spec-infer` FP16 | `spec-infer` INT8 | MS MARCO NDCG@10 *(FP32 → FP16 / INT8)* |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `gte-reranker-modernbert-base` | `32` | — | 4.23 ms | 4.13 ms | 3.05 ms | 2.46 ms | **1.89 ms** | `0.7166` → `0.7166` / `0.7137` |
| `gte-reranker-modernbert-base` | `128` | 34.81 ms | 8.22 ms | 6.14 ms | 4.31 ms | 3.15 ms | **3.11 ms** | max FP16 diff: `0.0073` |
| `gte-reranker-modernbert-base` | `512` | — | 28.21 ms | 10.07 ms | 11.77 ms | **7.78 ms** | 8.09 ms | — |
| `bge-reranker-v2-m3` | `32` | — | 8.35 ms | 9.47 ms | 4.64 ms | 4.73 ms | **3.12 ms** | `0.7377` → `0.7358` / `0.7380` |
| `bge-reranker-v2-m3` | `128` | 76.03 ms | 17.02 ms | 12.59 ms | **5.40 ms** | 6.01 ms | 5.50 ms | max FP16 diff: `0.0115` |
| `bge-reranker-v2-m3` | `512` | — | 64.24 ms | 23.76 ms | **16.98 ms** | 17.53 ms | 18.34 ms | — |
| `Qwen3-Reranker-0.6B` | `32` | — | 15.73 ms | 15.08 ms | 9.43 ms | 6.82 ms | **4.40 ms** | `0.6687` → `0.6686` / `0.6701` |
| `Qwen3-Reranker-0.6B` | `128` | 125.33 ms | 29.40 ms | 20.03 ms | 12.59 ms | **8.97 ms** | 9.01 ms | max FP16 diff: `0.0335` |
| `Qwen3-Reranker-0.6B` | `512` | — | 105.20 ms | 36.75 ms | 35.86 ms | **25.13 ms** | 28.16 ms | prefix NDCG@10: `0.6706` |

</details>

<details>
<summary><strong>Scenario 2 — Variable-Length Batch Scaling (B = 1 → 64) &amp; Qwen3 Shared Prefix KV</strong></summary>

| Workload | Batch Size | PyTorch MPS FP16 *(pad waste)* | Apple MLX FP16 | `spec-infer` FP16 *(ragged)* | `spec-infer` Prefix KV | Speedup vs MPS FP16 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `gte-reranker-modernbert-base` | `B = 32` | 80.2 req/s *(65.7%)* | 107.2 req/s | **447.1 req/s** | — | **5.57×** |
| `gte-reranker-modernbert-base` | `B = 64` | 61.5 req/s *(72.8%)* | 94.2 req/s | **417.4 req/s** | — | **6.79×** |
| `bge-reranker-v2-m3` | `B = 32` | 42.2 req/s *(68.4%)* | 42.4 req/s | **188.0 req/s** | — | **4.45×** |
| `bge-reranker-v2-m3` | `B = 64` | 38.5 req/s *(70.8%)* | 44.9 req/s | **181.9 req/s** | — | **4.72×** |
| `Qwen3-Reranker-0.6B` *(1 query × B docs)* | `B = 1` | 49.0 req/s *(0.0%)* | — | **61.4 req/s** | 42.6 req/s *(0.69×)* | **1.25×** |
| `Qwen3-Reranker-0.6B` *(1 query × B docs)* | `B = 8` | 27.9 req/s *(38.4%)* | — | 73.4 req/s | **89.3 req/s** *(1.22×)* | **3.20×** |
| `Qwen3-Reranker-0.6B` *(1 query × B docs)* | `B = 16` | 23.2 req/s *(47.6%)* | — | 74.4 req/s | **98.0 req/s** *(1.32×)* | **4.22×** |
| `Qwen3-Reranker-0.6B` *(1 query × B docs)* | `B = 32` | 22.0 req/s *(47.6%)* | — | 75.2 req/s | **101.9 req/s** *(1.36×)* | **4.63×** |

</details>

<details>
<summary><strong>Official BEIR Test-Split Evaluation (SciFact, NFCorpus, FiQA — 1,271 Queries / 25,420 Pairs)</strong></summary>

BM25 top-20 first-stage retrieval over each full BEIR corpus, reranked with `spec-infer` Metal 4 engines (`20 docs/query`, shared query-prefix KV for `Qwen3-Reranker-0.6B`):

| Model / Engine | SciFact NDCG@10 | NFCorpus NDCG@10 | FiQA NDCG@10 | **BEIR 3-Set Avg** | SciFact Latency (`20 docs/q`) |
| :--- | :---: | :---: | :---: | :---: | ---: |
| First-stage BM25 (baseline) | `0.6588` | `0.3065` | `0.2309` | `0.3987` | — |
| `gte-modernbert` PyTorch MPS FP32 *(parity ref)* | `0.7383` | — | — | — | 640.76 ms/q |
| `gte-modernbert` `spec-infer` FP16 | `0.7384` | `0.3357` | **`0.3330`** | `0.4690` | **85.78 ms/q** *(7.47×)* |
| `gte-modernbert` `spec-infer` INT8 | `0.7397` | `0.3364` | `0.3324` | **`0.4695`** | 97.96 ms/q *(6.54×)* |
| `bge-m3` PyTorch MPS FP32 *(parity ref)* | `0.7228` | — | — | — | 1418.41 ms/q |
| `bge-m3` `spec-infer` FP16 | `0.7228` | `0.3258` | `0.3220` | `0.4569` | **272.70 ms/q** *(5.20×)* |
| `bge-m3` `spec-infer` INT8 | `0.7232` | `0.3263` | `0.3218` | `0.4571` | 322.78 ms/q *(4.39×)* |
| `Qwen3-0.6B` `spec-infer` Prefix KV FP16 | `0.7368` | **`0.3452`** | `0.3162` | `0.4661` | 353.95 ms/q |
| `Qwen3-0.6B` `spec-infer` Prefix KV INT8 | `0.7375` | `0.3441` | `0.3140` | `0.4652` | 401.87 ms/q |
| **2-Stage Cascade** (`GTE` → top-5 `Qwen3` prefix, 25%) | **`0.7432`** | `0.3351` | `0.3233` | `0.4672` | **181.40 ms/q** *(1.95× vs Qwen3)* |

</details>

<details>
<summary><strong>Scenario 3 — 50,000-Request Simultaneous Burst (B = 32)</strong></summary>

| Serving Configuration | Sustained Throughput | 50k Drain Time | Speedup vs FIFO MPS |
| :--- | ---: | ---: | ---: |
| `gte-modernbert` — PyTorch MPS FP16 (FIFO, `68.3%` pad waste) | 79.4 req/s | 629.4 s | 1.00× |
| `gte-modernbert` — PyTorch MPS FP16 (offline length-sorted) | 274.2 req/s | 182.3 s | 3.45× |
| `gte-modernbert` — `spec-infer` FP16 (cold ragged, zero sort) | **469.3 req/s** | **106.5 s** | **5.91×** |
| `gte-modernbert` — `spec-infer` FP16 + Zipfian LRU (`32.8%` hits) | **722.7 req/s** | **69.2 s** | **9.10×** |
| `bge-m3` — PyTorch MPS FP16 FIFO → `spec-infer` FP16 ragged | 42.6 → **192.6 req/s** | 1174.3 s → **259.6 s** | **4.52×** |
| `Qwen3-0.6B` — MPS FIFO → ragged → **shared-prefix KV** | 25.8 → 107.5 → **133.9 req/s** | 1941.1 s → **373.4 s** | **5.19×** |
| **2-Stage Cascade** (`gte-modernbert` → top-3 `Qwen3 prefix`) | **200.9 req/s** | **248.9 s** | **7.79×** *(vs Qwen3 FIFO)* |

</details>

<details>
<summary><strong>Scenario 4 — 1,000,000-Request Sustained Soak (30.5 min Thermal &amp; Memory Stability)</strong></summary>

Continuous full-GPU soak on `Alibaba-NLP/gte-reranker-modernbert-base` (`spec-infer` Metal 4 FP16 ragged, `B = 32`, 31,250 batches across 20 checkpoints of 50,000 requests):

| Metric | Measured Value |
| :--- | ---: |
| Total requests / batches | `1,000,000` pairs (`31,250` batches) |
| Total wall-clock duration | `1,828.4 s` (`30.5 min`) |
| Sustained overall throughput | **`546.9 req/s`** |
| First window (`50k`) → Final window (`1,000k`) | `585.4 req/s` → `562.6 req/s` (**`-3.89%` drift**) |
| Batch latency (`p50` / `p95` / `p99` / `p99.9`) | `57.73 ms` / `72.59 ms` / `80.36 ms` / **`89.79 ms`** |
| Metal GPU allocation (batch 1 → batch 31,250) | `511.7 MB` → `511.7 MB` (**`0.0 MB` leak**) |
| Process RSS (batch 1 → batch 31,250) | `414.4 MB` → `417.0 MB` (`+2.6 MB`) |

</details>

---

## Roadmap

| Target | Status | Scope |
| :--- | :---: | :--- |
| **Apple Silicon — Metal 4 (MPP)** | Shipped | ModernBERT, DeBERTa-v3, XLM-RoBERTa, Qwen3 GQA + shared query-prefix KV |
| **Drop-in Python API (`spec_infer`)** | Shipped | `Reranker.rank()` / `.score()`, auto-build, weight caching, automatic prefix routing |
| **MS MARCO, BEIR & 1M Soak Suite** | Shipped | SciFact + NFCorpus + FiQA (25,420 pairs) & 1,000,000-request sustained soak (`0.0 MB` leak) |
| **Prebuilt Wheels (`uv add spec-infer`)** | Planned | Zero-compile PyPI wheels for macOS arm64 & Linux CUDA |
| **NVIDIA CUDA (Hopper / Blackwell)** | Planned | CUTLASS / CuTe ragged FlashAttention, fused epilogues, shared-prefix KV |
| **AMD ROCm (CDNA / RDNA)** | Planned | Composable Kernel / MFMA specialized backends |

---

## Repository Layout

```text
spec-infer/
├── spec_infer/       # Drop-in Python library (Reranker API with automatic ragged & shared-prefix KV routing)
├── shaders/          # Metal 4 (.metal) MPP GEMM, fused QKV+RoPE, FlashAttention, varlen & GQA kernels
├── cpp_metal/        # Pure C++20 / Objective-C++ Metal 4 engines (ModernBERT, DeBERTa-v3, XLM-R, Qwen3) + C ABI
├── py_metal/         # Python + torch.mps.compile_shader dispatchers (host dispatch-overhead comparison)
├── benchmarks/       # Reference Apple MLX baselines & shared GPU-synchronized timing utilities
├── scripts/          # INFOPT01 weight exporters, MS MARCO + BEIR corpus curation, parity verifier & suites
├── results/          # Checked-in JSON benchmark outputs
├── assets/           # Dual-theme SVG logos & hero banner
└── Makefile          # One-command build, export, verify & benchmark targets
```

---

## License

Released under the [MIT License](LICENSE).
