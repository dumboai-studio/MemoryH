<div align="center">

# MemoryH

**SQLite for AI Agent Memory — embedded, MVCC-versioned, and auditable.**

[Node.js SDK](node/README.md) (`@dumbo-ai/memoryh`) · [Python SDK](#2-python-memoryh) (`memoryh`) · Rust Crate (`memoryh`) · Built-in MCP Server (`memoryh-mcp`)

**English** · [简体中文](README.zh-CN.md)

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563eb.svg" alt="License: MIT" height="20" /></a>
  <a href="node/README.md"><img src="https://img.shields.io/badge/Node.js-20%2B-339933.svg" alt="Node.js 20+" height="20" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.12%2B-3776ab.svg" alt="Python 3.12+" height="20" /></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Rust-1.89%2B-ea580c.svg" alt="Rust 1.89+" height="20" /></a>
  <a href="docs/server.md"><img src="https://img.shields.io/badge/MCP-stdio%20%2B%20HTTP-7c3aed.svg" alt="MCP: stdio + HTTP" height="20" /></a>
  <a href="#longmemeval-s"><img src="https://img.shields.io/badge/LongMemEval--S-95.2%25-16a34a.svg" alt="LongMemEval-S: 95.2%" height="20" /></a>
  <a href="#locomo"><img src="https://img.shields.io/badge/LoCoMo-94.81%25-16a34a.svg" alt="LoCoMo: 94.81%" height="20" /></a>
</p>

[Why MemoryH](#why-memoryh) · [Quick Start](#quick-start) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Documentation](#documentation)

</div>

---

## Why MemoryH

Giving AI agents reliable long-term memory usually forces a choice between operating a heavy infrastructure stack (**Postgres + vector DB + graph store**) or falling back to naive RAG that leaks stale facts and floods the context window.

**MemoryH** unifies MVCC-versioned storage, hybrid retrieval, temporal reasoning, and an MCP server into a **single-directory embedded Rust engine** — running in-process or as a lightweight local server with zero external services.

- **Single-directory embedded** — Everything lives in one local directory, with no external database daemon or cluster to deploy or maintain.
- **Native MVCC & full auditability** — `Put`, `Replace`, and `Retract` commit atomically. Active queries never leak superseded facts, while every historical revision remains auditable, with `namespace` and `tags` scoping.
- **High accuracy at low token cost** — Achieves **95.2% (476/500)** on LongMemEval-S (**97.45%** All-Gold Recall@20, ~4.9K avg input tokens) and **94.81% (1,460/1,540)** on LoCoMo with verbatim, provenance-linked evidence.
- **Fast & compact locally** — **0.33 µs** hot reads, **0.28 s / 135 MiB** cold open at 1M rows, and **4× smaller** vector storage with zero Recall@20 loss.
- **Adopt progressively, no Rust toolchain required** — Install prebuilt MCP/Server binaries, the Node.js SDK (`@dumbo-ai/memoryh`), or prebuilt Python wheels (`pip install memoryh`) without compiling Rust, start zero-model in milliseconds, or enable full local semantic recall & reranking (ONNX / Apple Silicon MLX) or any OpenAI-compatible API.

| | Naive Vector RAG | Cloud Memory Stacks | **MemoryH** |
| :--- | :--- | :--- | :--- |
| **Deployment** | Separate vector server | Postgres + vector + graph clusters | **Single embedded directory** + built-in `memoryh-mcp` |
| **Updates & Scoping** | Append duplicates or overwrite | Online LLM rewrites lose verbatim text | **Atomic MVCC** (`Put` / `Replace` / `Retract`) + `namespace` / `tags` |
| **Retrieval Quality** | Pure vectors miss names, IDs & pronouns | Summaries drop fine detail | **Hybrid lexical + vector recall + evidence reranking** |
| **Context Efficiency** | `14K–50K+` tokens of raw sessions | Lossy, unverifiable summaries | **4K-budget verbatim evidence** with turn provenance |

---

## Quick Start

MemoryH can be used in **two ways** sharing the same embedded Rust core and MVCC storage format (one process owns a data directory at a time):

| Mode | Best For | Install Without Rust Compiler |
| :--- | :--- | :--- |
| **1. Server / MCP** (`memoryh-mcp` / `memoryh-server`) | Claude Code, Cursor, Windsurf, Codex, or multi-agent shared HTTP & REST API | Prebuilt binaries via `scripts/install.sh` (macOS arm64, Linux x86_64) |
| **2. Embedded SDK** (in-process `import`) | Integrating directly into Node.js, Python, or Rust applications with zero extra server | Prebuilt macOS/Linux (arm64 & x64) binaries via `@dumbo-ai/memoryh` (npm) and `pip install memoryh` (PyPI) |

---

### Option 1: Run MemoryH Server / MCP (AI Agents)

Install the prebuilt **`memoryh-mcp`** binary (zero models and zero Rust compiler required) and connect it to Claude Code in two commands:

```sh
curl -fsSL https://raw.githubusercontent.com/dumboai-studio/MemoryH/main/scripts/install.sh | bash
claude mcp add memoryh -- memoryh-mcp --dir ~/.memoryh --namespace personal
```

Need full local semantic retrieval and reranking (`MemoryEngine` + REST API on one port)? Install the standalone **`memoryh-server`** archive (when published in [Releases](https://github.com/dumboai-studio/MemoryH/releases)) and fetch pinned local weights once — see the [MemoryH Server guide](docs/server.md) for offline ONNX (`~725 MiB`) and Apple Silicon native MLX (`~2.2 GiB`, macOS 15+) setup:

```sh
curl -fsSL https://raw.githubusercontent.com/dumboai-studio/MemoryH/main/scripts/install.sh | bash -s -- --flavor engine
memoryh-server setup        # or: memoryh-server setup mlx (Apple Silicon, macOS 15+)
memoryh-server --dir ~/.memoryh --namespace personal
```

<details>
<summary>Other clients: Cursor / Windsurf JSON &amp; multi-agent shared HTTP (Codex / Python)</summary>

**Standard `mcpServers` JSON (stdio):**

```json
{
  "mcpServers": {
    "memoryh": {
      "command": "memoryh-mcp",
      "args": ["--dir", "/Users/yourname/.memoryh", "--namespace", "personal"]
    }
  }
}
```

**Share one store across multiple local agents (Streamable HTTP):**

```sh
export MEMORYH_MCP_TOKEN="$(openssl rand -hex 32)"
memoryh-mcp --http 127.0.0.1:8787 --dir ~/.memoryh --namespace personal
```

Connect from [Codex](https://developers.openai.com/codex/mcp/) (or any Streamable HTTP client sending `Authorization: Bearer <token>`):

```toml
[mcp_servers.memoryh]
url = "http://127.0.0.1:8787/mcp"
bearer_token_env_var = "MEMORYH_MCP_TOKEN"
```

Or test from Python with [examples/mcp_agent.py](examples/mcp_agent.py):

```sh
uv run --script examples/mcp_agent.py remember project.memoryh.tests "Run cargo test before committing."
uv run --script examples/mcp_agent.py recall "release checklist" --project memoryh
```

</details>

<details>
<summary>Built-in MCP tools (9)</summary>

| Tool | Purpose | Key Parameters |
| :--- | :--- | :--- |
| `memory_remember` | Create, [check duplicates](docs/server.md#review-a-possible-duplicate), or update a stable key | `key`, `body`, optional `expected_id`, `request_id`, `confirm_distinct` (Engine), metadata |
| `memory_recall` | Compose ranked hits with recent preferences & project context | `query`, optional `project`, `include_preferences`, `max_chars`, filters |
| `memory_put` | Create-only write (fails on active key conflict) | `key`, `body`, optional `id`, `source`, `namespace`, `tags`, session fields |
| `memory_replace` | Atomically supersede a version via MVCC `expected_id` | `key`, `expected_id`, `body`, optional metadata |
| `memory_retract` | Hide a key from active search while preserving audit history | `key`, `expected_id` |
| `memory_search` | BM25 (Store) or hybrid recall + evidence blocks (Engine) | `query`, optional `top_k`, `namespace`, `tags` (+ `question_date`, `as_of_ms`, `hybrid` in Engine) |
| `memory_get` | Read latest version, historical `revision`, or immutable `id` | `key` (+ optional `revision`) or `id` |
| `memory_audit` | Inspect MVCC timeline for a `key`, or overall store status | optional `key`, `include_records` |
| `memory_compact` | Compress cold FP32 vectors or archive retired segments | optional `compact_vectors`, `keep_recent_fp32`, `rotate_active`, `archive_keep_recent` |

</details>

<details>
<summary>Build MCP / Engine from source (requires Rust 1.89+)</summary>

**Keyword-only Store (`memoryh-mcp`):**

```sh
cargo install --git https://github.com/dumboai-studio/MemoryH.git --locked memoryh-server --bin memoryh-mcp
```

**Full semantic `MemoryEngine` mode in MCP:**

```sh
cargo build --release --locked -p memoryh-server --features engine
```

```json
{
  "mcpServers": {
    "memoryh": {
      "command": "/path/to/MemoryH/target/release/memoryh-mcp",
      "args": [
        "--dir", "/Users/yourname/.memoryh/mcp-data",
        "--compact-vectors",
        "--encoder-dir", "/path/to/MemoryH/target/memoryh-models/qwen",
        "--reranker-dir", "/path/to/MemoryH/target/memoryh-models/yuanbao",
        "--ort-lib", "/path/to/MemoryH/target/ort-cpu/build/Release/libonnxruntime.1.32.0.dylib"
      ]
    }
  }
}
```

</details>

> See the [MemoryH Server guide](docs/server.md) *(English)* for standalone archives & local MLX setup, and the [MCP Server Guide](docs/mcp.md) *(zh-CN)* for HTTP transport limits, idempotent retries (`request_id`), automatic tagging, and CLI flags.

---

### Option 2: Embed the SDK Directly (In-Process)

#### 1. Node.js (`@dumbo-ai/memoryh`) — Zero Compiler Required

Prebuilt Node-API native modules for **macOS and Linux (ARM64 & x64)** — no Rust toolchain, Python, or install scripts needed. On Apple Silicon, the npm package also bundles the MLX adapter (see [Node.js SDK & Apple Silicon setup](node/README.md#apple-silicon-setup)):

```sh
npm install @dumbo-ai/memoryh
```

```js
import { MemoryH } from '@dumbo-ai/memoryh'

const db = await MemoryH.open('./demo', { namespace: 'work' })
try {
  await db.remember({ key: 'prefs.editor', body: 'Use vim' })
  console.log(await db.recall({ query: 'editor' }))
} finally {
  await db.close()
}
```

Use `MemoryH.open('./demo', { mode: 'engine' })` with `~/.memoryh/models.toml` to enable in-process semantic retrieval and reranking.

#### 2. Python (`memoryh`)

Requires Python **3.12+**. Install prebuilt `abi3-py312` wheels for macOS and Linux (x86_64 & arm64) from PyPI — no Rust compiler required:

```sh
pip install memoryh
```

```python
from memoryh_store import Store

store = Store("./memoryh-data")
store.apply([
    ("coffee-v1", "prefs.coffee", "2026-06-01", "Iced Americano", None),
    ("coffee-v2", "prefs.coffee", "2026-06-15", "Hot oat-milk latte, no sugar", "coffee-v1"),
])
hits = store.retrieve([("oat-milk latte", None)], top_k=5, method="keywords")
print(hits[0]["body"])  # Hot oat-milk latte, no sugar
store.close()
```

<details>
<summary>Full semantic <code>MemoryEngine</code> in Python (local GPU/CPU, Apple Silicon MLX, or Ollama / vLLM / OpenAI)</summary>

Build with the `engine` feature (Rust **1.89+** and [uv](https://docs.astral.sh/uv/)) and prepare the local 2.42 GiB model stack (or route roles to Ollama / vLLM / OpenAI via env vars — see [Deployment & Routing](docs/deployment-and-routing.md)):

```sh
git clone https://github.com/dumboai-studio/MemoryH.git && cd MemoryH
uv venv --python 3.12 && source .venv/bin/activate
uv pip install "maturin>=1.10,<2"
maturin develop --release --features python,engine,pyo3/extension-module
uv run --script scripts/prepare-ggml.py
```

On Apple Silicon, you can use native MLX with the [same `models.toml` as the server](docs/server.md#use-the-same-models-in-an-sdk). Run `bash scripts/prepare-mlx.sh` in place of the GGML preparation step and open a new or compatible store with `MemoryEngine.from_config("memoryh-demo")`.

For agent workflows, the [embedded SDK](docs/server.md#use-the-same-models-in-an-sdk) provides the same `remember` and `recall` operations as MCP. Rust exposes `memoryh::agent::MemoryService` with the `agent` or `engine` feature. Python exposes `remember`, `recall` and `list_memories` on `MemoryEngine`. No server process is required.

**[Graph Beta](docs/server.md#browse-the-memory-graph)** is off by default. Rust, Python and Node.js engines can opt in to `graph` and `related` for read-only browsing by topic or entity. This leaves search and recall unchanged.

```python
import os
from memoryh_store import MemoryEngine

ort_lib = os.environ.get("ONNX_RUNTIME_LIB", "target/ort-cpu/build/Release/libonnxruntime.1.32.0.dylib")
engine = MemoryEngine("memoryh-demo", "target/memoryh-models/qwen", "target/memoryh-models/yuanbao", ort_lib)

engine.apply([
    ("s1-t1", "sess-1:1", "2026-06-10 Session 1", "User: Keeping dinner low-carb with no late snacks.", None),
    ("s1-t2", "sess-1:2", "2026-06-10 Session 1", "Assistant: Noted your low-carb dinner rule.", None),
])
for block in engine.search_blocks("What dinner rule did I set ten days ago?", k=5, question_date="2026-06-20"):
    print(block["anchor_ids"], block["text"])
engine.close()
```

</details>

#### 3. Rust (`memoryh`)

Requires Rust **1.89+** (Edition 2024):

```toml
[dependencies]
memoryh = { git = "https://github.com/dumboai-studio/MemoryH.git" }
# Full semantic engine: features = ["engine"]
```

```rust
use memoryh::{Memory, Mutation, Options, Query, SearchMethod, SearchOptions, Store};

fn main() -> memoryh::Result<()> {
    let mut store = Store::open("memoryh-data", Options::default())?;

    // Write and atomically supersede: v1 hides from active search while staying auditable
    store.apply(&[Mutation::Put(Memory {
        id: "coffee-v1".into(),
        key: "prefs.coffee".into(),
        source: "2026-06-01".into(),
        body: "Iced Americano, no milk".into(),
        ..Memory::default()
    })])?;
    store.apply(&[Mutation::Replace {
        expected_id: "coffee-v1".into(),
        memory: Memory {
            id: "coffee-v2".into(),
            key: "prefs.coffee".into(),
            source: "2026-06-15".into(),
            body: "Hot oat-milk latte, no sugar".into(),
            ..Memory::default()
        },
    }])?;

    let hits = store.retrieve(
        &[Query { text: "oat-milk latte", embedding: None }],
        &SearchOptions::default(),
        SearchMethod::Keywords,
    )?;
    println!("Current: {}", hits[0].memory.body);
    println!("History: {}", store.get_by_id("coffee-v1")?.unwrap().memory.body);
    Ok(())
}
```

---

## Benchmarks

### Efficiency & Latency

Measured on an **Apple M4 (16 GiB)**:

| Metric | Result | Notes |
| :--- | :--- | :--- |
| **Hot read latency (P50)** | **0.33 µs** (9.5× faster than SQLite) | In-process embedded read |
| **Cold open (1M rows)** | **0.28–0.75 s / 135 MiB RAM** | Instant open without full replay |
| **Vector scan (1M × 1024-dim)** | **28.6 ms** (19.5× faster than FP32) | Pure-Rust SQ8 + SIMD exact scan, **1.05 GB** RAM (vs. 4.10 GB FP32) |
| **Compact vector storage** | **244.9 MiB** (-74.6% vs. FP32) | **492.8 MiB** total across 500 stores (-59.4% vs. 1,213.4 MiB), zero Recall@20 loss |

### LongMemEval-S

All 500 multi-session histories (246,918 turns) are indexed from scratch and retrieved locally on an **Apple M4 (16 GiB)** under the [EverOS evaluation protocol](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/configs/longmemeval.toml).

| System | Retrieval & Delivery Unit | Reader Model | Avg Input Tokens | Overall | Task-Avg |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **MemoryH** | Hybrid recall + window rerank + verbatim `DeliveryBlock` | GPT-5.6 Terra (`xhigh`) | **4,908** | **476/500 (95.2%)** | **96.5%** |
| [EverOS Baseline](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/README.md) | Multi-round recall, up to 20 episodes | Gemini 3.6 Flash | — | 94.0% | — |
| [Official BM25](benchmarks/reports/longmemeval-results.md) | Session BM25, top 5 full sessions | `gpt-4o-2024-08-06` | 14,312 | 366/500 (73.2%) | 75.1% |

<sub>End-to-end scores reflect each system paired with its respective reader model. Task-Avg is the unweighted mean across all six categories.</sub>

| Single-Session User | Preference | Assistant | Knowledge Update | Temporal Reasoning | Multi-Session | Overall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 69/70 (98.6%) | 30/30 (100%) | 55/56 (98.2%) | 76/78 (97.4%) | 126/133 (94.7%) | 120/133 (90.2%) | **476/500 (95.2%)** |

<details>
<summary>Detailed LongMemEval-S retrieval recall, Cleaned split comparison &amp; Yuanbao reranker ablation</summary>

**Retrieval recall.** Scored separately from question answering on the 470 non-abstention questions in the original LongMemEval-S split.

| Retrieval cutoff | All gold sessions found | At least one gold session found |
| :--- | ---: | ---: |
| **Top 5 distinct sessions** | **438/470 (93.19%)** | **462/470 (98.30%)** |
| Top 5 raw turns | 414/470 (88.09%) | 461/470 (98.09%) |
| Top 20 raw turns | 458/470 (97.45%) | 469/470 (99.79%) |

Both cutoffs score the source session IDs of retrieved turns, not exact evidence turns. The distinct-session cutoff scans the same ranked turn list, skipping repeat sessions until it has five distinct IDs, following the [LongMemEval turn-to-session convention](https://github.com/xiaowu0162/LongMemEval/blob/main/src/retrieval/eval_utils.py#L28-L41). This accounts for 24 more all-gold hits than cutting the list at five raw turns, without changing the ranking.

**Session-level recall@5: reported results**

| System | LongMemEval-S release | All gold sessions | Any gold session |
| :--- | :--- | ---: | ---: |
| **MemoryH (local retrieval on M4)** | Cleaned | **93.19%** | **98.30%** |
| [Palace](https://dev.to/icegaming/how-i-measure-coding-agent-memory-retrieval-including-where-it-fails-5dl3) | Cleaned | 90.0% | 98.7% |
| [MemHouse](https://memhouse.org/docs/benchmarks/) | Cleaned | 91.7% | 99.1% |
| [gbrain v0.60.806.0](https://github.com/garrytan/gbrain-evals/blob/main/docs/benchmarks/2026-12-05-readme-refresh-v060806-longmemeval.md#table-3-retrieval--470-q-strict-evidence-recall5) | Cleaned | 94.89% | 99.79% |
| [Grove](https://x-arc.ai/releases/grove/benchmark/grove-longmemeval-xarc.pdf?v=20261022#page=2) | Cleaned | 96.17% | 99.36% |
| [Attemory (9B)](https://github.com/AttemorySystem/attemory/blob/main/benchmarks/LongMemEval.md#benchmark-results) | Cleaned | 96.38% | — |

The Cleaned rows use the same named split and score 470 non-abstention questions, but retrieval setups and hardware are not matched. These are independently reported retrieval scores, not a controlled head-to-head or QA accuracy. “—” means not reported.

**LongMemEval-S Cleaned retrieval and reranker ablation**

We reran local retrieval on an Apple M4 (16 GiB) using the [official Cleaned split](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/blob/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json). The run covered 500 questions; retrieval scores exclude the 30 abstention questions. The full pipeline recovered all gold sessions for **438/470 (93.19%)** and any gold session for **462/470 (98.30%)** among the first five distinct sessions. Its exact evidence-turn All@5 was **348/470 (74.04%)**. No answer generation or grading was run on Cleaned.

The paired replay compared BM25 + vector reciprocal-rank fusion (RRF) with Yuanbao reranking on the **same first-pass candidate pool**, before follow-up retrieval and final selection. Each recall lane took up to 128 vector and 32 BM25 hits. This isolates first-pass ranking; it does not measure the full pipeline with reranking switched off.

| Retrieval metric | Fusion only | + Yuanbao | Difference | Improved / regressed |
| :--- | ---: | ---: | ---: | ---: |
| Distinct sessions, All@5 | 430/470 (91.49%) | 435/470 (92.55%) | +1.06 pp | 6 / 1 |
| Distinct sessions, Any@5 | 461/470 (98.09%) | 462/470 (98.30%) | +0.21 pp | 1 / 0 |
| Top 5 raw turns, all gold source sessions | 372/470 (79.15%) | 390/470 (82.98%) | +3.83 pp | 29 / 11 |
| Top 5 raw turns, all exact evidence turns (`has_answer=true`) | 302/470 (64.26%) | 345/470 (73.40%) | +9.15 pp | 57 / 14 |

Deltas use unrounded counts. Full-pipeline local search took 12.33 s median (22.22 s p95), excluding indexing. In the 491 replays with first-pass timing available, the increment from the fusion checkpoint to the reranked order was 7.10 s median; this is a stage measurement, not end-to-end off/on latency. Replay reproduced the archived Top 20 order on 490/500 questions. Excluding the nine planner fallbacks, distinct-session All@5 was 422 → 427 of 461, and exact evidence-turn All@5 was 293 → 337 of 461.

</details>

### LoCoMo

Evaluated across **1,540 questions** in 10 English conversations (excluding adversarial questions), with each conversation indexed independently on an **Apple M5 Max (128 GiB)**. Following the [Mem0 LoCoMo prompts and scoring rules](https://github.com/mem0ai/memory-benchmarks/blob/4b61c5d31b9c668a12b4f5e78064248a02c82d2b/benchmarks/locomo/run.py) with up to 200 retrieved memories per question, the reader averaged **9,263** input tokens.

| System | Reader | Judge | Correct / Total | Accuracy |
| :--- | :--- | :--- | ---: | ---: |
| **MemoryH** | GPT-5.4 (`medium`) | GPT-5.4 (single pass) | **1,460 / 1,540** | **94.81%** |
| [Zep](https://www.getzep.com/research/memory-benchmarks/) | GPT-5.4 (`medium`) | GPT-5.4 | 1,459 / 1,540 | 94.74% |
| [Mem0 Platform (Top 200)](https://github.com/mem0ai/memory-benchmarks/blob/4b61c5d31b9c668a12b4f5e78064248a02c82d2b/README.md#locomo) | Unspecified in summary | Unspecified in summary | 1,425 / 1,540 | 92.53% |
| [ContextStream](https://www.contextstream.io/benchmarks) | Claude Opus 5.5 | GPT-4o-mini (majority of 3) | 1,474 / 1,540 | 95.71% |

<sub>Percentages are calculated from each project's reported counts. Independent evaluations use different retrieval and grading settings.</sub>

<details>
<summary>LoCoMo category breakdown &amp; MemROI v9 reranking ablation (89.09%)</summary>

**LoCoMo category breakdown**

| Question Type | MemoryH | [Mem0 Per-Question Top 200](https://github.com/mem0ai/memory-benchmarks/blob/4b61c5d31b9c668a12b4f5e78064248a02c82d2b/results/platform/locomo_results.json) |
| :--- | ---: | ---: |
| Single-hop | **811 / 841 (96.43%)** | 776 / 841 (92.27%) |
| Multi-hop | **267 / 282 (94.68%)** | 263 / 282 (93.26%) |
| Temporal | **305 / 321 (95.02%)** | 298 / 321 (92.83%) |
| Open-domain | **77 / 96 (80.21%)** | 73 / 96 (76.04%) |
| **Overall** | **1,460 / 1,540 (94.81%)** | **1,410 / 1,540 (91.56%)** |

<sub>Mem0's per-question file uses GPT-5 as reader and judge (1,410 correct, 129 wrong, 1 error), whereas its published summary reports 1,425 correct.</sub>

**MemROI v9 — MemoryH self-test** · 24 probes, 110 scored fields per run · GPT-6.2 Sol (`low`) for answering and judging

| MemoryH configuration | Literal correct / 110 | Auto-judged correct / 110 | Auto-judged accuracy |
| :--- | ---: | ---: | ---: |
| Keyword-only Store | 68 | 72 | 65.45% |
| BM25 + Qwen embeddings, RRF | 74 | 82 | 74.55% |
| **Same candidate pool + Yuanbao reranking** | **89** | **98** | **89.09%** |

Yuanbao reranking added **16 correct fields (+14.55 percentage points)** over RRF with the same local candidate pool and the same cap of eight records / 4,096 tokens. The Store row is a separate baseline, not an embedding-only ablation. See the [scripts and reproduction notes](benchmarks/suites/memroi/README.md).

**Published MemROI results** · same probe set · `muse-ember-1.1` setup · mean of five runs

| System | Mean literal correct / 110 | Mean auto-judged correct / 110 | Auto-judged accuracy |
| :--- | ---: | ---: | ---: |
| Claude-Mem | 95.4 | 107.0 | 97.27% |
| LangMem | 92.4 | 103.2 | 93.82% |
| Hindsight | 82.2 | 89.6 | 81.45% |
| Mem0 OSS | 61.6 | 68.2 | 62.00% |

Source: [official v9 Season 1 snapshot](https://huggingface.co/datasets/memroi/memroi-benchmark/resolve/v9-season1/leaderboard/leaderboard.csv). Different model, memory configuration, and repeat count: this is context, not a head-to-head ranking. The table uses automated scoring, not the separate manual audit.

</details>

> Detailed kernel microbenchmarks (concurrent group commit, cache tiers, SIMD & GPU latency), run metadata, and reproduction scripts are in [docs/benchmarks.md](docs/benchmarks.md) *(zh-CN)* and the [LongMemEval-S summary](benchmarks/reports/longmemeval-s-20261214.json).

---

## Architecture

```mermaid
flowchart LR
    W["Write / Update / Retract"] --> Core["MVCC Storage"]
    Core --> Recall["Hybrid Recall"]
    Core -.-> Views["Derived Views"]
    Views --> Recall
    Recall --> Rerank["Rerank & Multi-Hop"]
    Rerank --> Delivery["Verbatim Evidence"]
```

- **Versioned Storage** — Embedded MVCC engine storing all state in one local directory with full revision history and crash recovery.
- **Hybrid Recall** — Combines Block-Max BM25 lexical search and pure-Rust SIMD SQ8 exact vector search (no external C++ ANN index) with `namespace`, `tags`, and temporal filtering.
- **Derived Views & Reasoning** — Incrementally builds background summaries and runs evidence reranking and multi-hop follow-ups across sessions.
- **Verbatim Delivery** — Packages token-budgeted original turns with exact provenance instead of lossy rewrites.

> For storage layout, WAL & memory-mapped indexes, SIMD/SQ8 internals, distillation, and concurrency boundaries, see [Architecture & Retrieval](docs/architecture.md) *(zh-CN)*.

---

## Documentation

| Document | Language | Covers |
| :--- | :--- | :--- |
| [MemoryH Server & Local MLX](docs/server.md) | English | Prebuilt standalone archives, `setup` / `setup mlx`, `models.toml`, and REST API |
| [Node.js SDK](node/README.md) | English | Prebuilt Node-API modules, TypeScript API, and Apple Silicon MLX setup |
| [Architecture & Retrieval](docs/architecture.md) | zh-CN | Data model, MVCC WAL, `CompactSq8`, hybrid indexes, distillation, concurrency & upgrades |
| [MCP Server Guide](docs/mcp.md) | zh-CN | Shared HTTP & stdio deployment, protocol limits, idempotent retries, recall & tool reference |
| [Deployment & Routing](docs/deployment-and-routing.md) | zh-CN | Metal / CUDA / ONNX setup, 4-role local/cloud LLM routing, Python callbacks & reindex migration |
| [Benchmarks & Reproduction](docs/benchmarks.md) | zh-CN | LongMemEval-S, LoCoMo, `CompactSq8` comparison, kernel microbenchmarks & repro scripts |
| [Context Consistency](docs/context-consistency.md) | zh-CN | Edit-time context invalidation guarantees, verification invariants & test harness |

---

## Development & License

```sh
cargo test --locked --all-features
python3 -m unittest discover -s tests
```

Maintained by [Dumbo AI Studio](https://github.com/dumboai-studio) (the Node.js SDK is published on npm under the `@dumbo-ai/memoryh` scope). Licensed under the [MIT License](LICENSE). Issues and pull requests are welcome.
