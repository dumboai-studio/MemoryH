<div align="center">

# MemoryH

**SQLite for AI agent memory. Search what is current, keep what changed.**

An embedded Rust memory engine with versioned records, local retrieval and a built-in MCP server.

[English](README.md) · [简体中文](README.zh-CN.md) · [Node.js SDK](node/README.md) · [Python](#2-python-memoryh) · [Releases](https://github.com/dumboai-studio/MemoryH/releases)

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563eb.svg" alt="License: MIT" height="20" /></a>
  <a href="node/README.md"><img src="https://img.shields.io/badge/Node.js-20%2B-339933.svg" alt="Node.js 20+" height="20" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.12%2B-3776ab.svg" alt="Python 3.12+" height="20" /></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Rust-1.89%2B-ea580c.svg" alt="Rust 1.89+" height="20" /></a>
  <a href="docs/server.md"><img src="https://img.shields.io/badge/MCP-stdio%20%2B%20HTTP-7c3aed.svg" alt="MCP: stdio + HTTP" height="20" /></a>
  <a href="#longmemeval-s"><img src="https://img.shields.io/badge/LongMemEval--S-95.2%25-16a34a.svg" alt="LongMemEval-S: 95.2%" height="20" /></a>
  <a href="#locomo"><img src="https://img.shields.io/badge/LoCoMo-94.81%25-16a34a.svg" alt="LoCoMo: 94.81%" height="20" /></a>
</p>

| LongMemEval-S | LoCoMo | Local hot read | Open 1M rows |
| :---: | :---: | :---: | :---: |
| **95.2%** (476/500) | **94.81%** (1,460/1,540) | **0.33 µs** | **0.28–0.75 s** / 135 MiB |

**97.45%** All-Gold Recall@20 · **4,908** avg. reader tokens on LongMemEval-S · **74.6%** smaller vector storage vs. FP32.

<sub>Historical measured results: local retrieval (M4/M5 Max), cloud answering and grading; storage on M4 16 GiB, physical-memory median. [Evaluation settings and full results](#benchmarks).</sub>

[Why MemoryH](#why-memoryh) · [Quick Start](#quick-start) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Documentation](#documentation)

</div>

## Why MemoryH

An agent remembers that a meeting is on Tuesday. You move it to Thursday. The next search should find Thursday, not two conflicting answers. But you should still be able to check what the agent knew before the change.

MemoryH treats memory as **a record with a history**, not just another text chunk. It gives applications three things:

- **A current view.** Update or retract a fact atomically. Normal search sees the active version; older versions remain readable by ID.
- **Original evidence.** Start with keyword search or add semantic retrieval and reranking. Return relevant original text and its source, within a context budget.
- **A local home.** Keep records and indexes in one directory. Embed the library in an app, or let several agents share one local server. No separate database cluster is required.

## Quick Start

Start without a model or API key. Choose the interface that fits your application. Both modes use the same storage engine; only one process can own a data directory at a time.

### 1. Connect an agent with MCP

The keyword-only [MCP preview](https://github.com/dumboai-studio/MemoryH/releases/tag/v0.1.0-preview.1) has prebuilt macOS arm64 and Linux x86_64 binaries. Install and connect to Claude Code:

```sh
curl -fsSL https://raw.githubusercontent.com/dumboai-studio/MemoryH/main/scripts/install.sh | bash
claude mcp add memoryh -- memoryh-mcp --dir ~/.memoryh --namespace personal
```

Use the installed launcher on your `PATH` (by default `~/.local/bin`). The agent can remember and recall facts, update a version, or inspect history through [the MCP tools](docs/mcp.md#7-工具参考与模式边界).

When building this revision from source, use `memory_apply` to commit up to 128 related changes together. Use `memory_list` to browse active records by namespace and tags without invoking a model. [Batch and pagination examples](docs/server.md#commit-related-changes-together)

For several agents, start one server with an authentication token and connect each client:

```sh
export MEMORYH_MCP_TOKEN="$(openssl rand -hex 32)"
memoryh-mcp --http 127.0.0.1:8787 --dir ~/.memoryh --namespace personal
```

For Codex, Cursor, Windsurf, or Python clients, see [client setup and shared server examples](docs/mcp.md#2-部署方式共享-http-与单客户端-stdio).

### 2. Python (memoryh)

Python 3.12+ · prebuilt macOS/Linux wheels (arm64 and x86_64).

```sh
pip install memoryh
```

```python
from memoryh_store import Store

# Use a fresh directory for this example.
store = Store("./demo")
store.apply([
    ("meeting-v1", "meeting.date", "2026-06-01", "Meeting on Tuesday", None),
    ("meeting-v2", "meeting.date", "2026-06-02", "Meeting on Thursday", "meeting-v1"),
])
hits = store.retrieve([("meeting", None)], top_k=5, method="keywords")
print(hits[0]["body"])             # Meeting on Thursday
print(store.read("meeting-v1")[1]) # Meeting on Tuesday
store.close()
```

The first search returns the current fact. The old ID still retrieves the original version. The PyPI wheel is the model-free Store. For semantic retrieval, build the Python engine with the `engine` feature:

<details>
<summary>Build the Python engine</summary>

```sh
git clone https://github.com/dumboai-studio/MemoryH.git && cd MemoryH
uv venv --python 3.12 && source .venv/bin/activate
uv pip install "maturin>=1.10,<2"
maturin develop --release --features python,engine,pyo3/extension-module
uv run --script scripts/prepare-ggml.py
```

See [model preparation and shared configuration](docs/server.md#use-the-same-models-in-an-sdk) for local inference and [provider routing](docs/deployment-and-routing.md) for external models.

</details>

### 3. Node.js (@dumbo-ai/memoryh)

Node.js 20+ · prebuilt macOS/Linux modules (arm64 and x64).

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

See the [Node.js SDK](node/README.md) for versioned writes, Apple Silicon MLX setup and engine configuration.

### 4. Rust and full semantic retrieval

Rust 1.89+ can embed the [crate directly](Cargo.toml):

```toml
[dependencies]
memoryh = { git = "https://github.com/dumboai-studio/MemoryH.git" }
```

The default Store supports keyword retrieval and versioning without models. The optional `engine` feature adds keyword + vector retrieval, reranking, evidence selection, and configurable local or remote inference. The same model configuration can be used across SDKs and server; changing the embedding space requires reindexing. [Engine build and setup](docs/server.md) · [Rust Store example](docs/rust-store-example.md) · [More examples](examples/) · [Model routing](docs/deployment-and-routing.md).

Standalone Engine archives are not yet published in Releases; the engine can be built from source. Optional query planning and background summaries require a generation provider when enabled. Graph browsing is an opt-in SDK beta, not part of the default Store.

## Benchmarks

### LongMemEval-S

**95.2% (476/500)** end-to-end accuracy on the original split. Retrieval ran locally on an Apple M4 with 16 GiB; GPT-5.6 Terra answered and GPT-4o-mini graded. Average reader input: **4,908 tokens**. On the separate Cleaned retrieval run, the top five distinct sessions found all gold sessions for **438/470 (93.19%)** questions; exact evidence-turn All@5 was **74.04%**.

[Detailed result, retrieval breakdown and published comparisons](docs/benchmark-comparisons.md#longmemeval-s) · [Run record](benchmarks/reports/longmemeval-s-20261214.json)

### LoCoMo

**94.81% (1,460/1,540)** end-to-end accuracy, ten English conversations, excluding adversarial questions. Local retrieval on an M5 Max (128 GiB), with GPT-5.4 for answering and grading. Average reader input: **9,263 tokens**.

[Detailed result and published comparisons](docs/benchmark-comparisons.md#locomo)

### Storage on an M4 (16 GiB)

| Measurement | Result |
| --- | ---: |
| Hot embedded read (median) | 0.33 µs |
| Open a store of one million rows | 0.28–0.75 s; 135 MiB physical-memory median |
| Scan one million 1,024-dimension vectors (SQ8) | 28.6 ms |
| Compact vector storage across 500 evaluation stores | 74.6% smaller than FP32; Recall@20 unchanged |

These are measured runs from the repository's evaluation history, not guarantees for all workloads or a rerun on every release. Answer accuracy includes the specified reader and judge; local retrieval does not mean the whole benchmark was offline. See [full results and comparisons](docs/benchmark-comparisons.md) and [reproduction commands](docs/benchmarks.md).

In a [100,000-record loopback test](benchmarks/reports/agent-workload-20261229.md) on an M4, median page reads fell from 18.87 ms to 0.17 ms and broad keyword searches from 11.93 ms to 0.28 ms with mixed segments. The report includes P95, concurrent requests, batch imports and controls for short reads.

## Architecture

```mermaid
flowchart LR
    W["Remember / Update / Retract"] --> S["Versioned local store"]
    S --> R["Find relevant records"]
    R --> E["Original evidence + source"]
    S -.-> H["Read history by ID"]
```

The store's atomic version commits (MVCC) decide which facts are current. Retrieval and any optional generated summaries are separate from that source of truth. Agent permissions and authorization remain the host application's responsibility.

## Documentation

| Guide | Focus |
| --- | --- |
| [MCP server](docs/mcp.md) | Client setup, shared HTTP, retries, tool reference |
| [Server and models](docs/server.md) | Source setup, ONNX/MLX, SDK model configuration |
| [Node.js SDK](node/README.md) | JavaScript API and integration |
| [Architecture](docs/architecture.md) | Storage, indexes, retrieval, graph and concurrency |
| [Context consistency](docs/context-consistency.md) | Updates, invalidation and verification |
| [Deployment and routing](docs/deployment-and-routing.md) | Local/cloud models and migrations |
| [Benchmark comparisons](docs/benchmark-comparisons.md) | Full tables, category breakdown, MemROI and reranker ablation |
| [Benchmark reproduction](docs/benchmarks.md) | Method, environment, reports and commands |

## Development & License

```sh
cargo test --locked --all-features
python3 -m unittest discover -s tests
```

Maintained by [Dumbo AI Studio](https://github.com/dumboai-studio). Licensed under [MIT](LICENSE).
