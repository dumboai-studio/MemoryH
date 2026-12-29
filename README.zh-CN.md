<div align="center">

# MemoryH

**像 SQLite 一样开箱即用的 AI Agent 嵌入式长记忆引擎 —— 原生 MVCC、可审计。**

[Node.js SDK](node/README.md) (`@dumbo-ai/memoryh`) · [Python SDK](#2-python-接入memoryh) (`memoryh`) · Rust Crate (`memoryh`) · 内置 MCP 服务 (`memoryh-mcp`)

[English](README.md) · **简体中文**

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563eb.svg" alt="License: MIT" height="20" /></a>
  <a href="node/README.md"><img src="https://img.shields.io/badge/Node.js-20%2B-339933.svg" alt="Node.js 20+" height="20" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.12%2B-3776ab.svg" alt="Python 3.12+" height="20" /></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Rust-1.89%2B-ea580c.svg" alt="Rust 1.89+" height="20" /></a>
  <a href="docs/mcp.md"><img src="https://img.shields.io/badge/MCP-stdio%20%2B%20HTTP-7c3aed.svg" alt="MCP: stdio + HTTP" height="20" /></a>
  <a href="#longmemeval-s"><img src="https://img.shields.io/badge/LongMemEval--S-95.2%25-16a34a.svg" alt="LongMemEval-S: 95.2%" height="20" /></a>
  <a href="#locomo"><img src="https://img.shields.io/badge/LoCoMo-94.81%25-16a34a.svg" alt="LoCoMo: 94.81%" height="20" /></a>
</p>

[为什么选 MemoryH](#为什么选-memoryh) · [快速开始](#快速开始) · [基准评测](#基准评测) · [系统架构](#系统架构) · [文档导航](#文档导航)

</div>

---

## 为什么选 MemoryH

为 AI Agent 构建可靠的长期记忆，往往意味着维护一套重型基础设施（**Postgres + 向量库 + 图库**），或退回到朴素 RAG —— 在事实更新后反复泄露过时信息，并不断膨胀上下文窗口。

**MemoryH** 将 MVCC 版本化存储、混合检索、时间推理与 MCP 服务融为一体，打包为一个**单目录嵌入式 Rust 引擎** —— 既可直接嵌在应用进程内，也可作为轻量本地服务启动，零外部服务依赖。

- **单目录嵌入式** —— 所有数据与索引收拢在单个本地目录中，无需部署或运维独立数据库服务。
- **原生 MVCC 与全链路可审计** —— `Put`、`Replace`、`Retract` 原子提交；活跃检索自动隔离已失效版本，所有历史修订均可追溯，并原生支持 `namespace` 与 `tags` 筛选。
- **高精度、低 Token 交付** —— 在 LongMemEval-S 取得 **95.2%（476/500）** 准确率与 **97.45%** All-Gold Recall@20（平均输入约 4.9K tokens），在 LoCoMo 取得 **94.81%（1,460/1,540）** 准确率，完整交付带原句出处的逐字证据。
- **极致本地速度与低占用** —— **0.33 µs** 热读延迟、百万行 **0.28 s / 135 MiB** 冷启动，以及 **4× 压缩**向量存储且 Recall@20 零损失。
- **渐进演进、免装 Rust 编译器** —— 提供预编译 Server / MCP 二进制、四平台 Node.js 原生包（`@dumbo-ai/memoryh`）及 Python 预编译 wheel（`pip install memoryh`）；默认可零模型毫秒级启动，也可按需开启本地语义召回与重排（ONNX / Apple Silicon MLX）或任意 OpenAI 兼容 API。

| | 传统向量 RAG | 重型云端记忆栈 | **MemoryH** |
| :--- | :--- | :--- | :--- |
| **部署形态** | 需维护独立向量服务 | Postgres + 向量库 + 图库多集群 | **单目录嵌入式** + 内置 `memoryh-mcp` |
| **更新与隔离** | 覆盖或重复追加，旧事实易泄露 | 在线 LLM 改写导致原话失真 | **原生原子 MVCC**（`Put` / `Replace` / `Retract`）+ `namespace` / `tags` |
| **召回精度** | 纯向量易漏专名、编号与指代 | 摘要丢失关键细节 | **词法 + 向量混合召回 + 证据重排** |
| **上下文成本** | 整段会话 `14K–50K+` tokens | 不可追溯的归纳摘要 | **4K 预算逐字证据**，附原句与邻轮出处 |

---

## 快速开始

MemoryH 提供**两种核心用法**，底层共享同一套嵌入式 Rust 内核与 MVCC 存储格式（同一数据目录同一时间由单个进程持锁）：

| 使用形态 | 适用场景 | 免 Rust 编译器安装 |
| :--- | :--- | :--- |
| **方式一：启动 Server / MCP**（`memoryh-mcp` / `memoryh-server`） | 接入 Claude Code、Cursor、Windsurf、Codex，或多 Agent 共享 HTTP / REST API | 通过 `scripts/install.sh` 一行安装预编译二进制（macOS arm64、Linux x86_64） |
| **方式二：进程内 `import` SDK** | 直接嵌入 Node.js、Python 或 Rust 应用，无需额外服务进程 | `@dumbo-ai/memoryh`（npm）与 `pip install memoryh`（PyPI）均内置 macOS / Linux（arm64 & x64）预编译二进制，零编译直接用 |

---

### 方式一：启动 MemoryH Server / MCP（AI Agent 接入）

一行命令安装预编译 **`memoryh-mcp`**（免 Rust 编译器、默认零模型开箱即用），再接入 Claude Code：

```sh
curl -fsSL https://raw.githubusercontent.com/dumboai-studio/MemoryH/main/scripts/install.sh | bash
claude mcp add memoryh -- memoryh-mcp --dir ~/.memoryh --namespace personal
```

如需本地全链路语义召回与重排（同一端口同时提供 `/mcp` 和 REST API），在 [Releases](https://github.com/dumboai-studio/MemoryH/releases) 发布 Engine 发行包后可直接安装 **`memoryh-server`** 并一次下载校验过的本地权重（支持 ONNX `~725 MiB` 与 Apple Silicon 原生 MLX `~2.2 GiB`，详见[独立 Server 安装指南](docs/server.md)）：

```sh
curl -fsSL https://raw.githubusercontent.com/dumboai-studio/MemoryH/main/scripts/install.sh | bash -s -- --flavor engine
memoryh-server setup        # 或 Apple Silicon (macOS 15+)：memoryh-server setup mlx
memoryh-server --dir ~/.memoryh --namespace personal
```

<details>
<summary>其他客户端：Cursor / Windsurf JSON 与多 Agent 共享 HTTP（Codex / Python）</summary>

**通用 `mcpServers` JSON（stdio）：**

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

**多个本地 Agent 共享同一份记忆（Streamable HTTP）：**

```sh
export MEMORYH_MCP_TOKEN="$(openssl rand -hex 32)"
memoryh-mcp --http 127.0.0.1:8787 --dir ~/.memoryh --namespace personal
```

在 [Codex](https://developers.openai.com/codex/mcp/) 中配置（其他 Streamable HTTP 客户端发送 `Authorization: Bearer <token>`）：

```toml
[mcp_servers.memoryh]
url = "http://127.0.0.1:8787/mcp"
bearer_token_env_var = "MEMORYH_MCP_TOKEN"
```

或使用内置 [examples/mcp_agent.py](examples/mcp_agent.py) 在 Python 中调用：

```sh
uv run --script examples/mcp_agent.py remember project.memoryh.tests "提交前运行 cargo test。"
uv run --script examples/mcp_agent.py recall "发布前检查" --project memoryh
```

</details>

<details>
<summary>展开查看：内置 MCP 工具（9 个）</summary>

| 工具 | 用途 | 关键参数 |
| :--- | :--- | :--- |
| `memory_remember` | 新增、[跨键去重](docs/mcp.md#跨键去重)或更新记忆 | `key`、`body`，可选 `expected_id`、`request_id`、`confirm_distinct`（Engine）及元数据 |
| `memory_recall` | 组合任务命中、近期偏好与项目背景 | `query`，可选 `project`、`include_preferences`、`max_chars` 及过滤条件 |
| `memory_put` | 仅创建新记忆（活跃键冲突则报错） | `key`、`body`，可选 `id`、`source`、`namespace`、`tags`、会话坐标 |
| `memory_replace` | 通过 MVCC `expected_id` 原子更正并隐藏旧版 | `key`、`expected_id`、`body` 及可选元数据 |
| `memory_retract` | 撤回活跃记忆同时保留审计历史 | `key`、`expected_id` |
| `memory_search` | BM25（Store）或混合召回与证据块（Engine） | `query`，可选 `top_k`、`namespace`、`tags`（Engine 另支持 `question_date`、`as_of_ms`、`hybrid`） |
| `memory_get` | 读取最新版、历史 `revision` 或不可变 `id` | `key`（+ 可选 `revision`）或 `id` |
| `memory_audit` | 查看指定 `key` 的 MVCC 演进时间线或库状态 | 可选 `key`、`include_records` |
| `memory_compact` | 压缩冷段 FP32 向量或归档退役段 | 可选 `compact_vectors`、`keep_recent_fp32`、`rotate_active`、`archive_keep_recent` |

</details>

<details>
<summary>展开查看：从源码编译 MCP / Engine（需要 Rust 1.89+）</summary>

**免模型 Store 版（`memoryh-mcp`）：**

```sh
cargo install --git https://github.com/dumboai-studio/MemoryH.git --locked memoryh-server --bin memoryh-mcp
```

**全链路语义 `MemoryEngine` 模式：**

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

> 关于 HTTP 传输规范、`request_id` 幂等重试、自动标签规则与完整 CLI 参数，请查阅 [MCP 服务指南](docs/mcp.md)；独立包部署与本地 MLX 配置见[独立 Server 安装指南](docs/server.md)。

---

### 方式二：直接 `import` 嵌入式 SDK（进程内运行）

#### 1. Node.js (`@dumbo-ai/memoryh`) —— 免编译直接用

内置 **macOS 与 Linux（ARM64 / x64）** 四个平台的 Node-API 原生模块，无需 Rust 编译器、Python 或构建脚本。Apple Silicon 版本还内置 MLX 适配库（详见 [Node.js SDK 与 Apple Silicon 配置](node/README.md#apple-silicon-setup)）：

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

需要进程内语义召回与重排时，传入 `{ mode: 'engine' }` 并配合 `~/.memoryh/models.toml` 即可。

#### 2. Python 接入（`memoryh`）

需要 Python **3.12+**。直接从 PyPI 安装 macOS / Linux（x86_64 & arm64）跨平台 `abi3-py312` 预编译 wheel，免装 Rust 编译器：

```sh
pip install memoryh
```

```python
from memoryh_store import Store

store = Store("./memoryh-data")
store.apply([
    ("coffee-v1", "prefs.coffee", "2026-06-01", "美式加冰", None),
    ("coffee-v2", "prefs.coffee", "2026-06-15", "热拿铁，无糖燕麦奶", "coffee-v1"),
])
hits = store.retrieve([("拿铁 燕麦奶", None)], top_k=5, method="keywords")
print(hits[0]["body"])  # 热拿铁，无糖燕麦奶
store.close()
```

<details>
<summary>展开查看：Python 全链路语义 <code>MemoryEngine</code>（本地 GPU/CPU、Apple Silicon MLX 或 Ollama / vLLM / OpenAI）</summary>

启用 `engine` 特性编译（需要 Rust **1.89+** 与 [uv](https://docs.astral.sh/uv/)）并准备本地 2.42 GiB 轻量模型（也可通过环境变量将任意角色路由至 Ollama / vLLM / OpenAI，详见[部署与路由](docs/deployment-and-routing.md)）：

```sh
git clone https://github.com/dumboai-studio/MemoryH.git && cd MemoryH
uv venv --python 3.12 && source .venv/bin/activate
uv pip install "maturin>=1.10,<2"
maturin develop --release --features python,engine,pyo3/extension-module
uv run --script scripts/prepare-ggml.py
```

Apple Silicon 可使用原生 MLX，与 Server [共用 `models.toml`](docs/server.md#use-the-same-models-in-an-sdk)。将准备 GGML 的步骤换成 `bash scripts/prepare-mlx.sh`，再用 `MemoryEngine.from_config("memoryh-demo")` 打开新库或使用相同 MLX 向量空间的已有库。

[嵌入式 SDK](docs/server.md#use-the-same-models-in-an-sdk) 和 MCP 共用记忆写入与召回逻辑，无需启动 Server。Rust 启用 `agent` 或 `engine` 特性后可使用 `memoryh::agent::MemoryService`。Python 可直接调用 `MemoryEngine` 的 `remember`、`recall` 和 `list_memories`。

**[记忆图谱 Beta](docs/architecture.md#浏览记忆图谱)** 默认关闭。Rust、Python 和 Node.js 的 Engine 可单独开启 `graph` 和 `related`，按主题或实体浏览原文、查看关联依据。普通搜索和召回保持原有行为。

```python
import os
from memoryh_store import MemoryEngine

ort_lib = os.environ.get("ONNX_RUNTIME_LIB", "target/ort-cpu/build/Release/libonnxruntime.1.32.0.dylib")
engine = MemoryEngine("memoryh-demo", "target/memoryh-models/qwen", "target/memoryh-models/yuanbao", ort_lib)

engine.apply([
    ("s1-t1", "sess-1:1", "2026-06-10 Session 1", "User: 最近控糖，晚餐低碳水、不吃夜宵。", None),
    ("s1-t2", "sess-1:2", "2026-06-10 Session 1", "Assistant: 好的，已记下你的晚餐控糖原则。", None),
])
for block in engine.search_blocks("我十天前定过什么晚餐原则？", k=5, question_date="2026-06-20"):
    print(block["anchor_ids"], block["text"])
engine.close()
```

</details>

#### 3. Rust 接入（`memoryh`）

需要 Rust **1.89+**（Edition 2024）：

```toml
[dependencies]
memoryh = { git = "https://github.com/dumboai-studio/MemoryH.git" }
# 全链路语义引擎: features = ["engine"]
```

```rust
use memoryh::{Memory, Mutation, Options, Query, SearchMethod, SearchOptions, Store};

fn main() -> memoryh::Result<()> {
    let mut store = Store::open("memoryh-data", Options::default())?;

    // 写入并原子更正：旧版本立即从活跃检索隐藏，同时保留完整审计记录
    store.apply(&[Mutation::Put(Memory {
        id: "coffee-v1".into(),
        key: "prefs.coffee".into(),
        source: "2026-06-01".into(),
        body: "美式加冰，不加奶".into(),
        ..Memory::default()
    })])?;
    store.apply(&[Mutation::Replace {
        expected_id: "coffee-v1".into(),
        memory: Memory {
            id: "coffee-v2".into(),
            key: "prefs.coffee".into(),
            source: "2026-06-15".into(),
            body: "热拿铁，无糖燕麦奶".into(),
            ..Memory::default()
        },
    }])?;

    let hits = store.retrieve(
        &[Query { text: "拿铁 燕麦奶", embedding: None }],
        &SearchOptions::default(),
        SearchMethod::Keywords,
    )?;
    println!("当前: {}", hits[0].memory.body);
    println!("历史: {}", store.get_by_id("coffee-v1")?.unwrap().memory.body);
    Ok(())
}
```

---

## 基准评测

### 效率与延迟

在 **Apple M4（16 GiB）** 实测：

| 指标 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| **热读延迟（P50）** | **0.33 µs**（快于 SQLite 9.5×） | 进程内嵌入式直读 |
| **百万行冷启动** | **0.28–0.75 s / 135 MiB** | 无需全量重放即可打开 |
| **百万向量扫描（1024 维）** | **28.6 ms**（较 FP32 提速 19.5×） | 纯 Rust SQ8 + SIMD 精确扫描，常驻内存 **1.05 GB**（对比 FP32 4.10 GB） |
| **紧凑向量存储** | **244.9 MiB**（较 FP32 减少 74.6%） | 500 库总体积 **492.8 MiB**（较 FP32 1,213.4 MiB 减少 59.4%），Recall@20 零损失 |

### LongMemEval-S

全部 500 份隔离多会话历史（共 246,918 轮对话）均在 **Apple M4（16 GiB）** 上从空库建库并本地检索，严格遵循 [EverOS 评测协议](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/configs/longmemeval.toml)。

| 方案 | 检索与交付单元 | 作答模型 | 平均输入 Tokens | Overall | Task-Avg |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **MemoryH** | 双路召回 + 证据窗重排 + 逐字 `DeliveryBlock` | GPT-5.6 Terra (`xhigh`) | **4,908** | **476/500 (95.2%)** | **96.5%** |
| [EverOS 基线](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/README.md) | 多轮检索，最多 20 个归纳 episode | Gemini 3.6 Flash | — | 94.0% | — |
| [官方 BM25](benchmarks/reports/longmemeval-results.md) | 会话级 BM25，Top 5 完整会话 | `gpt-4o-2024-08-06` | 14,312 | 366/500 (73.2%) | 75.1% |

<sub>各系统的端到端成绩对应各自搭配的作答模型；Task-Avg 为六类题型准确率的算术平均值。</sub>

| 单会话用户 | 单会话偏好 | 单会话助手 | 知识更新 | 时间推理 | 多会话综合 | 总分 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 69/70 (98.6%) | 30/30 (100%) | 55/56 (98.2%) | 76/78 (97.4%) | 126/133 (94.7%) | 120/133 (90.2%) | **476/500 (95.2%)** |

<details>
<summary>展开查看：LongMemEval-S 检索召回率、Cleaned 各项目对照与 Yuanbao 重排消融</summary>

**检索召回率。** 与端到端问答分开计分，使用原版 LongMemEval-S 的 470 道非拒答题。

| 检索截断口径 | 找齐全部标注会话 | 命中任一标注会话 |
| :--- | ---: | ---: |
| **前 5 个不同会话** | **438/470（93.19%）** | **462/470（98.30%）** |
| 前 5 条原始发言 | 414/470（88.09%） | 461/470（98.09%） |
| 前 20 条原始发言 | 458/470（97.45%） | 469/470（99.79%） |

两种口径都按发言的来源会话 ID 计分，不检查是否命中标注的具体发言。会话级按 [LongMemEval 官方的发言转会话口径](https://github.com/xiaowu0162/LongMemEval/blob/main/src/retrieval/eval_utils.py#L28-L41)，沿原排序跳过重复会话，直到取到 5 个不同会话。相比截取前 5 条发言，这样多找齐了 24 题，检索排序没有变化。

**会话级 @5：各项目公开结果**

| 系统 | LongMemEval-S 版本 | 找齐全部 | 命中任一 |
| :--- | :--- | ---: | ---: |
| **MemoryH（M4 本地检索）** | Cleaned | **93.19%** | **98.30%** |
| [Palace](https://dev.to/icegaming/how-i-measure-coding-agent-memory-retrieval-including-where-it-fails-5dl3) | Cleaned | 90.0% | 98.7% |
| [MemHouse](https://memhouse.org/docs/benchmarks/) | Cleaned | 91.7% | 99.1% |
| [gbrain v0.60.806.0](https://github.com/garrytan/gbrain-evals/blob/main/docs/benchmarks/2026-12-05-readme-refresh-v060806-longmemeval.md#table-3-retrieval--470-q-strict-evidence-recall5) | Cleaned | 94.89% | 99.79% |
| [Grove](https://x-arc.ai/releases/grove/benchmark/grove-longmemeval-xarc.pdf?v=20261022#page=2) | Cleaned | 96.17% | 99.36% |
| [Attemory (9B)](https://github.com/AttemorySystem/attemory/blob/main/benchmarks/LongMemEval.md#benchmark-results) | Cleaned | 96.38% | — |

Cleaned 各行均使用对应数据集的 470 道非拒答题，但检索配置与硬件并不统一。这些是各项目公布的检索结果，不是同条件横测，也不是问答准确率。「—」表示来源未报告。

**LongMemEval-S Cleaned 检索与重排消融**

在 Apple M4（16 GiB）上使用[官方 Cleaned 数据](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/blob/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json)重新跑了 500 题本地检索，排除 30 道拒答题后计分。完整检索流程在前 5 个不同会话中找齐全部 **438/470（93.19%）**，命中任一 **462/470（98.30%）**；严格原句 All@5 为 **348/470（74.04%）**。本次 Cleaned 只测检索，未做作答或判分。

配对复测在**同一批首轮候选**上比较 BM25＋向量的 RRF 融合排序和加入 Yuanbao 重排后的排序，不含后续追索和最终选取。每路最多取 128 条向量命中、32 条 BM25 命中。这是首轮排名消融，不是关闭重排后再跑完整流程。

| 检索口径 | 仅融合 | 加 Yuanbao | 差值 | 改善 / 退步 |
| :--- | ---: | ---: | ---: | ---: |
| 前 5 个不同会话，找齐全部 | 430/470（91.49%） | 435/470（92.55%） | +1.06 个百分点 | 6 / 1 |
| 前 5 个不同会话，命中任一 | 461/470（98.09%） | 462/470（98.30%） | +0.21 个百分点 | 1 / 0 |
| 前 5 条原始发言，找齐标注来源会话 | 372/470（79.15%） | 390/470（82.98%） | +3.83 个百分点 | 29 / 11 |
| 前 5 条原始发言，找齐标注原句（`has_answer=true`） | 302/470（64.26%） | 345/470（73.40%） | +9.15 个百分点 | 57 / 14 |

差值按未舍入的题数计算。完整本地检索耗时中位数为 12.33 秒（P95 22.22 秒），不含建索引。491 题有首轮阶段计时：融合排序到重排顺序的耗时增量中位数为 7.10 秒，不是端到端开关重排的延迟差。配对复测复现了 490/500 题的归档 Top 20 顺序。排除 9 道查询规划回退题后，会话 All@5 从 422/461 到 427/461，严格原句 All@5 从 293/461 到 337/461。

</details>

### LoCoMo

在 10 组英文对话共 **1,540 题**（排除对抗题）上为每组对话独立建库并在 **Apple M5 Max（128 GiB）** 上评测，沿用 [Mem0 的 LoCoMo 提示词与评分规则](https://github.com/mem0ai/memory-benchmarks/blob/4b61c5d31b9c668a12b4f5e78064248a02c82d2b/benchmarks/locomo/run.py)，每题最多检索 200 条记忆，作答平均输入 **9,263** tokens。

| 系统 | 作答模型 | 裁判模型 | 正确 / 总题数 | 准确率 |
| :--- | :--- | :--- | ---: | ---: |
| **MemoryH** | GPT-5.4（`medium`） | GPT-5.4（单次判分） | **1,460 / 1,540** | **94.81%** |
| [Zep](https://www.getzep.com/research/memory-benchmarks/) | GPT-5.4（`medium`） | GPT-5.4 | 1,459 / 1,540 | 94.74% |
| [Mem0 Platform（Top 200）](https://github.com/mem0ai/memory-benchmarks/blob/4b61c5d31b9c668a12b4f5e78064248a02c82d2b/README.md#locomo) | 汇总未注明 | 汇总未注明 | 1,425 / 1,540 | 92.53% |
| [ContextStream](https://www.contextstream.io/benchmarks) | Claude Opus 5.5 | GPT-4o-mini（三次多数表决） | 1,474 / 1,540 | 95.71% |

<sub>表中准确率按各方公布的正确题数计算并保留两位小数；各项目独立评测，检索配置与判分方式存在差异。</sub>

<details>
<summary>展开查看：LoCoMo 分题型明细与 MemROI v9 重排消融（89.09%）</summary>

**LoCoMo 分题型对比**

| 题型 | MemoryH | [Mem0 逐题记录（Top 200）](https://github.com/mem0ai/memory-benchmarks/blob/4b61c5d31b9c668a12b4f5e78064248a02c82d2b/results/platform/locomo_results.json) |
| :--- | ---: | ---: |
| 单跳 | **811 / 841（96.43%）** | 776 / 841（92.27%） |
| 多跳 | **267 / 282（94.68%）** | 263 / 282（93.26%） |
| 时间推理 | **305 / 321（95.02%）** | 298 / 321（92.83%） |
| 开放域 | **77 / 96（80.21%）** | 73 / 96（76.04%） |
| **合计** | **1,460 / 1,540（94.81%）** | **1,410 / 1,540（91.56%）** |

<sub>Mem0 公开的逐题记录使用 GPT-5 作答与判分（正确 1,410 题、错误 129 题、运行错误 1 题）；其官方汇总公布为 1,425 题正确。</sub>

**MemROI v9 — MemoryH 自测** · 每组 24 题、110 个评分字段 · GPT-6.2 Sol（`low`）作答和判分

| MemoryH 配置 | 字面匹配正确 / 110 | 自动判分正确 / 110 | 自动判分准确率 |
| :--- | ---: | ---: | ---: |
| 纯关键词 Store | 68 | 72 | 65.45% |
| BM25 + Qwen 向量召回，RRF 融合 | 74 | 82 | 74.55% |
| **同一候选池 + Yuanbao 重排** | **89** | **98** | **89.09%** |

两组混合检索共用同一批本地候选，注入上限均为 8 条记录 / 4,096 tokens。相比 RRF，加入重排后净多答对 **16 个字段（+14.55 个百分点）**。Store 是独立基线，不能用来单独衡量向量召回的贡献。[复现脚本与运行说明](benchmarks/suites/memroi/README.md)。

**MemROI 官方榜单参考** · 同一套题 · `muse-ember-1.1` 配置 · 5 次平均

| 系统 | 字面匹配平均正确 / 110 | 自动判分平均正确 / 110 | 自动判分准确率 |
| :--- | ---: | ---: | ---: |
| Claude-Mem | 95.4 | 107.0 | 97.27% |
| LangMem | 92.4 | 103.2 | 93.82% |
| Hindsight | 82.2 | 89.6 | 81.45% |
| Mem0 OSS | 61.6 | 68.2 | 62.00% |

来源：[官方 v9 Season 1 榜单快照](https://huggingface.co/datasets/memroi/memroi-benchmark/resolve/v9-season1/leaderboard/leaderboard.csv)。与 MemoryH 自测的模型、记忆配置和运行次数不同，只作对照，不作同配置排名。表中使用自动判分，不混用人工审计分数。

</details>

> 更详细的内核微基准（并发组提交、缓存分级、SIMD 与 GPU 耗时拆解）、原始报告与复现脚本见 [docs/benchmarks.md](docs/benchmarks.md) 与 [LongMemEval-S 结果汇总](benchmarks/reports/longmemeval-s-20261214.json)。

---

## 系统架构

```mermaid
flowchart LR
    W["写入 / 更正 / 撤回"] --> Core["MVCC 存储"]
    Core --> Recall["混合召回"]
    Core -.-> Views["派生视图"]
    Views --> Recall
    Recall --> Rerank["重排与多跳追索"]
    Rerank --> Delivery["逐字证据交付"]
```

- **版本化存储** —— 单目录嵌入式 MVCC 引擎，支持完整修订历史与崩溃自愈。
- **混合召回** —— 融合 Block-Max BM25 词法检索与纯 Rust SIMD SQ8 精确向量扫描（无需外部 C++ ANN 索引），原生支持 `namespace`、`tags` 与时间范围过滤。
- **派生视图与推理** —— 后台增量提炼结构化摘要，在跨会话复杂提问时执行证据重排与多跳追索。
- **逐字交付** —— 在上下文预算内组装带原句出处的原始对话证据，避免有损改写。

> 关于底层文件格式、WAL 与内存映射索引、SIMD / SQ8 实现、蒸馏机制与并发边界，详见[架构与检索原理](docs/architecture.md)。

---

## 文档导航

| 文档 | 语言 | 内容 |
| :--- | :--- | :--- |
| [独立 Server 与本地 MLX 指南](docs/server.md) | English | 预编译发行包、`setup` / `setup mlx`、`models.toml` 与 REST API |
| [Node.js SDK 文档](node/README.md) | English | 预编译 Node-API 模块、TypeScript API 与 Apple Silicon MLX 配置 |
| [架构与检索原理](docs/architecture.md) | 简体中文 | 数据模型、MVCC WAL、`CompactSq8`、混合索引、蒸馏、并发模型与升级说明 |
| [MCP 服务指南](docs/mcp.md) | 简体中文 | 共享 HTTP 与 stdio 部署、协议边界、幂等重试、召回策略与工具参考 |
| [部署与四角色路由](docs/deployment-and-routing.md) | 简体中文 | Metal / CUDA / ONNX 构建、Ollama / vLLM / 云端路由、Python 回调与重编码迁移 |
| [基准评测与复现指南](docs/benchmarks.md) | 简体中文 | LongMemEval-S、LoCoMo、`CompactSq8` 对照、内核微基准与复现脚本 |
| [前文一致性验收](docs/context-consistency.md) | 简体中文 | 编辑前文时的检索一致性保障、验证不变量与测试入口 |

---

## 开发与协议

```sh
cargo test --locked --all-features
python3 -m unittest discover -s tests
```

由 [Dumbo AI Studio](https://github.com/dumboai-studio) 维护（Node.js SDK 在 npm 上以 `@dumbo-ai/memoryh` 作用域发布）。基于 [MIT License](LICENSE) 开源，欢迎提交 Issue 与 PR。
