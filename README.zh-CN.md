<div align="center">

# MemoryH

**像 SQLite 一样使用 Agent 记忆。查到现在，记住过去。**

以 Rust 实现的嵌入式记忆引擎，支持版本化存储、本地检索和内置 MCP 服务。

[English](README.md) · **简体中文** · [Node.js SDK](node/README.md) · [Python](#2-python-接入memoryh) · [Releases](https://github.com/dumboai-studio/MemoryH/releases)

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563eb.svg" alt="License: MIT" height="20" /></a>
  <a href="node/README.md"><img src="https://img.shields.io/badge/Node.js-20%2B-339933.svg" alt="Node.js 20+" height="20" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.12%2B-3776ab.svg" alt="Python 3.12+" height="20" /></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Rust-1.89%2B-ea580c.svg" alt="Rust 1.89+" height="20" /></a>
  <a href="docs/mcp.md"><img src="https://img.shields.io/badge/MCP-stdio%20%2B%20HTTP-7c3aed.svg" alt="MCP: stdio + HTTP" height="20" /></a>
  <a href="#longmemeval-s"><img src="https://img.shields.io/badge/LongMemEval--S-95.2%25-16a34a.svg" alt="LongMemEval-S: 95.2%" height="20" /></a>
  <a href="#locomo"><img src="https://img.shields.io/badge/LoCoMo-94.81%25-16a34a.svg" alt="LoCoMo: 94.81%" height="20" /></a>
</p>

| LongMemEval-S | LoCoMo | 本地热读 | 百万行冷启动 |
| :---: | :---: | :---: | :---: |
| **95.2%**（476/500） | **94.81%**（1,460/1,540） | **0.33 µs** | **0.28–0.75 s** / 135 MiB |

LongMemEval-S 全部标注会话 Recall@20 **97.45%** · 作答平均 **4,908 tokens** · 向量存储较 FP32 缩减 **74.6%**。

<sub>历史实测：M4/M5 Max 本地检索，云端作答与判分；存储指标实测于 M4 16 GiB，内存为物理内存中位数。[评测口径与完整成绩](#基准评测)。</sub>

[为什么选 MemoryH](#为什么选-memoryh) · [快速开始](#快速开始) · [基准评测](#基准评测) · [系统架构](#系统架构) · [文档导航](#文档导航)

</div>

## 为什么选 MemoryH

Agent 记住会议在周二。你把会议改到周四。下一次搜索应该找到周四，而不是两个相互矛盾的答案。但如果需要回顾，你仍然可以知道 Agent 当时记住的是什么。

MemoryH 把记忆当成**有历史的记录**，而不仅仅是一个文本片段。它提供三个能力：

- **找到现在。** 原子化更正或撤回事实；普通检索只返回当前有效版本，历史版本仍可按 ID 读取。
- **保留依据。** 从关键词检索开始，也可使用语义检索与重排，在上下文预算内交付相关原话及出处。
- **存放在本地。** 数据和索引都在一个目录中，可以嵌入应用，也可以启动一个本地服务供多个 Agent 使用，无需独立数据库集群。

## 快速开始

不需要模型或 API Key 就能开始使用。选择适合应用的接入方式。两种形态使用相同的存储内核，同一数据目录同一时间只能由一个进程持有。

### 1. 使用 MCP 接入 Agent

纯关键词模式的 [MCP 预览版](https://github.com/dumboai-studio/MemoryH/releases/tag/v0.1.0-preview.1) 提供 macOS arm64 和 Linux x86_64 预编译二进制。安装后即可连接 Claude Code：

```sh
curl -fsSL https://raw.githubusercontent.com/dumboai-studio/MemoryH/main/scripts/install.sh | bash
claude mcp add memoryh -- memoryh-mcp --dir ~/.memoryh --namespace personal
```

确保安装目录（默认 `~/.local/bin`）在 `PATH` 中。通过 [MCP 工具](docs/mcp.md#7-工具参考与模式边界)，Agent 可以写入、召回、更正记忆及回顾历史。

从当前版本源码构建后，可用 `memory_apply` 将最多 128 项相关修改一次提交，用 `memory_list` 按命名空间和标签分页浏览原文，浏览时无需调用模型。[批量写入和翻页示例](docs/mcp.md#批量写入和分页浏览)

多个 Agent 需要共享记忆时，可启动一个服务，并为客户端配置认证令牌：

```sh
export MEMORYH_MCP_TOKEN="$(openssl rand -hex 32)"
memoryh-mcp --http 127.0.0.1:8787 --dir ~/.memoryh --namespace personal
```

Codex、Cursor、Windsurf、Python 客户端请参考[接入配置与共享服务示例](docs/mcp.md#2-部署方式共享-http-与单客户端-stdio)。

### 2. Python 接入（memoryh）

Python 3.12+ · macOS/Linux（arm64 和 x86_64）预编译 wheel。

```sh
pip install memoryh
```

```python
from memoryh_store import Store

# 本示例使用新建目录。
store = Store("./demo")
store.apply([
    ("meeting-v1", "meeting.date", "2026-06-01", "会议在周二", None),
    ("meeting-v2", "meeting.date", "2026-06-02", "会议在周四", "meeting-v1"),
])
hits = store.retrieve([("会议", None)], top_k=5, method="keywords")
print(hits[0]["body"])             # 会议在周四
print(store.read("meeting-v1")[1]) # 会议在周二
store.close()
```

第一次检索返回当前事实；通过旧 ID 仍能读取原始版本。PyPI wheel 提供无需模型的 Store；需要语义检索时，可启用 `engine` 特性构建 Python 引擎：

<details>
<summary>构建 Python 语义引擎</summary>

```sh
git clone https://github.com/dumboai-studio/MemoryH.git && cd MemoryH
uv venv --python 3.12 && source .venv/bin/activate
uv pip install "maturin>=1.10,<2"
maturin develop --release --features python,engine,pyo3/extension-module
uv run --script scripts/prepare-ggml.py
```

参阅[模型准备及共享配置](docs/server.md#use-the-same-models-in-an-sdk)和[部署与模型路由](docs/deployment-and-routing.md)。

</details>

### 3. Node.js（@dumbo-ai/memoryh）

Node.js 20+ · macOS/Linux（arm64 和 x64）预编译模块。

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

参阅 [Node.js SDK](node/README.md)，了解版本化写入、Apple Silicon MLX 接入与引擎配置。

### 4. Rust 与完整语义检索

Rust 1.89+ 可以直接嵌入 [crate](Cargo.toml)：

```toml
[dependencies]
memoryh = { git = "https://github.com/dumboai-studio/MemoryH.git" }
```

默认 Store 支持无需模型的关键词检索和版本化存储。可选的 `engine` 特性增加关键词与向量混合检索、重排、证据选择，以及可配置的本地或远程推理。SDK 与服务可使用相同模型配置；切换向量空间时需要重新建索引。[引擎构建和配置](docs/server.md) · [Rust Store 示例](docs/rust-store-example.md) · [更多示例](examples/) · [模型路由](docs/deployment-and-routing.md)。

独立 Engine 发行包尚未发布到 Releases，可以从源码构建。启用可选的查询规划或后台摘要时需要生成模型服务。图谱浏览是需主动开启的 SDK Beta，并非默认 Store 的功能。

## 基准评测

### LongMemEval-S

原版数据集端到端准确率 **95.2%（476/500）**。检索在 Apple M4（16 GiB）本地运行，GPT-5.6 Terra 作答、GPT-4o-mini 判分，作答平均输入 **4,908 tokens**。另一次 Cleaned 数据集纯检索实测：前五个不同会话找齐全部标注会话 **438/470（93.19%）**，严格原句 All@5 为 **74.04%**。

[详细成绩、召回指标与各项目公开对照](docs/benchmark-comparisons.zh-CN.md#longmemeval-s) · [运行记录](benchmarks/reports/longmemeval-s-20261214.json)

### LoCoMo

端到端准确率 **94.81%（1,460/1,540）**，10 组英文对话，排除对抗题。在 M5 Max（128 GiB）本地检索，GPT-5.4 作答并判分，作答平均输入 **9,263 tokens**。

[详细成绩与各项目公开对照](docs/benchmark-comparisons.zh-CN.md#locomo)

### 本地存储效率（M4，16 GiB）

| 指标 | 实测结果 |
| --- | ---: |
| 嵌入式热读（中位数） | 0.33 µs |
| 打开百万行数据 | 0.28–0.75 s；物理内存中位数 135 MiB |
| 扫描百万条 1024 维向量（SQ8） | 28.6 ms |
| 500 个评测库的紧凑向量存储 | 较 FP32 小 74.6%，Recall@20 不变 |

上述为仓库历史评测的实测结果，不是对所有负载的保证，也不代表每个发行版均已重测。问答分数包含指定作答与裁判模型；本地检索不等于整套评测离线完成。完整对照与复现方式见[评测明细](docs/benchmark-comparisons.zh-CN.md)和[评测复现指南](docs/benchmarks.md)。

在 M4 上的[十万条记录回环服务测试](benchmarks/reports/agent-workload-20261229.md)中，混合段分页中位耗时从 18.87 毫秒降至 0.17 毫秒，高频词搜索从 11.93 毫秒降至 0.28 毫秒。报告另列 P95、并发、批量导入和短请求对照。

## 系统架构

```mermaid
flowchart LR
    W["写入 / 更正 / 撤回"] --> S["版本化本地存储"]
    S --> R["找到相关记录"]
    R --> E["原始证据 + 出处"]
    S -.-> H["按 ID 读取历史"]
```

存储内核通过原子版本提交（MVCC）确定哪些事实当前有效；检索和可选的生成式摘要不改变事实来源。Agent 的权限和授权仍由宿主应用负责。

## 文档导航

| 文档 | 内容 |
| --- | --- |
| [MCP 服务](docs/mcp.md) | 客户端、共享 HTTP、重试、工具参考 |
| [服务与模型](docs/server.md) | 源码构建、ONNX/MLX、SDK 模型配置 |
| [Node.js SDK](node/README.md) | JavaScript API 与集成 |
| [系统架构](docs/architecture.md) | 存储、索引、检索、图谱与并发 |
| [上下文一致性](docs/context-consistency.md) | 更新、失效与验证 |
| [部署与路由](docs/deployment-and-routing.md) | 本地/云端模型与迁移 |
| [评测明细](docs/benchmark-comparisons.zh-CN.md) | 完整对比、分类成绩、MemROI 与重排消融 |
| [评测复现指南](docs/benchmarks.md) | 方法、环境、报告与运行命令 |

## 开发与协议

```sh
cargo test --locked --all-features
python3 -m unittest discover -s tests
```

由 [Dumbo AI Studio](https://github.com/dumboai-studio) 维护，采用 [MIT 协议](LICENSE)。
