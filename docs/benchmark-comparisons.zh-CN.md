# 评测结果与公开对照

[返回 MemoryH](../README.zh-CN.md) · [English](benchmark-comparisons.md)

以下为历史实测与公开对照，不代表当前主干或所有发行包均已重测。各次运行的配置、原始记录与复现方式见[评测复现指南](benchmarks.md)。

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
| [官方 BM25](../benchmarks/reports/longmemeval-results.md) | 会话级 BM25，Top 5 完整会话 | `gpt-4o-2024-08-06` | 14,312 | 366/500 (73.2%) | 75.1% |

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

两组混合检索共用同一批本地候选，注入上限均为 8 条记录 / 4,096 tokens。相比 RRF，加入重排后净多答对 **16 个字段（+14.55 个百分点）**。Store 是独立基线，不能用来单独衡量向量召回的贡献。[复现脚本与运行说明](../benchmarks/suites/memroi/README.md)。

**MemROI 官方榜单参考** · 同一套题 · `muse-ember-1.1` 配置 · 5 次平均

| 系统 | 字面匹配平均正确 / 110 | 自动判分平均正确 / 110 | 自动判分准确率 |
| :--- | ---: | ---: | ---: |
| Claude-Mem | 95.4 | 107.0 | 97.27% |
| LangMem | 92.4 | 103.2 | 93.82% |
| Hindsight | 82.2 | 89.6 | 81.45% |
| Mem0 OSS | 61.6 | 68.2 | 62.00% |

来源：[官方 v9 Season 1 榜单快照](https://huggingface.co/datasets/memroi/memroi-benchmark/resolve/v9-season1/leaderboard/leaderboard.csv)。与 MemoryH 自测的模型、记忆配置和运行次数不同，只作对照，不作同配置排名。表中使用自动判分，不混用人工审计分数。

</details>

> 更详细的内核微基准（并发组提交、缓存分级、SIMD 与 GPU 耗时拆解）、原始报告与复现脚本见 [docs/benchmarks.md](benchmarks.md) 与 [LongMemEval-S 结果汇总](../benchmarks/reports/longmemeval-s-20261214.json)。
