# Benchmark results and comparisons

[Back to MemoryH](../README.md) · [简体中文](benchmark-comparisons.zh-CN.md)

These are previously measured results, not a rerun of the current main branch or every published package. See the [reproduction guide](benchmarks.md) for the specific configurations and archived reports.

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
| [Official BM25](../benchmarks/reports/longmemeval-results.md) | Session BM25, top 5 full sessions | `gpt-4o-2024-08-06` | 14,312 | 366/500 (73.2%) | 75.1% |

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

Yuanbao reranking added **16 correct fields (+14.55 percentage points)** over RRF with the same local candidate pool and the same cap of eight records / 4,096 tokens. The Store row is a separate baseline, not an embedding-only ablation. See the [scripts and reproduction notes](../benchmarks/suites/memroi/README.md).

**Published MemROI results** · same probe set · `muse-ember-1.1` setup · mean of five runs

| System | Mean literal correct / 110 | Mean auto-judged correct / 110 | Auto-judged accuracy |
| :--- | ---: | ---: | ---: |
| Claude-Mem | 95.4 | 107.0 | 97.27% |
| LangMem | 92.4 | 103.2 | 93.82% |
| Hindsight | 82.2 | 89.6 | 81.45% |
| Mem0 OSS | 61.6 | 68.2 | 62.00% |

Source: [official v9 Season 1 snapshot](https://huggingface.co/datasets/memroi/memroi-benchmark/resolve/v9-season1/leaderboard/leaderboard.csv). Different model, memory configuration, and repeat count: this is context, not a head-to-head ranking. The table uses automated scoring, not the separate manual audit.

</details>

> Detailed kernel microbenchmarks (concurrent group commit, cache tiers, SIMD & GPU latency), run metadata, and reproduction scripts are in [docs/benchmarks.md](benchmarks.md) *(zh-CN)* and the [LongMemEval-S summary](../benchmarks/reports/longmemeval-s-20261214.json).
