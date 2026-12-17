# Reproducing the MemROI v9 experiment

This is a **single-run diagnostic**, not a submission to the [MemROI leaderboard](https://huggingface.co/spaces/memroi/memroi-leaderboard). We use its public 12-scenario corpus (24 probes, 110 fields), protocol v9, rubric v3 and corpus v5. The upstream corpus is pinned and rechecked before indexing. No corpus copy, model weights, credentials, or checkpoint/answer traces are included here.

## Results

| MemoryH arm | Literal fields | With semantic adjudication | All fields correct per probe |
|---|---:|---:|---:|
| MCP Store (keyword-only, separate baseline) | 68/110 | 72/110 (65.45%) | 11/24 |
| Engine: BM25 + Qwen embedding (RRF) | 74/110 | 82/110 (74.55%) | 11/24 |
| Engine: same candidate pool + Yuanbao reranking | 89/110 | 98/110 (89.09%) | 17/24 |

- **Reranking: +16 correct fields (+14.55 percentage points).** The two Engine arms used the same local planner, eligible prefix, raw union of first-stage candidates, and reader/judge settings. This is the native first-stage adaptive ranking on the fixed union, not the product's post-hop result. There were zero planner fallbacks. The Store baseline changes more than embeddings, so Store → RRF does not isolate the contribution of embeddings.
- We retained up to eight whole records under the same 4,096-token injection cap and presented retained records in source order. This is a common **cap**, not identical prompt length. Observed median memory injection was 1,956 tokens for RRF and 3,241.5 for reranking (154 and 167 records in total, respectively).
- Apple Silicon Mac mini for local retrieval, with Qwen Q8 embeddings, Qwen3.5-2B Q4_K_M planner and Yuanbao Q8 ranking. GPT-6.2 Sol at low reasoning for hosted answer generation and semantic judging. Both Engine arms completed 24/24 probes and passed bundle audit; 11 semantic-judge calls per arm, zero judge errors. Metered API cost for both Engine arms combined was US$0.433009, including judging but excluding local compute.
- Published [MemROI v9 season 1 snapshot](https://huggingface.co/datasets/memroi/memroi-benchmark/resolve/v9-season1/leaderboard/leaderboard.csv) uses a different answer/judge model configuration and averages five runs. Its field scores (Hindsight 81.45%, Mem0 OSS 62.00%, LangMem 93.82%, Claude-Mem 97.27%) are references, not head-to-head rankings. Raw history is 99.27% in that snapshot. We did not run matched raw history and cannot claim a cost/ROI advantage.

## Setup and local retrieval

From the checkout containing this guide (Apple Silicon macOS; Python 3.12+, Rust, uv, and the native build tools described in [the benchmark guide](../../../docs/benchmarks.md)):

```sh
suite="$PWD/benchmarks/suites/memroi"
scratch="$(mktemp -d)"
engine="$scratch/engine"
memroi="$scratch/memroi"

git worktree add --detach "$engine" b2b65da97d1f619bd5fd6a43f01a7fbb0bf78163
git -C "$engine" apply "$suite/engine-paired.patch"
git clone https://github.com/sl4m3/memroi.git "$memroi"
git -C "$memroi" checkout --detach d3fce3316fcaf32797ab3de65028b2c900969ee7106f9db6cc22484307cc31d4
git -C "$memroi" apply "$suite/memroi-harness.patch"
cp "$suite"/configs/*.json "$memroi/configs/"

(cd "$engine" && uv run --script scripts/prepare-ggml.py --precision q8_0)
python3 "$suite/prepare_models.py" "$engine"
python3 "$suite/precompute.py" --engine "$engine" --memroi "$memroi"
"$suite/score.sh" "$memroi"
```

To smoke-test native retrieval without doing all 24 checkpoints, add `--probes 2` to `precompute.py` and omit the scoring command. With already-prepared assets, you can skip those asset download/build steps: build the patched worker with `cargo build --locked --release --features engine --example locomo_runner` in the detached Engine checkout; pass `--assets-root /path/to/prepared/MemoryH` to `precompute.py` with that repository's standard `target/` asset layout. `--worker` can point to the binary if a custom target directory was used. The published measurement used the subprocess Metal worker and pinned Q8 GGUF weights; a current preparation may build a different runtime (e.g. GGML FFI) or fetch a changed weight, in which case this reproduces the procedure rather than guaranteeing bit-identical output. The original model and runtime fingerprints are in [runtime-sha256.json](runtime-sha256.json). The test run will not use a hosted retrieval endpoint.

The offline scoring step exercises the real corpus, saved contexts and runner via a recording mock. Its output **is not a benchmark accuracy score**. Keep the intermediate `$memroi/out/` private: it includes reproduced benchmark text and model responses. The runner refuses to overwrite previous results, so use a fresh checkout/output or move prior results aside for a repeat.

## Optional: paid answer generation and judging

Set your own Responses-enabled OpenAI API key in the environment variable `MEMROI_OPENAI_API_KEY` (do not put it in JSON or commit it). This requires access to the exact model, incurs charges, and uses the rate configuration recorded for the original experiment rather than fetching current pricing. The two validated configurations each have a US$1.15 benchmark-side cap.

```sh
"$suite/score.sh" "$memroi" --live
```

For the separate lexical baseline, build the MCP Store server and set `MEMROI_MEMORYH_BIN` to its full path. Then use `configs/offline-memoryh-full.json` (mock) or `configs/live-memoryh-sol-complete.json` (paid and requires the same API credential) with the original MemROI runner:

```sh
(cd "$engine" && cargo build --locked --release --features mcp --bin memoryh-mcp)
export MEMROI_MEMORYH_BIN="$engine/target/release/memoryh-mcp"
(cd "$memroi" && python3 tools/run_session_baselines.py --config configs/offline-memoryh-full.json)
```
