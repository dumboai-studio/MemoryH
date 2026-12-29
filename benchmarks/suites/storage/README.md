# Store and agent workloads

These scripts compare local release builds. The HTTP tests run on the loopback interface with a fresh bearer token and temporary data directories. Use Python 3.12 or newer on macOS or Linux. Run without `-O` to keep response checks enabled.

## Build the two versions

Start at the repository root. Set `BENCH_DIR` to a new scratch directory on the test volume. Keep baseline and candidate build outputs separate. The baseline for the December 29 run was `9f82b16`. Its Rust, Node.js and Python code is identical to `78c1891`, the initial checkout.

```sh
mkdir -p "${BENCH_DIR:?set BENCH_DIR to a fresh scratch directory}/before" "$BENCH_DIR/tmp"
mkdir "$BENCH_DIR/results"
export TMPDIR="$BENCH_DIR/tmp"
git archive 9f82b16 Cargo.toml Cargo.lock pyproject.toml src server node examples tests scripts benchmarks/fixtures README.md LICENSE |
  tar -xf - -C "$BENCH_DIR/before"
cargo build --manifest-path "$BENCH_DIR/before/Cargo.toml" --locked --release \
  --target-dir "$BENCH_DIR/old" -p memoryh-server
cargo build --locked --release --target-dir "$BENCH_DIR/new" -p memoryh-server
```

For the seed step install the same `memoryh_store` Python extension for both HTTP tests. One option is to use a clean Python virtual environment with Maturin and run `maturin develop --release --locked` in the baseline checkout. Use the same compiler, build flags, machine and disk throughout.

## Loopback service

```sh
tools=benchmarks/suites/storage
out="$BENCH_DIR/results"
for layout in mixed tail sealed; do
  for step in old1 new1 new2 old2 new3 old3 old4 new4; do
    case "$step" in
      old*) binary="$BENCH_DIR/old/release/memoryh-mcp"; batch="" ;;
      new*) binary="$BENCH_DIR/new/release/memoryh-mcp"; batch="--batch" ;;
    esac
    python "$tools/agent_workload.py" "$binary" --layout "$layout" $batch \
      > "$out/$layout-$step.json" || break 2
  done
  python "$tools/compare_agent_workload.py" --require 10 \
    --baseline "$out/$layout-old"?.json --candidate "$out/$layout-new"?.json
done
```

The loop alternates which build runs first and retains all four runs of each build for each layout. Use a new results directory each time. The comparison pools raw samples. It rejects different response digests, sample sizes, layouts, inconsistent binaries within a group, or incomplete bursts. The optional gate checks the median of page reads, broad searches, MCP recalls and 50-record import times, the number of calls per import and the count of correct responses within one second. P95, tag searches, small namespaces, single-key reads and rare terms are reported separately.

* The default input has 100,000 synthetic notes. Three quarters belong to the requested team. They have seven topics, 29 sprint tags and distinct ticket numbers. Mixed mode seals at 50% and 75%, tail leaves all data active, and sealed rotates at the end.
* Each operation has one separately recorded warm-up and 50 timed samples including JSON and loopback transport. Page cursors, recall tickets, tag filters and point reads vary. The broad two-word search repeats. Each of five bursts uses 192 preconnected sockets. No request is retried. Successful replies must contain the expected ordered keys. The timed window starts before the first write. Five extra rows in a new namespace exercise a small first page after the main reads.
* An import creates 50 identical logical records on each side. The baseline uses 50 separate durable requests. With `--batch` all 50 share one revision. Only the revision is removed for receipt comparison. The script reopens the store and checks the final 50 keys, IDs and bodies. Use this comparison for workflows that allow an atomic group. It does not measure a speedup for 50 independent durability boundaries.

## Keyword replay

Use the local LongMemEval-S Cleaned JSON as `$CORPUS` and two Python environments with the matching extensions as `$OLD_PY` and `$NEW_PY`. The seed step writes a private plan containing questions. Keep this plan, the corpus and the generated database out of shared results.

```sh
replay=benchmarks/suites/storage/lexical_replay.py
"$OLD_PY" "$replay" "$CORPUS" seed --path "$BENCH_DIR/pooled" \
  --plan "$BENCH_DIR/questions.json" > "$out/seed.json"
"$OLD_PY" "$replay" "$BENCH_DIR/questions.json" pooled --passes 2 \
  --path "$BENCH_DIR/pooled" > "$out/old-pooled.json"
"$NEW_PY" "$replay" "$BENCH_DIR/questions.json" pooled --passes 2 \
  --path "$BENCH_DIR/pooled" --expect "$out/old-pooled.json" > "$out/new-pooled.json"
"$OLD_PY" "$replay" "$CORPUS" individual > "$out/old-individual.json"
"$NEW_PY" "$replay" "$CORPUS" individual --expect "$out/old-individual.json" > "$out/new-individual.json"
```

Each query includes retrieving the top 20 original records through Python. Checks cover order and all returned fields. The pooled stress test mixes the first 100,000 turns into one directory and queries it with all questions. The individual control rebuilds a separate store for each history. Neither test runs a reader or judge. They measure latency and equivalence to the baseline, without producing a LongMemEval score.

## Local model control

Build each server with `--features engine` in separate target directories. Use the existing Qwen3 INT8 and mMiniLM ONNX assets, and the same CPU runtime for both builds.

```sh
python benchmarks/suites/storage/engine_scope.py "$ENGINE_BINARY" \
  --encoder "$ENCODER_DIR" --reranker "$RERANKER_DIR" --runtime "$ONNX_RUNTIME_LIB"
```

The test writes two records and measures an unseen namespace and a populated one separately. Each uses 20 questions after one warm-up, four inference threads, no planner and no background summaries. Check the returned digests across builds before comparing times.

For the Python binding tests, set `MEMORYH_TEST_ONNX_DIR` to the parent of the `qwen` and `reranker` folders and `ONNX_RUNTIME_LIB` to the runtime library. Callback tests can use `MEMORYH_TEST_TOKENIZERS_DIR` with `qwen/tokenizer.json` and `yuanbao/tokenizer.json`. Set `MEMORYH_TEST_GGML_DIR` only for a complete native installation.
