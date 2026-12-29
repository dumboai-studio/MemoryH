# MemoryH Server

Extract the Engine archive for your platform. Run these commands in the extracted directory.

```sh
./memoryh-server setup
export MEMORYH_MCP_TOKEN="$(openssl rand -hex 32)"
./memoryh-server --http 127.0.0.1:8787 --dir "$HOME/.memoryh" --namespace demo
```

The `memoryh-server-…` archive contains the Engine binary, ONNX Runtime,
a model installer and third-party notices. The smaller `memoryh-mcp-…` archive
runs the same HTTP API in keyword-only Store mode. Both support stdio MCP when
started without `--http`. Only one process can own a data directory.

## Local inference

`setup` uses Bash, curl and shasum to download and verify the pinned Qwen3
Embedding 0.6B and multilingual MiniLM reranker (about 725 MiB). Once prepared,
the default Engine works offline without a compiler, Python or an API key.
Set `MEMORYH_MODEL_DIR` before setup and startup to change the default
`~/.cache/memoryh/models` location. You can also copy that directory to an
offline machine. Keep models separate from the data directory.

The launcher passes options through to `memoryh-mcp`. You can supply
`--encoder-dir` and `--reranker-dir` for prepared Qwen and MiniLM or Yuanbao
models. Existing embedding and reranking provider settings still apply.
Without an explicit generation endpoint the launcher sets
`MEMORYH_QUERY_PLANNING=0` to search and rerank the original question directly.
Set `MEMORYH_SPLITTER_ADDR` or a planning provider to enable query planning.
Background generation is off by default in the archive. With a generation
service configured, set `MEMORYH_DERIVED_VIEWS=1` to enable it.

Use a new directory or reopen a compatible Engine store with its original
embedding model and storage settings. Changing the embedding space requires
reindexing. Store mode opens model-bound data read-only.

## Choose models locally

The server and SDK `from_config` entry points read `~/.memoryh/models.toml`
independently of the data directory. An explicit path (`--config FILE` on the
server) takes precedence over `MEMORYH_CONFIG`, then the default file.
If no file is specified and the default file is absent, existing settings
continue to apply. An invalid file or a missing explicit path stops startup.

On Apple Silicon with macOS 15 or later, run `./memoryh-server setup mlx`.
It installs the native MLX runtime and Metal kernels for the host OS in
`mlx-native` under the model root, and verifies the original BF16 weights
(about 2.2 GiB). The release needs no Python, uv or compiler. Repeat setup
when upgrading the server or moving to a new macOS generation. Existing
verified weights are reused. Save the following in `~/.memoryh/models.toml`
(create `~/.memoryh` if needed).

```toml
[embedding]
backend = "mlx"
model = "Qwen/Qwen3-Embedding-0.6B"

[rerank]
backend = "mlx"
model = "Yuanbao-Search/Yuanbao-Reranker-0.6B"
```

```sh
export MEMORYH_MCP_TOKEN="$(openssl rand -hex 32)"
./memoryh-server --dir "$HOME/.memoryh-mlx" --http 127.0.0.1:8787
```

Both roles run offline in the Engine process. Setup extracts only native
libraries and Metal kernels from the checksum-pinned MLX Metal archive.
If upgrading from the Python backend, run setup once before starting the
new binary. The previous virtual environment can remain in place.

From a source checkout, `bash scripts/prepare-mlx.sh` also builds the adapter
with the Xcode command line tools. To load a custom build, set
`MEMORYH_MLX_LIB` to the adapter dylib alongside its native runtime.
When using the raw Engine binary, set `MEMORYH_QUERY_PLANNING=0` and
`MEMORYH_DERIVED_VIEWS=0` for a standalone installation.

- `mlx` supports the two models above in their respective roles.
- `onnx` supports the same model IDs with prepared ONNX weights. For MiniLM,
  use `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` in `[rerank]`.
  `./memoryh-server setup` installs the default ONNX pair (Qwen and MiniLM).
- `http` requires `base_url` and `model`. Use the standard Qwen embedding ID
  for the FP16 space. For other embedding spaces, omit the embedding section
  and use the existing HTTP environment settings. Reranking accepts
  `dialect = "vllm_completions"` (default), `"sglang"` or `"rerank_score"`.
  Keep credentials in `MEMORYH_EMBED_API_KEY` and `MEMORYH_RERANK_API_KEY`.

For example, keep the MLX embedding section and replace the reranker with
a service returning binary relevance probabilities.

```toml
[rerank]
backend = "http"
model = "my-reranker"
base_url = "http://127.0.0.1:8080/v1"
dialect = "rerank_score"
```

An omitted role keeps its environment settings and local defaults. Avoid
setting two backends for the same role. Each section can set `dir` relative
to the TOML file. Defaults under the model root are `qwen`, `yuanbao` and
`reranker` (MiniLM). Command-line directory flags take precedence.

The MLX encoder uses the embedding space
`qwen3-embedding-0.6b-mlx-bf16-standalone-v1`. Existing stores with this
binding can reuse their vectors. Changing only the reranker leaves them
intact. When moving from a different embedding space (including ONNX INT8
or GGML Q8), re-encode the original records into a new directory before
switching. The Engine rejects incompatible bindings on open.

## Use the same models in an SDK

Build with the `engine` feature. The Rust SDK owns the configuration loader.
The server, Python extension and [Node.js SDK](../node/README.md) use it directly.
Embedded callers do not need a running server. These examples select a file
explicitly. Omit the config path for automatic selection.

```rust
use memoryh::{Options, agent::MemoryService, engine::{EngineModels, MemoryEngine}};
use std::path::Path;

let models = EngineModels::from_config(Some(Path::new("models.toml")), 4)?;
let engine = MemoryEngine::open("data", Options::default(), models)?;
let memory = MemoryService::from_engine(engine)?;
let saved = memory.remember("prefs.editor", "Use vim")?;
let context = memory.recall("Which editor?")?;
```

```python
from memoryh_store import MemoryEngine

engine = MemoryEngine.from_config("data", "models.toml")
try:
    saved = engine.remember("prefs.editor", "Use vim", request_id="save-1")
    context = engine.recall("Which editor?", top_k=3, max_chars=500)
    page = engine.list_memories(limit=10)
finally:
    engine.close()
```

```js
import { MemoryH } from '@dumbo-ai/memoryh'

const db = await MemoryH.open('data', { mode: 'engine', config: 'models.toml' })
try {
  await db.remember({ key: 'prefs.editor', body: 'Use vim', request_id: 'save-1' })
  const context = await db.recall({ query: 'Which editor?', top_k: 3, max_chars: 500 })
  const page = await db.listMemories({ limit: 10 })
} finally {
  await db.close()
}
```

The SDK and server share the [remember and recall rules](mcp.md), including
version guards, request receipts, preference and project tags, and excerpt
budgets. Python accepts the same keyword options as the corresponding MCP
tools. In Rust, use `MemoryService::execute(Operation::Remember, &args)` or
`Operation::Recall` with a `serde_json::Map<String, Value>` for additional
options. To use keyword retrieval without inference, enable just the `agent`
feature and pass an open `Store` to `MemoryService::from_store`.

Open a directory once. Close the SDK before starting a server on the same
directory or vice versa. The same `request_id` and identical arguments can
be replayed across these entry points. Give each distinct write a new ID.
Check `active` on replay, since the saved version may have been superseded.

On Apple Silicon, prepare the [MLX models](#choose-models-locally) once.
Python runs inference in the extension process without `mlx`, `mlx-lm`
or a worker process. For standalone use set `MEMORYH_QUERY_PLANNING=0` and
`MEMORYH_DERIVED_VIEWS=0` when no generation service is configured.
For ONNX roles, set `ONNX_RUNTIME_LIB` to the ONNX Runtime library.

Without a config file or model directories, opening an engine reports an
error. The server and Node.js SDK can still open in store mode. Existing `EngineModels::load`
and Python `MemoryEngine(..., callbacks=...)` calls keep their original
selection rules and do not read `models.toml`.

### Browse the memory graph

**Graph Beta** is a read-only, opt-in SDK feature. Use an engine with compatible models. The keyword Store, MCP and REST do not expose these queries. Rust and Python builds require the `engine` feature. [Build the Python engine](../README.md#2-python-memoryh) if your installation only exposes `Store`.

Set `MEMORYH_GRAPH=1` before loading models, or opt in per engine as shown below. Only `1` opts in via the environment. An explicit boolean overrides it in either direction. Disabled queries return an error. Changing the setting requires reopening with new model settings.

| SDK | Enable for one engine |
| --- | --- |
| Rust | Pass `models.with_graph(true)` to `MemoryEngine::open` |
| Python | Pass `graph=True` to `MemoryEngine.from_config` or the callback constructor |
| Node.js | Pass `{ mode: 'engine', graph: true }` to `MemoryH.open`. See the [Node example](../node/README.md#graph-beta) |

The graph reuses the existing background distiller. Enabling the graph neither starts a separate model nor changes `MEMORYH_DERIVED_VIEWS`. Only opted-in engines with derived views maintain a reverse index in memory. It is rebuilt from the same summaries on reopen. Graph requests do not call a model, write records or expand search or recall candidates.

Each root page lists topics and entities with one example each, plus originals without a visible group. Pass a returned node ID to expand it in either direction. A memory node also carries the original version ID in `memory_id`.

```python
from memoryh_store import MemoryEngine

engine = MemoryEngine.from_config("memoryh-data", graph=True)
try:
    page = engine.graph(namespace="work", limit=20)
    for node in page["nodes"]:
        if node["kind"] == "memory":
            print(engine.related(node["memory_id"], namespace="work", limit=5))
        else:
            print(engine.graph(node["id"], namespace="work", limit=20)["edges"])
finally:
    engine.close()
```

In Rust use `engine.graph(None, "", 20, &context)?`, `engine.graph(Some(node_id), "", 20, &context)?` and `engine.related(memory_id, 5, &context)?`. The same namespace, tags and time filters as search apply to **every** citation. Related originals rank by distinct shared topics and entities. Each reason includes the shared node ID and supporting original version IDs. Shared topics alone do not establish causation.

Pass `next_after` as `after` with the same node and filters until it is absent. Limits range from 1 to 100 and exclude example nodes and the center of an expansion. Each page reports its own `revision` and `distilled_through_revision`. During catch-up, ungrouped records appear as standalone nodes. With `MEMORYH_DERIVED_VIEWS=0` only originals are available and `related` returns an empty list. Topic and entity links require summaries from the configured distiller.

### Review a possible duplicate

On a new key, `remember` checks active originals in the effective namespace. An identical body returns `duplicate` with the existing key and version. Engine mode also screens up to 12 vector matches and reranks them without a generation model. Calibrated rankers require cosine similarity of at least 0.80 and a log-odds score of at least 1.0. Other rankers order matches with cosine similarity of at least 0.92. These are heuristics.

A `similar_found` response lists up to three candidates. Both `duplicate` and `similar_found` report `written: false`. Check the body and ID of each candidate before deciding how to proceed.

- Reuse an existing record, or edit its key with its current ID as `expected_id` and a fresh `request_id`.
- To keep both facts, repeat the original call with the same arguments and pass `confirmation_token` as `confirm_distinct`. If the candidate versions changed, review the new result. An expired token cannot authorize an update.

Existing keys retain their metadata and version checks. Raw writes and bulk imports are unchanged.

## Connect both clients

Give the same token to both clients. Send the header
`Authorization: Bearer <token>` on every request. The listener is loopback-only.
Omitting `MEMORYH_MCP_TOKEN` allows other local processes to access the data.
Namespaces scope listing and search. Keys are unique across the directory,
and any authenticated client can read or edit a known key.

* Agents connect to `http://127.0.0.1:8787/mcp` using Streamable HTTP.
* Applications use the JSON endpoints below on the same listener. Send
  `Content-Type: application/json` for POST, PUT and DELETE. Encode a key as
  one UTF-8 URL segment, including any slashes (`%2F`).

| Method and path | Request | Result |
| --- | --- | --- |
| GET /memories | Query parameters `namespace`, `limit` (1–100, default 50), `after` | Active `records` sorted by key and `next_after` |
| POST /memories/list | JSON with optional `namespace`, `tags`, `limit`, `after` | Same page format, restricted to records carrying all requested tags |
| GET /memories/{key} | | `found` and current `record` |
| GET /memories/{key}/history | | `versions` including prior records and retraction events, oldest first |
| POST /memories | `key`, `body`, optional metadata | 201 with the new `id` and `revision` |
| POST /memories/apply | `mutations` array with 1–128 raw writes | 200 with one `revision` and ordered `results` |
| PUT /memories/{key} | `expected_id`, `body`, optional metadata | New `id`, `revision` and `supersedes` |
| DELETE /memories/{key} | `expected_id` | Retraction and `revision` |
| POST /memories/search | `query`, optional `namespace`, `tags`, `top_k` (1–50) | Ranked `records` using the same search as MCP |

Pass `next_after` as the URL-encoded `after` on the next request, keeping
the namespace and tags fixed. Stop at null. Each page reflects the current store.
Omitting `namespace` uses the server default. Use `?namespace=` on a list or
`"namespace": null` in JSON to select the unnamed namespace.
List, read and history use the stored data without calling either model.

For writes, supply metadata such as `namespace`, `tags` and `source` at the top
level. An edit inherits omitted metadata. Use the current record's `id`
as `expected_id`. A duplicate create or stale edit or retraction returns 409.
Reread the record before deciding whether to retry. A missing active record
returns 404, including after retraction. Its history remains available.
Invalid arguments return 400, missing or invalid bearer tokens return 401,
and writes to a read-only store return 403.

The HTTP server processes up to 16 requests concurrently. After header and
authentication checks, up to 256 additional requests can wait for up to
250 ms before body collection. When that queue fills or the wait expires,
the server returns 503 with `Retry-After: 1` before executing the operation.

### Commit related changes together

Send a JSON body like this to `POST /memories/apply` or use it as the
arguments to the MCP tool `memory_apply`.

```json
{
  "mutations": [
    {"op":"put","key":"plan.date","body":"Friday","tags":["release"]},
    {"op":"put","key":"plan.owner","body":"Lin","tags":["release"]}
  ]
}
```

Each item accepts the fields of the corresponding `put`, `replace` or
`retract` tool. All writes commit together in input order. A conflict or
validation failure leaves the entire batch unapplied. To edit a key twice
in a batch, give the first write an explicit `id` and use it as the next
`expected_id`. Each result includes the shared revision. The HTTP body
limit of 2 MiB still applies to the whole request.

Use `db.apply({ mutations })` in Node.js or `engine.apply_mutations(mutations)`
in Python. Both accept the same list of raw operations. Different keys can
have identical bodies. If a connection drops before you receive the result,
check the affected keys and their histories before resubmitting. For
duplicate screening and `request_id` retries use `remember` for one fact at a time.

To browse the example records, send `{"tags":["release"],"limit":20}` to
`POST /memories/list` or MCP `memory_list`. In Python call
`engine.list_memories(tags=["release"], limit=20)`.

## Example

In a shell with the same token, create a memory, list it and update it.
Replace `VERSION_ID` with the ID returned by the create request.

```sh
api=http://127.0.0.1:8787/memories
auth="Authorization: Bearer $MEMORYH_MCP_TOKEN"
json="Content-Type: application/json"
curl -H "$auth" -H "$json" "$api" -d '{"key":"demo.sync","body":"We meet on Tuesday."}'
curl -H "$auth" "$api?namespace=demo&limit=10"
curl -H "$auth" -H "$json" -X PUT "$api/demo.sync" \
  -d '{"expected_id":"VERSION_ID","body":"We meet on Thursday."}'
curl -H "$auth" "$api/demo.sync/history"
```

## Build from source

The Cargo workspace has two packages. The root `memoryh` library owns
storage, retrieval, inference and the optional Python bindings.
`server/` depends on the library and owns the MCP and REST adapters,
the shared memory operations and the executable. Applications need no
separate store handle.

```sh
cargo build --locked --release -p memoryh-server
cargo build --locked --release -p memoryh-server --features engine
```

For a release build, build the Engine binary above, then run the command below with
`PLATFORM=macos-arm64` or `PLATFORM=linux-x86_64` on a matching host.
The packaging script verifies the runtime, unpacks the archive and uses a
Python standard-library client to test MCP and REST together.

```sh
PLATFORM=macos-arm64 REF_TYPE=branch bash scripts/release_server.sh engine
```
