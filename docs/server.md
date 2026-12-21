# MemoryH Server

Extract the Engine archive for your platform. Run these commands in the extracted directory.

```sh
./memoryh-server setup
export MEMORYH_MCP_TOKEN="$(openssl rand -hex 32)"
./memoryh-server --http 127.0.0.1:8787 --dir "$HOME/.memoryh" --namespace demo
```

The `memoryh-server-…` archive contains the Engine binary, ONNX Runtime, ScaNN,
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
| GET /memories/{key} | | `found` and current `record` |
| GET /memories/{key}/history | | `versions` including prior records and retraction events, oldest first |
| POST /memories | `key`, `body`, optional metadata | 201 with the new `id` and `revision` |
| PUT /memories/{key} | `expected_id`, `body`, optional metadata | New `id`, `revision` and `supersedes` |
| DELETE /memories/{key} | `expected_id` | Retraction and `revision` |
| POST /memories/search | `query`, optional `namespace`, `tags`, `top_k` (1–50) | Ranked `records` using the same search as MCP |

Pass `next_after` as the URL-encoded `after` on the next request, keeping
the namespace fixed. Stop at null. Each page reflects the current store.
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

For a release build, run `bash scripts/build-scann.sh` with uv available,
build the Engine binary above, then run the command below with
`PLATFORM=macos-arm64` or `PLATFORM=linux-x86_64` on a matching host.
The packaging script verifies the runtime, unpacks the archive and uses a
Python standard-library client to test MCP and REST together.

```sh
PLATFORM=macos-arm64 REF_TYPE=branch bash scripts/release_server.sh engine
```
