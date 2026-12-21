# MemoryH for Node.js

Use MemoryH in a Node.js process through Node-API. The addon runs storage, inference and shutdown on libuv workers and shares the Rust SDK's memory operations. It starts no Python worker or HTTP listener.

## Build and install

Use Node.js 20+ and the Rust toolchain from the repository. Run these commands from the MemoryH root.

```sh
npm --prefix node run build
npm --prefix node test
(cd node && npm pack)
```

Install the resulting archive in the consuming project with `npm install /path/to/memoryh-node-0.1.0.tgz`. The archive includes the compiled addon and TypeScript declarations. Build it on the target OS and CPU architecture. Models and runtime libraries are installed separately.

## Use

```js
import { MemoryH } from 'memoryh-node'

const db = await MemoryH.open('./data', { namespace: 'work' })
try {
  const saved = await db.remember({
    key: 'prefs.editor', body: 'Use vim', request_id: 'save-1'
  })
  const { records } = await db.recall({ query: 'editor', top_k: 3 })
  console.log(saved.id, records)
} finally {
  await db.close()
}
```

CommonJS callers can use `const { MemoryH } = require('memoryh-node')`. Await a write before reading its result. Independent calls can run concurrently. Closing rejects new calls, waits for accepted calls to settle and releases the directory lock. Only one open handle or process can own a directory.

The default `store` mode runs keyword retrieval without models. An existing model-bound directory opens read-only in this mode. To use semantic retrieval, install the [model runtimes and weights](https://github.com/elloray/MemoryH/blob/main/docs/server.md#choose-models-locally) and open with the same embedding configuration that created the data.

```js
const db = await MemoryH.open('./data', {
  mode: 'engine', config: '/absolute/path/to/models.toml', threads: 4
})
```

Omitting `config` in engine mode uses the Rust SDK's configuration lookup, including `MEMORYH_CONFIG` and `~/.memoryh/models.toml`. Invalid model configuration rejects the open. Set `MEMORYH_MODEL_DIR` for a custom model directory, `MEMORYH_SCANN_LIB` for a ScaNN library outside the default build tree and `ONNX_RUNTIME_LIB` for ONNX roles. For local retrieval without a generation service set `MEMORYH_QUERY_PLANNING=0` and `MEMORYH_DERIVED_VIEWS=0` before startup. Set `MEMORYH_TEST_NODE_CONFIG` to a prepared config path to include the model-backed integration test.

## API

Methods accept the same argument objects and return the same structured results as the corresponding MCP operations. See [index.d.ts](index.d.ts) for types.

| Method | Purpose |
| --- | --- |
| `remember`, `recall` | Save a durable fact and retrieve a bounded context with preferences and optional project history |
| `search`, `listMemories` | Rank full records or browse active keys using `after` and `next_after` |
| `get`, `audit` | Read by key, revision or ID, inspect version history or call `audit()` for store information |
| `put`, `replace`, `retract` | Create with an optional caller-provided ID, update or retract using `expected_id` |
| `compact` | Run storage maintenance |

Use a unique `request_id` for each save and reuse it only for identical retries. Check `active` on replay. Namespaces filter retrieval and listing. Keys and IDs are unique across the directory. Include the tenant or goal in keys and authorize direct reads and edits in the host application.
