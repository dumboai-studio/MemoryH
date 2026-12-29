# MemoryH for Node.js

Use MemoryH in a Node.js process through Node-API. The addon runs storage, inference and shutdown on libuv workers and shares the Rust SDK's memory operations. It starts no Python worker or HTTP listener.

## Install

Use Node.js 20 or later and run `npm install @dumbo-ai/memoryh`. To try an unpublished build, download the `memoryh` artifact from the [Node.js SDK workflow](https://github.com/dumboai-studio/MemoryH/actions/workflows/node.yml), unzip it and install the tarball with `npm install ./dumbo-ai-memoryh-0.1.1.tgz` (adjust the filename for the version).

One archive contains Node-API modules for macOS and Linux (glibc, built on Ubuntu 22.04), each on ARM64 and x64. Installation needs no compiler, install scripts or extra binary downloads. The Apple Silicon build also includes the MemoryH MLX adapter. Other targets continue to use separately configured model libraries.

## Use

```js
import { MemoryH } from '@dumbo-ai/memoryh'

const db = await MemoryH.open('./data', { namespace: 'work' })
try {
  const saved = await db.remember({
    key: 'prefs.editor', body: 'Use vim', request_id: 'save-1'
  })
  const { records } = await db.recall({ query: 'editor', top_k: 3 })
  if (saved.status === 'similar_found') console.log(saved.candidates)
  else console.log(saved.id, records)
} finally {
  await db.close()
}
```

CommonJS callers can use `const { MemoryH } = require('@dumbo-ai/memoryh')`. Await a write before reading its result. Independent calls can run concurrently. Closing rejects new calls, waits for accepted calls to settle and releases the directory lock. Only one open handle or process can own a directory.

The default `store` mode runs keyword retrieval without models. An existing model-bound directory opens read-only in this mode. To use semantic retrieval, install the [model runtimes and weights](https://github.com/dumboai-studio/MemoryH/blob/main/docs/server.md#choose-models-locally) and open with the same embedding configuration that created the data.

```js
const db = await MemoryH.open('./data', {
  mode: 'engine', config: '/absolute/path/to/models.toml', threads: 4
})
```

Omitting `config` in engine mode uses the Rust SDK's configuration lookup, including `MEMORYH_CONFIG` and `~/.memoryh/models.toml`. Invalid model configuration rejects the open. Set `MEMORYH_MODEL_DIR` for a custom model directory and `ONNX_RUNTIME_LIB` for ONNX roles. For local retrieval without a generation service set `MEMORYH_QUERY_PLANNING=0` and `MEMORYH_DERIVED_VIEWS=0` before startup. Set `MEMORYH_TEST_NODE_CONFIG` to a prepared config path to include the model-backed integration test.

## Apple Silicon setup

On macOS 15 or later, use the setup entry point once from a CLI. It runs independently of the Node-API addon and does not need Xcode, Python or uv.

```js
import { setupMlxSync } from '@dumbo-ai/memoryh/mlx.js'

setupMlxSync('./models')
```

Setup verifies the bundled files, downloads the matching Apple MLX Metal runtime and Qwen and Yuanbao weights (about 2.2 GiB of weights), and places the adapter next to Apple's library. Downloads are pinned by SHA-256. Rerun setup after an SDK or macOS upgrade to refresh native files and reuse verified weights. The npm archive excludes the Apple runtime, weights, headers and build toolchain.

Use the [MLX models.toml example](https://github.com/dumboai-studio/MemoryH/blob/main/docs/server.md#choose-models-locally) and configure paths before opening the engine. The helpers leave the process environment unchanged.

```js
import { MemoryH } from '@dumbo-ai/memoryh'
import { isMlxReady, mlxEnvironment } from '@dumbo-ai/memoryh/mlx.js'

if (!isMlxReady('./models')) throw new Error('Run MLX setup first')
Object.assign(process.env, mlxEnvironment('./models'), {
  MEMORYH_QUERY_PLANNING: '0', MEMORYH_DERIVED_VIEWS: '0'
})
const db = await MemoryH.open('./data', { mode: 'engine', config: './models.toml' })
// Use the engine and await db.close() when finished.
```

## API

Methods accept argument objects. Operations shared with MCP return the same structured results. See [index.d.ts](index.d.ts) for types.

| Method | Purpose |
| --- | --- |
| `remember`, `recall` | Save a durable fact and retrieve a bounded context with preferences and optional project history |
| `search`, `listMemories` | Rank full records or browse active keys using `after` and `next_after`, filtered by namespace and all requested tags |
| `graph`, `related` | [Graph Beta](#graph-beta) for read-only browsing of topics, entities and original versions in engine mode |
| `get`, `audit` | Read by key, revision or ID, inspect version history or call `audit()` for store information |
| `put`, `replace`, `retract` | Create with an optional caller-provided ID, update or retract using `expected_id` |
| `apply` | Commit 1–128 raw writes in input order at a single revision |
| `compact` | Run storage maintenance |

For a new key, `remember` returns `duplicate` and the existing version when the body already exists in the same namespace. Engine mode may also return `similar_found`. Both report `written: false`. Review `candidates` before deciding whether to reuse or update a record. To confirm a distinct fact, repeat the same arguments with `confirm_distinct: result.confirmation_token`. A stale token cannot authorize a new write.

Use a unique `request_id` for each save and reuse it only for identical retries. Check `active` on replay. Namespaces filter retrieval and listing. Keys and IDs are unique across the directory. Include the tenant or goal in keys and authorize direct reads and edits in the host application.

### Import and browse records

```js
const { revision, results } = await db.apply({ mutations: [
  { op: 'put', key: 'plan.date', body: 'Friday', tags: ['release'] },
  { op: 'put', key: 'plan.owner', body: 'Lin', tags: ['release'] }
] })
let after = ''
while (true) {
  const page = await db.listMemories({ tags: ['release'], after, limit: 20 })
  for (const record of page.records) console.log(record.key, record.body)
  if (page.next_after === null) break
  after = page.next_after
}
```

Each `results` entry corresponds to the operation at the same position.
A stale `expected_id`, duplicate key on create, or invalid operation aborts
the entire batch. Raw writes allow identical bodies on different keys.
Use `remember` for duplicate screening and `request_id` retries.

## Graph Beta

Graph queries are SDK-only and disabled by default. Use `graph: true` in engine mode or set `MEMORYH_GRAPH=1` before opening. An explicit `graph: false` overrides the environment. Queries reject in store mode or when disabled.

```js
const { MemoryH } = require('@dumbo-ai/memoryh')

async function explore(path) {
  const db = await MemoryH.open(path, { mode: 'engine', graph: true, namespace: 'work' })
  try {
    const page = await db.graph({ limit: 20 })
    for (const node of page.nodes) {
      if (node.kind === 'memory') {
        const matches = await db.related({ memory_id: node.memory_id, limit: 5 })
        for (const match of matches) console.log(match.key, match.reasons)
      } else {
        const group = await db.graph({ node_id: node.id, limit: 10 })
        console.log(node.label, group.edges)
      }
    }
  } finally {
    await db.close()
  }
}
```

Use `node.id` to expand any node and a memory's raw version ID (`node.memory_id`) for `related`. Continue a page with `after: page.next_after` while the cursor is non-null. Keep the node and filters unchanged. Both calls accept `namespace`, `tags`, `question_date` and `as_of_ms`. Omitting the namespace inherits the database default. Explicit `null` selects the unnamed namespace. Limits are 1–100, defaulting to 100 for `graph` and 10 for `related`.

[Graph queries](../docs/server.md#browse-the-memory-graph) reuse existing summaries and leave recall unchanged. Without background distillation (`MEMORYH_DERIVED_VIEWS=0`) you can browse originals but there are no topic or entity links. The graph option does not start a generation service.

## Build from source

Use Node.js 20+ and Rust 1.93.1. Run these commands from the MemoryH root to test on your machine and pack a local build.

```sh
npm --prefix node run build
npm --prefix node test
(cd node && npm pack)
```

A clean local build contains only the host module. To include the Apple Silicon runtime, run `npm --prefix node run build:runtime` on an Apple Silicon Mac with Xcode command line tools before packing. Use the workflow archive for distribution.

## Release

The `node.yml` workflow builds and tests all four targets on pull requests and manual runs. It checks the contents of the packed archive and installs it offline in a clean project.

To release, set the version in `node/package.json` and push a matching tag such as `node-v0.1.1` in `dumboai-studio/MemoryH`. The tag workflow publishes the tested archive with provenance. Stable versions use `latest` and prereleases use `next`. Server tags, pull requests, forks and manual runs cannot publish this package.

For the first release, a maintainer with permission to publish under `@dumbo-ai` can set a short-lived npm publishing token as the `NPM_TOKEN` Actions secret. Once the package exists, configure [npm trusted publishing](https://docs.npmjs.com/trusted-publishers/) for `dumboai-studio/MemoryH`, workflow `node.yml`, and remove the secret.
