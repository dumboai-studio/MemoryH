# MCP 服务指南（`memoryh-mcp`）

本文档详细介绍内置 MCP 服务 `memoryh-mcp` 的部署方式、Streamable HTTP 传输约定、幂等重试机制、命名空间与自动标签规则，以及全部内置工具的参数与行为边界。返回[中文主页](../README.zh-CN.md)。

---

应用可通过同一端口的 [REST API](server.md) 分页浏览、查询和编辑记忆，复用相同的 Bearer 令牌。

## 目录

- [1. 运行模式与编译](#1-运行模式与编译)
- [2. 部署方式：共享 HTTP 与单客户端 stdio](#2-部署方式共享-http-与单客户端-stdio)
- [3. CLI 参数与环境变量](#3-cli-参数与环境变量)
- [4. HTTP 传输协议与并发保护](#4-http-传输协议与并发保护)
- [5. Agent 使用约定与幂等重试](#5-agent-使用约定与幂等重试)
- [6. 元数据、自动标签与 `memory_recall` 召回规则](#6-元数据自动标签与-memory_recall-召回规则)
- [7. 工具参考与模式边界](#7-工具参考与模式边界)

---

## 1. 运行模式与编译

同一个 `memoryh-mcp` 二进制同时支持两种传输方式（单客户端 **stdio** 与多客户端共享 **Streamable HTTP**）和两种后端模式：

| 模式 | 编译命令 | 适用场景与行为 |
| --- | --- | --- |
| **Store 模式（默认，免模型）** | `cargo build --release --locked -p memoryh-server` | 毫秒级启动，提供 MVCC 存储、命名空间/标签过滤与实体继承 BM25 检索，在可写目录中暴露全部 11 个工具。 |
| **MemoryEngine 模式（全链路语义）** | `cargo build --release --locked -p memoryh-server --features engine` | 传入本地模型路径后启用稠密语义召回、证据窗重排、时间过滤（`question_date` / `as_of_ms`）与 4K 逐字 `DeliveryBlock`。 |

### Store 模式打开已有 Engine 目录

只要目标目录已绑定向量模型或包含已有向量，Store 模式会以**只读**方式打开该目录，仅暴露 `memory_get`、`memory_list`、`memory_audit`、`memory_search` 和 `memory_recall`（关键词检索），避免免模型写入破坏既有向量空间。可通过 `memory_audit()` 返回的 `read_only` 字段确认当前状态。

如需对已有 Engine 目录执行语义写入，请使用 `-p memoryh-server --features engine` 构建，并同时传入原模型对应的 `--encoder-dir` 与 `--reranker-dir`（仅传其一会阻止启动）。若早期写入已经缺失向量，请使用[重建工具](../examples/reindex.rs)按原始事务顺序重新编码到新目录，详见[跨后端 / 跨精度无损重编码迁移](deployment-and-routing.md#跨后端--跨精度无损重编码迁移)。

---

## 2. 部署方式：共享 HTTP 与单客户端 stdio

同一个 MemoryH 数据目录由单个进程持锁。多个本地 Agent 共享同一份记忆时，请启动一个常驻 HTTP 进程；只有一个客户端时，可由客户端按需启动 stdio 子进程。

### 多个 Agent 共享记忆（Streamable HTTP）

启动前先关闭占用同一数据目录的 stdio 进程；已有数据目录请沿用原来的 `--dir` 与 `--namespace`：

```sh
cargo build --release --locked -p memoryh-server
export MEMORYH_MCP_TOKEN="$(openssl rand -hex 32)"
target/release/memoryh-mcp --http 127.0.0.1:8787 \
  --dir "$HOME/.memoryh-local-agent" --namespace personal
```

将同一个令牌通过环境变量提供给各客户端（切勿提交至代码仓库）。以下为 [Codex](https://developers.openai.com/codex/mcp/) 配置示例（替换原有同名 stdio 配置）；其他 Streamable HTTP 客户端连接相同 URL 并携带 `Authorization: Bearer <token>` 即可：

```toml
[mcp_servers.memoryh]
url = "http://127.0.0.1:8787/mcp"
bearer_token_env_var = "MEMORYH_MCP_TOKEN"
```

### Python Agent 客户端示例

仓库自带的 [examples/mcp_agent.py](../examples/mcp_agent.py) 演示了如何连接本地 HTTP 服务。让客户端继承同一个 `MEMORYH_MCP_TOKEN` 后在仓库根目录运行：

```sh
uv run --script examples/mcp_agent.py remember project.memoryh.tests \
  "Run cargo test --locked --features mcp before committing." --request-id agent-a/tests-001
uv run --script examples/mcp_agent.py recall "release checklist" --project memoryh
```

在自定义 Agent 事件循环中，使用 `async with connect() as session` 复用连接，调用 `result = await session.call_tool("memory_recall", {"query": "release checklist"})`，先检查 `result.isError` 再读取 `result.structuredContent`。更正已有事实时，为 `remember` 传入 `--expected-id` 与上次读到的版本 ID。

### 单客户端 stdio

省略 `--http`，由客户端直接托管子进程：

```sh
claude mcp add memoryh -- \
  /path/to/MemoryH/target/release/memoryh-mcp \
  --dir "$HOME/.memoryh-local-agent" --namespace personal
```

或在支持 `mcpServers` JSON 的客户端中配置：

```json
{
  "mcpServers": {
    "memoryh": {
      "command": "/path/to/MemoryH/target/release/memoryh-mcp",
      "args": ["--dir", "/Users/yourname/.memoryh-local-agent", "--namespace", "personal"]
    }
  }
}
```

### 启用全链路 `MemoryEngine` 模式

使用 macOS 15 及以上版本的 Apple Silicon Mac，可在解压后的 Engine 目录执行 `./memoryh-server setup mlx`。MLX 在服务进程内运行，无需安装 Python。旧版 MLX 用户升级后也要执行一次 setup，已有权重和向量可复用。在 `~/.memoryh/models.toml` 中分别配置向量模型和重排模型。Engine 启动时自动读取该文件，文件不存在时沿用原有设置。也可用 `--config FILE` 或 `MEMORYH_CONFIG` 指定其他文件，命令行参数优先。详见[本地模型配置及向量复用条件](server.md#choose-models-locally)。MCP 工具参数保持不变。

使用 `-p memoryh-server --features engine` 编译后传入模型路径：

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
      ],
      "env": {
        "MEMORYH_ENCODER_GGML_DIR": "/path/to/MemoryH/target/qwen-ggml-q8",
        "MEMORYH_RERANKER_GGML_DIR": "/path/to/MemoryH/target/qwen-ggml-q8"
      }
    }
  }
}
```

---

## 3. CLI 参数与环境变量

| CLI 参数 | 对应环境变量 | 说明 |
| --- | --- | --- |
| `--dir <PATH>` | `MEMORYH_DIR` | 指定记忆库存储目录 |
| `--http <ADDR>` | — | 启用本地回环 Streamable HTTP 监听（如 `127.0.0.1:8787`）；省略则使用 stdio |
| — | `MEMORYH_MCP_TOKEN` | HTTP Bearer 认证令牌；空字符串阻止启动，未设置时允许本机回环进程无认证访问 |
| `--namespace <NS>` | `MEMORYH_NAMESPACE` | 设置新建键与检索的默认命名空间（调用方可在参数中覆盖） |
| `--compact-vectors` | `MEMORYH_VECTOR_STORAGE=compact_sq8` | 新写入向量默认采用紧凑 SQ8 格式落盘 |
| `--segment-mb <N>` | — | 设置单个 WAL 日志段目标大小（MiB，正整数） |
| `--cache-mb <N>` | — | 设置内存缓存字节预算（MiB） |
| `--encoder-dir <PATH>` | — | 仅 `engine` 特性：文档编码器目录（需与 `--reranker-dir` 同时提供） |
| `--reranker-dir <PATH>` | — | 仅 `engine` 特性：重排器目录（需与 `--encoder-dir` 同时提供） |
| `--ort-lib <PATH>` | `ONNX_RUNTIME_LIB` | 仅 `engine` 特性：CPU ONNX Runtime 动态库路径 |

---

## 4. HTTP 传输协议与并发保护

- **监听与安全**：服务在前台运行，仅允许绑定回环地址，并校验请求 `Host` 与 `Origin`。未设置 `MEMORYH_MCP_TOKEN` 时，任何可访问该本机端口的进程均可调用可用工具；传入空令牌会直接拒绝启动。
- **优雅退出**：收到 `Ctrl+C` 或 `SIGTERM` 后停止接收新连接，最多等待 3 秒发送剩余 HTTP 响应，随后关闭停滞连接，但始终等待已启动的存储持久化操作完成。使用相同目录重启即可恢复。
- **Streamable HTTP 语义**：遵循 [Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http) 无会话模式，仅接受 `POST /mcp`，每次发送单个 JSON-RPC 对象（请求体上限 `2 MiB`）。普通请求返回 JSON，通知返回空 `202`；不提供独立 SSE 推送流，`GET` 与 `DELETE` 返回 `405`。同时兼容 `server/discover` 与 `initialize` 握手。
- **并发与超时**：同时最多处理 16 个请求，直到响应写入套接字才释放名额。通过请求头和鉴权检查的请求可在读取正文前排队，队列上限为 256 个请求，每个最多等 250 毫秒。队列已满或等待超时会返回 `HTTP 503` 和 `Retry-After: 1`。响应写入连续 `15` 秒无进展会断开连接，模型推理耗时不计入写入超时。

---

## 5. Agent 使用约定与幂等重试

推荐将检索结果仅视作历史参考资料，切勿保存密钥或自动执行记忆中的命令。为每条需要长期维护的事实复用固定逻辑键 `key`：

```json
{"name":"memory_remember","arguments":{"key":"personal.preference.reply","body":"Lead with the conclusion, then list the steps.","request_id":"agent-a/reply-001"}}
```

```json
{"name":"memory_remember","arguments":{"key":"project.memoryh.tests","body":"Run cargo test --locked --features mcp before committing."}}
```

```json
{"name":"memory_recall","arguments":{"query":"release checklist","project":"memoryh","top_k":5,"max_chars":4000}}
```

### 跨键去重

`memory_remember` 默认在新建键之前检查同一有效命名空间的活跃原文。无需先调用搜索工具。已有键保持原来的版本检查和元数据继承规则。`memory_put`、`memory_apply` 和批量导入仍可独立写入相同正文。

| 新键检查结果 | 返回值 | 调用方如何处理 |
| --- | --- | --- |
| 正文逐字节相同 | `duplicate`，`written: false` | 复用返回的已有 `key`、`id` 和 `revision`。原记录的元数据不变 |
| Engine 找到强语义匹配 | `similar_found`，`written: false` | 检查 `candidates` 中最多三条原文及其 `key`、`id` 和 `revision` |
| 无匹配 | `created` | 保存返回的版本 ID |

Store 仅检查正文是否完全相同。Engine 还使用现有的向量模型和重排器，不调用生成模型。相似度只用于提示。比如最低支持版本从 iOS 16 改为 17，若是更正，请使用候选的 `key` 和 `expected_id`，并为这次编辑分配新 `request_id`。若两条记录确实应当并存，原样重发提议，保留原 `request_id`，并将本次响应的 `confirmation_token` 作为 `confirm_distinct` 传入。示例客户端支持 `--confirm-distinct`。

确认只对本次提议及已查看的候选版本有效。候选改变会返回新一轮检查结果，候选消失后旧令牌会被拒绝。检查期间可能写入请求登记旁库，`written: false` 表示原始记忆及其修订号未变。

### 幂等写入与跨重启重试

- 常规写入返回 `created`、`unchanged` 或 `replaced`，并附带版本 `id` 与 `revision`。相同 `key`、正文及有效元数据的重复写入不会产生新版本。编辑已知版本时传入 `expected_id`，发生冲突后应先重读再重试；仅创建不覆盖请使用 `memory_put`。
- **使用 `request_id` 安全重试**：为每次逻辑保存分配全目录唯一的 `request_id`（长度 `1–128` 字符），超时后复用相同的 `request_id` 与参数重试即可跨进程重启安全重放。重放返回原始结果，附带 `replayed: true` 以及指示该版本当前是否仍生效的 `active` 字段。
- **冲突与复用规则**：
  - 同一 `request_id` 携带不同参数会被拒绝；参数语法错误不会占用 `request_id`。
  - 命名空间冲突与 `expected_id` 不匹配的拒绝决定会跨重启保留，即使旧头版本随后被撤回或目标 ID 后来出现也不会逆转。
  - 若另一写入者抢先创建并撤回了同一 `key`，原挂起的创建请求重试时仍会返回冲突。冲突后应重读当前状态，并为新意图分配新的 `request_id`。
  - 未提供 `request_id` 时按规范化参数识别重复请求；无 ID 重发已被更正或撤回的旧请求会返回冲突。仅提供 `expected_id` 的重试仍要求该版本当前处于活跃状态。如需有意恢复旧值，请先读取当前版本并传入其 `expected_id`，或使用新的 `request_id`。
- **备份范围**：备份或迁移目录时请保留整个目录，包括请求登记旁库 `.memoryh-mcp-requests-v1/` 以及重编码迁移可能生成的 `.memoryh-key-map-v1.json`。

---

## 6. 元数据、自动标签与 `memory_recall` 召回规则

- **元数据继承与清除**：`memory_remember` 与 `memory_replace` 会沿用未提供的已有元数据；传入 `tags: []`、`entities: []` 或 `source: ""` 可显式清除自定义值。省略 `namespace` 时，`memory_replace` 沿用被更正版本的命名空间，而 `memory_remember` 使用服务默认值并拒绝覆盖其他命名空间中的活跃键。传入 `namespace: null` 可显式选择未命名空间。
- **键名自动标签**：所有写入工具（含 `memory_apply` 中的 `put` 和 `replace`）会自动为 `personal.preference.*` 和 `prefs.*` 添加并保留 `preference` 标签，为 `project.<slug>.*`（`<slug>` 为首个点分段）添加并保留 `project:<slug>` 标签。即使清空自定义标签，约定标签仍会保留；既有历史记录不会自动回填。
- **独立记录与保留前缀**：设置 `standalone: true` 可保留 `session_id` / `turn_index` 用于审计，同时关闭实体继承与邻轮扩展。`__derived__/` 为派生视图保留前缀；如旧库包含此类键，可通过 `reindex --rename-reserved <PREFIX>` 显式迁移，详见[跨后端迁移说明](deployment-and-routing.md#跨后端--跨精度无损重编码迁移)。
- **`memory_recall` 组合策略**：
  - 单次调用将排序命中与最多 2 条近期偏好、最多 2 条指定项目记录合并返回，优先保留首个查询命中并按 `key` 去重；每条记录通过 `reason` 区分 `query` 与 `background`（无直接命中时仍可能返回背景）。
  - 默认上限为 `5` 条记录、正文总计 `4,000` 个 Unicode 字符（截断时标记 `truncated`）；查看完整原文可按 `id` 调用 `memory_get`。在 Engine 开启 `hybrid` 返回摘要时，请按 `source_ids` 中的原始版本 ID 查询或更正原文。
  - `project` 用于补充并优先展示项目背景；严格过滤请使用 `namespace` 与 `tags`，它们及 Engine 时间截止条件同时作用于直接命中与背景。设置 `include_preferences: false` 可在排序和背景选择前排除带 `preference` 标签的记录及其引用摘要。需要完整证据块时请调用 `memory_search`。

---

## 7. 工具参考与模式边界

| 工具 | 用途 | 关键参数 |
| --- | --- | --- |
| `memory_remember` | 新增、跨键去重或更正 | `key`、`body`，可选 `expected_id`、`request_id`、`confirm_distinct`（Engine）及元数据 |
| `memory_recall` | 组合任务命中、偏好与项目背景 | `query`，可选 `project`、`include_preferences`、`max_chars` 及过滤条件 |
| `memory_put` | 仅创建新记忆（活跃键冲突则报错） | `key`、`body`，可选 `id`、`source`、`namespace`、`tags`、`session_id`、`turn_index`、`standalone`、`role`、`timestamp_ms`、`entities` |
| `memory_replace` | 乐观并发原子更正，隐藏旧版本 | `key`、`expected_id`、`body` + 可选元数据 |
| `memory_retract` | 撤回活跃记忆并保留审计历史 | `key`、`expected_id` |
| `memory_apply` | 一次原子提交 1–128 项写入 | `mutations`，每项含 `op`（`put`、`replace` 或 `retract`）及该操作的参数 |
| `memory_list` | 按逻辑键分页浏览活跃原文，无需调用模型 | 可选 `namespace`、`tags`、`after`、`limit`（1–100） |
| `memory_search` | BM25（Store）或混合召回与证据块（Engine） | `query`，可选 `top_k`、`namespace`、`tags`；Engine 额外支持 `question_date`、`as_of_ms`、`hybrid` |
| `memory_get` | 读取最新版、历史 `revision` 或不可变 `id` | `key`（+ 可选 `revision`）或 `id` |
| `memory_audit` | 查看 `key` 的 MVCC 演进时间线或库状态 | 可选 `key`、`include_records` |
| `memory_compact` | 将冷段 FP32 向量压缩为 `CompactSq8` 或归档退役段 | 可选 `compact_vectors`、`keep_recent_fp32`、`rotate_active`、`archive_keep_recent` |

### 批量写入和分页浏览

用一次 `memory_apply` 导入、修订或撤回一组相关记录。各项按输入顺序执行，共享一次提交和一个 `revision`。任何一项参数错误或版本冲突都会阻止整批提交。返回的 `results` 与输入逐项对应，每项格式与单独调用相同。需要在批内再次修改同一个键时，先指定新版本的 `id`，再把它作为下一项的 `expected_id`。

```json
{"name":"memory_apply","arguments":{"mutations":[
  {"op":"put","key":"plan.time","body":"周五上线","tags":["release"]},
  {"op":"put","key":"plan.owner","body":"发布负责人是林青","tags":["release"]}
]}}
```

每批最多 128 项，整个 HTTP 请求体仍受 2 MiB 限制。批量操作沿用原始写入语义，允许不同键有相同正文，不支持 `request_id`。如果连接中断、提交结果未知，先用 `memory_get` 或 `memory_audit` 核对版本。需要跨键去重和幂等重试的单条事实请用 `memory_remember`。

```json
{"name":"memory_list","arguments":{"tags":["release"],"limit":20}}
```

每页从同一个已提交快照读取，按原始逻辑键升序排列。保留相同的命名空间和全部标签，把 `next_after` 作为下一次的 `after`，直到它为 `null`。默认每页 50 条。跨页时可能已有新提交，游标不锁住整个目录。指定 `namespace: null` 可选择未命名空间。

### 协议与权限边界

- `tools/list` 按当前实际运行的后端返回参数定义；未知字段即使值为 `null` 也会被拒绝。
- `memory_search` 与 `memory_recall` 接受的 `top_k` 范围为 `1–50`。在 Store 模式下，对 `question_date`、`as_of_ms`、`hybrid` 传入 `null` 视为省略，但传入任何具体值（包括 `hybrid=false`）均会返回 `isError: true`。
- `memory_compact` 先按 `rotate_active` 轮转非空活动段，再保留最近 `keep_recent_fp32` 个封段（默认 `0`）；未开启向量压缩时不能请求轮转。
- `--namespace` 仅为新键和检索提供可覆盖默认值；按 `key` 或 `id` 读取、审计和维护覆盖整个目录。多租户强隔离请分目录部署或在宿主侧实施访问控制。
