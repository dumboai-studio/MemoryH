//! Model Context Protocol (MCP) stdio and Streamable HTTP server for MemoryH.
//!
//! Uses stdio unless --http selects a shared loopback listener (diagnostics go to
//! stderr only). Runs out of the box in zero-model `Store` mode (`--features mcp`),
//! and optionally boots full `MemoryEngine` mode when compiled with
//! `--features mcp,engine` and model paths are supplied.

#[path = "memoryh_mcp/agent.rs"]
mod agent;
#[path = "memoryh_mcp/http.rs"]
mod http;
#[path = "memoryh_mcp/protocol.rs"]
mod protocol;
#[path = "memoryh_mcp/retry.rs"]
mod retry;

use std::env;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use memoryh::{
    CompactionOptions, CompactionStats, Memory, MemoryFilter, MemoryMeta, Mutation, Options, Query,
    Record, SearchMethod, SearchOptions, SharedStore, Store, VectorStorage, Version,
};
use serde_json::{Map, Value, json};

const SERVER_NAME: &str = "memoryh-mcp";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
static ID_SEQ: AtomicU64 = AtomicU64::new(1);

struct Config {
    http: Option<http::Config>,
    dir: PathBuf,
    options: Options,
    default_namespace: Option<String>,
    #[cfg(feature = "engine")]
    encoder_dir: Option<PathBuf>,
    #[cfg(feature = "engine")]
    reranker_dir: Option<PathBuf>,
    #[cfg(feature = "engine")]
    ort_lib: Option<PathBuf>,
    #[cfg(feature = "engine")]
    threads: usize,
}

fn parse_namespace_env(value: Result<String, env::VarError>) -> Result<Option<String>, String> {
    match value {
        Err(env::VarError::NotPresent) => Ok(None),
        Ok(ns) if !ns.is_empty() => Ok(Some(ns)),
        Ok(_) => Err("MEMORYH_NAMESPACE must be non-empty".into()),
        Err(env::VarError::NotUnicode(_)) => Err("MEMORYH_NAMESPACE must be valid UTF-8".into()),
    }
}

fn parse_vector_storage_env(
    value: Result<String, env::VarError>,
) -> Result<Option<VectorStorage>, String> {
    match value {
        Err(env::VarError::NotPresent) => Ok(None),
        Ok(mode) => parse_vector_storage(&mode).map(Some),
        Err(env::VarError::NotUnicode(_)) => {
            Err("MEMORYH_VECTOR_STORAGE must be valid UTF-8".into())
        }
    }
}

impl Config {
    fn from_args<I: IntoIterator<Item = String>>(args: I) -> Result<Option<Self>, String> {
        let mut http_addr = None;
        let mut dir = None;
        let mut options = Options::default();
        let mut vector_storage = None;
        let mut default_namespace = None;

        #[cfg(feature = "engine")]
        let mut encoder_dir = None;
        #[cfg(feature = "engine")]
        let mut reranker_dir = None;
        #[cfg(feature = "engine")]
        let mut ort_lib = None;
        #[cfg(feature = "engine")]
        let mut threads: usize = 4;

        let mut iter = args.into_iter().skip(1);
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "-h" | "--help" => {
                    print_help();
                    return Ok(None);
                }
                "-V" | "--version" => {
                    eprintln!("{SERVER_NAME} {SERVER_VERSION}");
                    return Ok(None);
                }
                "--http" => {
                    http_addr = Some(next_value(&mut iter, "--http")?);
                }
                "--dir" => {
                    dir = Some(PathBuf::from(next_value(&mut iter, "--dir")?));
                }
                "--compact-vectors" => {
                    vector_storage = Some(VectorStorage::CompactSq8);
                }
                "--segment-mb" => {
                    let mb: u64 = next_value(&mut iter, "--segment-mb")?
                        .parse()
                        .map_err(|_| "--segment-mb must be a positive integer".to_owned())?;
                    if mb == 0 {
                        return Err("--segment-mb must be positive".into());
                    }
                    options.segment_bytes = mb
                        .checked_mul(1024 * 1024)
                        .ok_or("--segment-mb is too large")?;
                }
                "--cache-mb" => {
                    let mb: usize = next_value(&mut iter, "--cache-mb")?
                        .parse()
                        .map_err(|_| "--cache-mb must be a non-negative integer".to_owned())?;
                    options.cache_bytes = mb
                        .checked_mul(1024 * 1024)
                        .ok_or("--cache-mb is too large")?;
                }
                "--namespace" => {
                    let ns = next_value(&mut iter, "--namespace")?;
                    if ns.is_empty() {
                        return Err("--namespace must be non-empty".into());
                    }
                    default_namespace = Some(ns);
                }
                #[cfg(feature = "engine")]
                "--encoder-dir" => {
                    encoder_dir = Some(PathBuf::from(next_value(&mut iter, "--encoder-dir")?));
                }
                #[cfg(feature = "engine")]
                "--reranker-dir" => {
                    reranker_dir = Some(PathBuf::from(next_value(&mut iter, "--reranker-dir")?));
                }
                #[cfg(feature = "engine")]
                "--ort-lib" => {
                    ort_lib = Some(PathBuf::from(next_value(&mut iter, "--ort-lib")?));
                }
                #[cfg(feature = "engine")]
                "--threads" => {
                    threads = next_value(&mut iter, "--threads")?
                        .parse()
                        .map_err(|_| "--threads must be a positive integer".to_owned())?;
                    if threads == 0 {
                        return Err("--threads must be positive".into());
                    }
                }
                other => {
                    return Err(format!("unknown argument: {other} (run with --help)"));
                }
            }
        }

        let http = http_addr.as_deref().map(http::Config::new).transpose()?;
        let dir = match dir {
            Some(path) => {
                if path.as_os_str().is_empty() {
                    return Err("--dir must not be empty".into());
                }
                path
            }
            None => match env::var_os("MEMORYH_DIR") {
                Some(val) if val.is_empty() => return Err("MEMORYH_DIR must not be empty".into()),
                Some(val) => PathBuf::from(val),
                None => PathBuf::from("memoryh-data"),
            },
        };
        if let Some(mode) = match vector_storage {
            Some(mode) => Some(mode),
            None => parse_vector_storage_env(env::var("MEMORYH_VECTOR_STORAGE"))?,
        } {
            options.vector_storage = mode;
        }
        let default_namespace = match default_namespace {
            Some(ns) => Some(ns),
            None => parse_namespace_env(env::var("MEMORYH_NAMESPACE"))?,
        };

        #[cfg(feature = "engine")]
        let encoder_dir =
            encoder_dir.or_else(|| env::var_os("MEMORYH_ENCODER_DIR").map(PathBuf::from));
        #[cfg(feature = "engine")]
        let reranker_dir =
            reranker_dir.or_else(|| env::var_os("MEMORYH_RERANKER_DIR").map(PathBuf::from));
        #[cfg(feature = "engine")]
        let ort_lib = match ort_lib {
            Some(path) => {
                if path.as_os_str().is_empty() {
                    return Err("--ort-lib must not be empty".into());
                }
                Some(path)
            }
            None => match env::var_os("ONNX_RUNTIME_LIB") {
                Some(val) if val.is_empty() => {
                    return Err("ONNX_RUNTIME_LIB must not be empty".into());
                }
                Some(val) => Some(PathBuf::from(val)),
                None => None,
            },
        };

        #[cfg(feature = "engine")]
        match (&encoder_dir, &reranker_dir) {
            (None, None) => {}
            (Some(enc), Some(rank))
                if !enc.as_os_str().is_empty() && !rank.as_os_str().is_empty() => {}
            _ => return Err("Engine mode requires both --encoder-dir and --reranker-dir".into()),
        }
        #[cfg(not(feature = "engine"))]
        if env::var_os("MEMORYH_ENCODER_DIR").is_some()
            || env::var_os("MEMORYH_RERANKER_DIR").is_some()
        {
            return Err("model paths require a binary built with --features mcp,engine".into());
        }

        Ok(Some(Self {
            http,
            dir,
            options,
            default_namespace,
            #[cfg(feature = "engine")]
            encoder_dir,
            #[cfg(feature = "engine")]
            reranker_dir,
            #[cfg(feature = "engine")]
            ort_lib,
            #[cfg(feature = "engine")]
            threads,
        }))
    }
}

fn next_value(iter: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    iter.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_vector_storage(raw: &str) -> Result<VectorStorage, String> {
    if raw.trim().is_empty() {
        return Ok(VectorStorage::Fp32);
    }
    raw.parse()
        .map_err(|e| format!("MEMORYH_VECTOR_STORAGE: {e}"))
}

fn print_help() {
    eprintln!(
        "\
{SERVER_NAME} {SERVER_VERSION} — Model Context Protocol (MCP) stdio and Streamable HTTP server for MemoryH

Usage:
  {SERVER_NAME} [OPTIONS]

Options:
  --http <IP:PORT>       Serve shared Streamable HTTP at /mcp on loopback only
                         (e.g. 127.0.0.1:8787). Default transport is stdio.
                         Set MEMORYH_MCP_TOKEN to require a bearer token.
  --dir <PATH>           MemoryH directory (env: MEMORYH_DIR, default: ./memoryh-data)
  --compact-vectors      Persist dense vectors in CompactSq8 format (~4x smaller)
                         (env: MEMORYH_VECTOR_STORAGE=compact_sq8)
  --segment-mb <N>       Target WAL segment size in MiB (default: 64)
  --cache-mb <N>         RAM record cache budget in MiB (default: 16)
  --namespace <NS>       Default namespace when omitted by tool calls (env: MEMORYH_NAMESPACE)"
    );
    #[cfg(feature = "engine")]
    eprintln!(
        "\
  --encoder-dir <DIR>    Qwen embedding model directory (env: MEMORYH_ENCODER_DIR)
  --reranker-dir <DIR>   Yuanbao/MiniLM reranker directory (env: MEMORYH_RERANKER_DIR)
  --ort-lib <PATH>       ONNX Runtime shared library path (env: ONNX_RUNTIME_LIB)
  --threads <N>          Inference threads (default: 4)"
    );
    eprintln!(
        "\
  -h, --help             Print this help message
  -V, --version          Print version

Store mode is read-only for a model-bound directory or existing vectors.
Use both model directories with an Engine build to enable semantic writes."
    );
}

struct SearchHits {
    ranked: Vec<Record>,
    background: Vec<Record>,
    summary_sources: std::collections::BTreeMap<String, Vec<String>>,
    #[cfg(feature = "engine")]
    evidence: Option<(Vec<memoryh::engine::DeliveryBlock>, usize, usize)>,
}

enum Backend {
    Store {
        db: SharedStore,
        read_only: bool,
    },
    #[cfg(feature = "engine")]
    Engine(Box<memoryh::engine::MemoryEngine>),
}

impl Backend {
    fn open(config: &Config) -> memoryh::Result<Self> {
        #[cfg(feature = "engine")]
        if let (Some(enc), Some(rerank)) = (&config.encoder_dir, &config.reranker_dir) {
            let ort = config
                .ort_lib
                .clone()
                .unwrap_or_else(|| PathBuf::from("libonnxruntime.so"));
            let models = memoryh::engine::EngineModels::load(enc, rerank, &ort, config.threads)?;
            let engine =
                memoryh::engine::MemoryEngine::open(&config.dir, config.options.clone(), models)?;
            return Ok(Self::Engine(Box::new(engine)));
        }
        Ok(Self::from_store(Store::open(
            &config.dir,
            config.options.clone(),
        )?))
    }

    fn from_store(store: Store) -> Self {
        Self::Store {
            read_only: store.has_embedding_space(),
            db: store.into_shared(),
        }
    }

    fn read_only(&self) -> bool {
        matches!(
            self,
            Self::Store {
                read_only: true,
                ..
            }
        )
    }

    fn mode_name(&self) -> &'static str {
        match self {
            Self::Store { .. } => "store",
            #[cfg(feature = "engine")]
            Self::Engine(_) => "engine",
        }
    }

    fn revision(&self) -> memoryh::Result<u64> {
        match self {
            Self::Store { db, .. } => db.revision(),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.revision(),
        }
    }

    fn apply(&self, mutations: &[Mutation]) -> memoryh::Result<u64> {
        match self {
            Self::Store { db, .. } => db.apply(mutations),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.apply(mutations),
        }
    }

    fn apply_if_unchanged(&self, mutations: &[Mutation], since: u64) -> memoryh::Result<u64> {
        match self {
            Self::Store { db, .. } => db.apply_if_unchanged(mutations, since),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.apply_if_unchanged(mutations, since),
        }
    }

    fn get_with_revision(&self, key: &str) -> memoryh::Result<(u64, Option<Record>)> {
        match self {
            Self::Store { db, .. } => db.get_with_revision(key),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.get_with_revision(key),
        }
    }

    fn get(&self, key: &str) -> memoryh::Result<Option<Record>> {
        match self {
            Self::Store { db, .. } => db.get(key),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.get(key),
        }
    }

    fn get_at(&self, key: &str, revision: u64) -> memoryh::Result<Option<Record>> {
        match self {
            Self::Store { db, .. } => db.get_at(key, revision),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.get_at(key, revision),
        }
    }

    fn get_by_id(&self, id: &str) -> memoryh::Result<Option<Record>> {
        match self {
            Self::Store { db, .. } => db.get_by_id(id),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.get_by_id(id),
        }
    }

    fn history_with_revision(&self, key: &str) -> memoryh::Result<(u64, Vec<Version>)> {
        match self {
            Self::Store { db, .. } => db.history_with_revision(key),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.history_with_revision(key),
        }
    }

    fn compact_vectors(&self, options: CompactionOptions) -> memoryh::Result<CompactionStats> {
        match self {
            Self::Store { db, .. } => db.compact_vectors_with(options),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.compact_vectors_with(options),
        }
    }

    fn archive_retired_segments(&self, keep_recent: u64) -> memoryh::Result<u64> {
        match self {
            Self::Store { db, .. } => db.archive_retired_segments(keep_recent),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.archive_retired_segments(keep_recent),
        }
    }

    fn search(
        &self,
        query: &str,
        top_k: usize,
        filter: &MemoryFilter,
        args: &Map<String, Value>,
        tagged: memoryh::TaggedContext<'_>,
    ) -> Result<SearchHits, String> {
        match self {
            Self::Store { db, .. } => {
                for name in ["question_date", "as_of_ms", "hybrid"] {
                    if args.get(name).is_some_and(|v| !v.is_null()) {
                        return Err(format!(
                            "`{name}` requires Engine mode and is unsupported in Store mode"
                        ));
                    }
                }
                let (ranked, background) = db
                    .retrieve_with_tagged_context(
                        &[Query {
                            text: query,
                            embedding: None,
                        }],
                        &SearchOptions {
                            top_k,
                            ..Default::default()
                        },
                        SearchMethod::Keywords,
                        filter,
                        tagged,
                    )
                    .map_err(|e| e.to_string())?;
                Ok(SearchHits {
                    ranked,
                    background,
                    summary_sources: Default::default(),
                    #[cfg(feature = "engine")]
                    evidence: None,
                })
            }
            #[cfg(feature = "engine")]
            Self::Engine(e) => {
                let question_date = opt_str(args, "question_date")?;
                let as_of_ms = opt_i64(args, "as_of_ms")?;
                let hybrid = opt_bool(args, "hybrid")?.unwrap_or(false);
                let mut context = memoryh::engine::QueryContext {
                    filter: filter.clone(),
                    as_of_ms,
                    ..Default::default()
                };
                if let Some(raw_date) = question_date.as_deref() {
                    let parsed =
                        memoryh::engine::parse_question_date(raw_date).ok_or_else(|| {
                            format!("invalid question_date {raw_date:?}, expected YYYY-MM-DD")
                        })?;
                    context.question_date = Some(parsed);
                }
                let mode = if hybrid {
                    memoryh::engine::EvidenceMode::Hybrid
                } else {
                    memoryh::engine::EvidenceMode::OriginalsOnly
                };
                let (profile, background) = e
                    .retrieve_with_tagged_context(query, Some(top_k), &context, mode, tagged)
                    .map_err(|err| err.to_string())?;
                Ok(SearchHits {
                    ranked: profile.records,
                    background,
                    summary_sources: profile.summary_sources,
                    evidence: Some((
                        profile.delivery_blocks,
                        profile.recomputed_vectors,
                        profile.scoped_vectors,
                    )),
                })
            }
        }
    }
}

struct Server {
    requests: retry::Requests,
    backend: Backend,
    tools: Vec<Value>,
    dir: PathBuf,
    vector_storage: VectorStorage,
    default_namespace: Option<String>,
}

fn mutating_tool(name: &str) -> bool {
    matches!(
        name,
        "memory_remember" | "memory_put" | "memory_replace" | "memory_retract" | "memory_compact"
    )
}

impl Server {
    fn new(
        backend: Backend,
        dir: PathBuf,
        vector_storage: VectorStorage,
        default_namespace: Option<String>,
    ) -> Self {
        let mut tools = tool_definitions(backend.mode_name() == "engine");
        if backend.read_only() {
            tools.retain(|t| !mutating_tool(t["name"].as_str().unwrap()));
        }
        Self {
            requests: Default::default(),
            tools,
            backend,
            dir,
            vector_storage,
            default_namespace,
        }
    }

    fn handle_tool_call(&self, params: Option<&Value>) -> Result<Value, (i64, String)> {
        let params = params
            .and_then(Value::as_object)
            .ok_or_else(|| (-32602, "missing params object".to_owned()))?;
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| (-32602, "missing tool name".to_owned()))?;
        let empty = Map::new();
        let args = match params.get("arguments") {
            None | Some(Value::Null) => &empty,
            Some(Value::Object(map)) => map,
            Some(_) => return Err((-32602, "tool arguments must be a JSON object".to_owned())),
        };
        if self.backend.read_only() && mutating_tool(name) {
            return Ok(tool_error(
                "this directory has an embedding space and is read-only in Store mode. Reopen in Engine mode with the original models to write",
            ));
        }
        // A misspelt precondition or scope must not silently turn into a
        // different operation. Use the same backend-specific schema clients see.
        if let Some(schema) = self
            .tools
            .iter()
            .find(|t| t["name"] == name)
            .map(|t| &t["inputSchema"])
            && let Some((field, _)) = args.iter().find(|(field, value)| {
                let field = field.as_str();
                schema["properties"].get(field).is_none()
                    && !(matches!(name, "memory_search" | "memory_recall")
                        && matches!(field, "as_of_ms" | "question_date" | "hybrid")
                        && value.is_null())
            })
        {
            return Ok(tool_error(&format!(
                "unsupported parameter `{field}` for {name} in {} mode",
                self.backend.mode_name()
            )));
        }
        let outcome = match name {
            "memory_remember" => self.tool_remember(args),
            "memory_recall" => self.tool_recall(args),
            "memory_put" => self.tool_put(args),
            "memory_replace" => self.tool_replace(args),
            "memory_retract" => self.tool_retract(args),
            "memory_search" => self.tool_search(args),
            "memory_get" => self.tool_get(args),
            "memory_audit" => self.tool_audit(args),
            "memory_compact" => self.tool_compact(args),
            _ => return Err((-32602, format!("unknown tool: {name}"))),
        };
        Ok(match outcome {
            Ok(payload) => tool_ok(payload),
            Err(message) => tool_error(&message),
        })
    }

    fn build_memory(
        &self,
        args: &Map<String, Value>,
        previous: Option<&Memory>,
    ) -> Result<Memory, String> {
        let key = original_key(args)?;
        let prior = previous.and_then(|m| m.meta.as_deref());
        let strings = |field: &str, get: fn(&MemoryMeta) -> &Vec<String>| {
            if args.get(field).is_none_or(Value::is_null) {
                return Ok(prior.map(get).cloned().unwrap_or_default());
            }
            opt_str_vec(args, field)
        };
        let meta = MemoryMeta {
            namespace: if previous.is_some() && !args.contains_key("namespace") {
                prior.and_then(|m| m.namespace.clone())
            } else {
                resolve_namespace(args, self.default_namespace.as_deref())?
            },
            tags: strings("tags", |m| &m.tags)?,
            entities: strings("entities", |m| &m.entities)?,
            session_id: opt_str(args, "session_id")?.or_else(|| prior?.session_id.clone()),
            role: opt_str(args, "role")?.or_else(|| prior?.role.clone()),
            turn_index: opt_u64(args, "turn_index")?.or_else(|| prior?.turn_index),
            standalone: opt_bool(args, "standalone")?
                .unwrap_or_else(|| prior.is_some_and(|m| m.standalone)),
            timestamp_ms: opt_i64(args, "timestamp_ms")?.or_else(|| prior?.timestamp_ms),
        };
        if meta.session_id.as_deref() == Some("")
            || meta.role.as_deref().is_some_and(|s| s.trim().is_empty())
        {
            return Err("session_id and role must not be empty".into());
        }
        let id = opt_str(args, "id")?.unwrap_or_else(generate_id);
        if id.is_empty() {
            return Err("id must not be empty".into());
        }
        Ok(Memory {
            key,
            body: req_str(args, "body")?,
            id,
            source: opt_str(args, "source")?
                .or_else(|| previous.map(|m| m.source.clone()))
                .unwrap_or_default(),
            meta: (meta != MemoryMeta::default()).then(|| Box::new(meta)),
        })
    }

    fn tool_put(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let mut memory = self.build_memory(args, None)?;
        agent::ensure_context_tag(&mut memory);
        let id = memory.id.clone();
        let key = memory.key.clone();
        let revision = self
            .backend
            .apply(&[Mutation::Put(memory)])
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "status": "committed",
            "id": id,
            "key": key,
            "revision": revision,
        }))
    }

    fn tool_replace(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let expected_id = req_str(args, "expected_id")?;
        let current = self
            .backend
            .get(&original_key(args)?)
            .map_err(|e| e.to_string())?
            .filter(|r| r.memory.id == expected_id)
            .ok_or("memory mutation conflict: expected_id is no longer active")?;
        // Inherit exactly the version guarded by the CAS below, including its
        // namespace when the caller did not explicitly supply one.
        let mut memory = self.build_memory(args, Some(&current.memory))?;
        agent::ensure_context_tag(&mut memory);
        let id = memory.id.clone();
        let key = memory.key.clone();
        let revision = self
            .backend
            .apply(&[Mutation::Replace {
                expected_id: expected_id.clone(),
                memory,
            }])
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "status": "replaced",
            "id": id,
            "key": key,
            "supersedes": expected_id,
            "revision": revision,
        }))
    }

    fn tool_retract(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let key = original_key(args)?;
        let expected_id = req_str(args, "expected_id")?;
        let revision = self
            .backend
            .apply(&[Mutation::Retract {
                key: key.clone(),
                expected_id: expected_id.clone(),
            }])
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "status": "retracted",
            "key": key,
            "retracted_id": expected_id,
            "revision": revision,
        }))
    }

    fn search(
        &self,
        args: &Map<String, Value>,
        top_k: usize,
        tagged: memoryh::TaggedContext<'_>,
    ) -> Result<SearchHits, String> {
        let query = req_str(args, "query")?;
        let namespace = resolve_namespace(args, self.default_namespace.as_deref())?;
        let tags = opt_str_vec(args, "tags")?;
        self.backend.search(
            &query,
            top_k,
            &MemoryFilter { namespace, tags },
            args,
            tagged,
        )
    }

    fn tool_search(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let top_k = search_limit(args)?;
        let hits = self.search(args, top_k, Default::default())?;
        let payload = json!({
            "mode": self.backend.mode_name(),
            "count": hits.ranked.len(),
            "records": hits.ranked.iter().map(record_json).collect::<Vec<_>>(),
        });
        #[cfg(feature = "engine")]
        if let Some((blocks, recomputed, scoped)) = hits.evidence {
            let mut payload = payload;
            payload["delivery_blocks"] = json!(blocks);
            payload["recomputed_vectors"] = json!(recomputed);
            payload["scoped_vectors"] = json!(scoped);
            return Ok(payload);
        }
        Ok(payload)
    }

    fn tool_get(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let id = opt_str(args, "id")?;
        let key = opt_str(args, "key")?;
        let revision = opt_u64(args, "revision")?;
        let record = match (id, key, revision) {
            (Some(id), _, _) => self.backend.get_by_id(&id).map_err(|e| e.to_string())?,
            (None, Some(key), Some(rev)) => {
                self.backend.get_at(&key, rev).map_err(|e| e.to_string())?
            }
            (None, Some(key), None) => self.backend.get(&key).map_err(|e| e.to_string())?,
            (None, None, _) => return Err("either `key` or `id` is required".into()),
        };
        Ok(match record {
            Some(r) => json!({
                "found": true,
                "record": record_json(&r),
            }),
            None => json!({ "found": false }),
        })
    }

    fn tool_audit(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let Some(key) = opt_str(args, "key")? else {
            let current_revision = self.backend.revision().map_err(|e| e.to_string())?;
            return Ok(json!({
                "mode": self.backend.mode_name(),
                "dir": self.dir.display().to_string(),
                "revision": current_revision,
                "read_only": self.backend.read_only(),
                "vector_storage": self.vector_storage,
                "default_namespace": self.default_namespace,
            }));
        };
        let include_records = opt_bool(args, "include_records")?.unwrap_or(false);
        let (current_revision, versions) = self
            .backend
            .history_with_revision(&key)
            .map_err(|e| e.to_string())?;
        let mut items = Vec::with_capacity(versions.len());
        for v in versions {
            let mut entry = json!({
                "revision": v.revision,
                "id": v.id,
                "action": if v.id.is_some() { "write" } else { "retract" },
            });
            if include_records
                && let Some(id) = &v.id
                && let Some(rec) = self.backend.get_by_id(id).map_err(|e| e.to_string())?
            {
                entry["record"] = record_json(&rec);
            }
            items.push(entry);
        }
        Ok(json!({
            "key": key,
            "current_revision": current_revision,
            "versions": items,
        }))
    }

    fn tool_compact(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let compact = opt_bool(args, "compact_vectors")?.unwrap_or(true);
        let rotate_active = opt_bool(args, "rotate_active")?.unwrap_or(false);
        let keep_recent_fp32 = usize::try_from(opt_u64(args, "keep_recent_fp32")?.unwrap_or(0))
            .map_err(|_| "keep_recent_fp32 is too large")?;
        let archive_keep_recent = opt_u64(args, "archive_keep_recent")?;

        let stats = if compact {
            self.backend
                .compact_vectors(CompactionOptions {
                    rotate_active,
                    keep_recent_fp32,
                })
                .map_err(|e| e.to_string())?
        } else if rotate_active || keep_recent_fp32 > 0 {
            return Err(
                "rotate_active and keep_recent_fp32 require compact_vectors to be enabled".into(),
            );
        } else {
            CompactionStats::default()
        };
        let archived = match archive_keep_recent {
            Some(keep) => self
                .backend
                .archive_retired_segments(keep)
                .map_err(|e| e.to_string())?,
            None => 0,
        };
        Ok(json!({
            "compacted_segments": stats.compacted_segments,
            "compacted_vectors": stats.compacted_vectors,
            "bytes_before": stats.bytes_before,
            "bytes_after": stats.bytes_after,
            "archived_segments": archived,
        }))
    }
}

fn generate_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = ID_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("mem-{nanos}-{}-{seq}", std::process::id())
}

fn original_key(args: &Map<String, Value>) -> Result<String, String> {
    let key = req_str(args, "key")?;
    memoryh::validate_original_key(&key).map_err(|e| e.to_string())?;
    Ok(key)
}

fn req_str(args: &Map<String, Value>, key: &str) -> Result<String, String> {
    match args.get(key) {
        Some(Value::String(s)) if !s.is_empty() => Ok(s.clone()),
        Some(Value::String(_)) => Err(format!("`{key}` must not be empty")),
        Some(_) => Err(format!("`{key}` must be a string")),
        None => Err(format!("missing required parameter `{key}`")),
    }
}

fn opt_str(args: &Map<String, Value>, key: &str) -> Result<Option<String>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("`{key}` must be a string")),
    }
}

fn opt_str_vec(args: &Map<String, Value>, key: &str) -> Result<Vec<String>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| format!("every element of `{key}` must be a string"))
            })
            .collect(),
        Some(_) => Err(format!("`{key}` must be an array of strings")),
    }
}

fn opt_u64(args: &Map<String, Value>, key: &str) -> Result<Option<u64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be a non-negative integer")),
    }
}

fn search_limit(args: &Map<String, Value>) -> Result<usize, String> {
    match opt_u64(args, "top_k")?.unwrap_or(5) {
        n @ 1..=50 => Ok(n as usize),
        _ => Err("top_k must be between 1 and 50".into()),
    }
}

fn opt_i64(args: &Map<String, Value>, key: &str) -> Result<Option<i64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be an integer")),
    }
}

fn opt_bool(args: &Map<String, Value>, key: &str) -> Result<Option<bool>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("`{key}` must be a boolean")),
    }
}

fn resolve_namespace(
    args: &Map<String, Value>,
    default_namespace: Option<&str>,
) -> Result<Option<String>, String> {
    match args.get("namespace") {
        None => Ok(default_namespace.map(str::to_owned)),
        Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if !s.is_empty() => Ok(Some(s.clone())),
        Some(Value::String(_)) => {
            Err("`namespace` must not be empty (use null for the unnamed namespace)".into())
        }
        Some(_) => Err("`namespace` must be a string or null".into()),
    }
}

fn record_json(record: &Record) -> Value {
    let mut obj = json!({
        "id": record.memory.id,
        "key": record.memory.key,
        "source": record.memory.source,
        "body": record.memory.body,
        "revision": record.revision,
    });
    if let Some(prev) = &record.supersedes {
        obj["supersedes"] = Value::String(prev.clone());
    }
    if let Some(meta) = &record.memory.meta {
        obj["meta"] = serde_json::to_value(meta).unwrap_or(Value::Null);
    }
    obj
}

fn tool_ok(payload: Value) -> Value {
    let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
    json!({
        "content": [{ "type": "text", "text": text }],
        "structuredContent": payload,
    })
}

fn tool_error(message: &str) -> Value {
    json!({
        "content": [{ "type": "text", "text": message }],
        "isError": true,
    })
}

fn jsonrpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message,
        }
    })
}

fn metadata_schema_properties() -> Map<String, Value> {
    let Value::Object(map) = json!({
        "source": { "type": "string", "description": "Optional provenance or date prefix such as '2026-06-10 Session 1'." },
        "namespace": { "type": ["string", "null"], "description": "Default search scope for this record. Keys are unique across the directory. Null selects the unnamed namespace." },
        "tags": { "type": "array", "items": { "type": "string" }, "description": "Optional tags for AND-filtered search." },
        "session_id": { "type": "string", "description": "Conversation session ID (paired with turn_index for entity inheritance and neighbor expansion)." },
        "turn_index": { "type": "integer", "minimum": 0, "description": "Numeric turn index within session_id." },
        "standalone": { "type": "boolean", "description": "Keep session coordinates as provenance only. Disable session inheritance and neighbour links. Omit to keep the current setting." },
        "role": { "type": "string", "description": "Speaker role, e.g. 'user' or 'assistant'." },
        "timestamp_ms": { "type": "integer", "description": "UTC Unix timestamp in milliseconds." },
        "entities": { "type": "array", "items": { "type": "string" }, "description": "Optional extracted entity names to strengthen session-local BM25 inheritance." }
    }) else {
        unreachable!()
    };
    map
}

fn tool_definitions(engine: bool) -> Vec<Value> {
    let mut put_props = Map::new();
    put_props.insert(
        "key".into(),
        json!({ "type": "string", "description": "Logical key (e.g. 'prefs.coffee' or '<session>:<turn>'). Must not currently have an active version. personal.preference.<name>, prefs.<name> and project.<slug>.<name> add context tags automatically. The __derived__/ prefix is reserved." }),
    );
    put_props.insert(
        "body".into(),
        json!({ "type": "string", "description": "Verbatim memory content to store." }),
    );
    put_props.insert(
        "id".into(),
        json!({ "type": "string", "description": "Optional globally unique immutable version ID (auto-generated if omitted)." }),
    );
    put_props.extend(metadata_schema_properties());

    let mut replace_props = Map::new();
    replace_props.insert(
        "key".into(),
        json!({ "type": "string", "description": "Logical key of the memory to update." }),
    );
    replace_props.insert(
        "expected_id".into(),
        json!({ "type": "string", "description": "Current active version ID of `key` for MVCC optimistic concurrency." }),
    );
    replace_props.insert(
        "body".into(),
        json!({ "type": "string", "description": "New verbatim memory content that supersedes the previous version." }),
    );
    replace_props.insert(
        "id".into(),
        json!({ "type": "string", "description": "Optional globally unique immutable version ID for the new version (auto-generated if omitted)." }),
    );
    replace_props.extend(metadata_schema_properties());

    let mut search_props = json!({
        "query": { "type": "string", "description": "Search query or question." },
        "top_k": { "type": "integer", "minimum": 1, "maximum": 50, "default": 5, "description": "Maximum number of results to return." },
        "namespace": { "type": ["string", "null"], "description": "Search one namespace. Defaults to --namespace if set. Null selects the unnamed namespace." },
        "tags": { "type": "array", "items": { "type": "string" }, "description": "Require all specified tags." }
    });
    if engine {
        search_props["question_date"] = json!({
            "type": "string",
            "format": "date",
            "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$",
            "description": "Inclusive UTC calendar date in YYYY-MM-DD format. Use as_of_ms for an exact time."
        });
        search_props["as_of_ms"] =
            json!({ "type": "integer", "description": "Inclusive UTC Unix millisecond cutoff." });
        search_props["hybrid"] = json!({ "type": "boolean", "default": false, "description": "Allow distilled summary and rollup cards alongside originals." });
    }

    let mut remember_props = put_props.clone();
    remember_props.remove("id");
    remember_props.insert("key".into(), json!({
        "type": "string", "description": "Stable, directory-wide key. personal.preference.<name>, prefs.<name> and project.<slug>.<name> add context tags automatically. The __derived__/ prefix is reserved."
    }));
    remember_props.insert("expected_id".into(), json!({
        "type": "string", "minLength":1, "description": "Only update if this version is still active. Use when editing a known fact."
    }));
    remember_props.insert("request_id".into(), json!({
        "type":"string", "minLength":1, "maxLength":128,
        "description":"Unique ID for one logical save. Retry a timeout with the same arguments and ID, even after restart. A replay returns the original version, which may no longer be active. After a conflict, read the current state and use a new request_id for a new save."
    }));
    let mut recall_props = search_props.clone();
    recall_props["project"] = json!({"type":"string","description":"Project slug for project:<slug> context. Use namespace or tags for strict filtering."});
    recall_props["include_preferences"] = json!({"type":"boolean","default":true,"description":"Include recent preferences. False also omits preference-tagged query hits."});
    recall_props["max_chars"] = json!({"type":"integer","minimum":1,"maximum":32768,"default":4000,"description":"Total Unicode character budget for returned record bodies."});
    vec![
        json!({
            "name": "memory_remember",
            "description": "Save one approved durable fact under a stable key. Creates, skips identical retries or replaces the active version in the same namespace. Omitted metadata is retained. Use memory_put for create-only.",
            "inputSchema": {"type":"object","properties":remember_props,"required":["key","body"], "additionalProperties":false}
        }),
        json!({
            "name": "memory_recall",
            "description": "Start a task with one bounded context of ranked history, recent preferences and optional project facts. Each record indicates query match or background. Use memory_search for full evidence.",
            "inputSchema": {"type":"object","properties":recall_props,"required":["query"], "additionalProperties":false},
            "annotations": {"readOnlyHint":true}
        }),
        json!({
            "name": "memory_put",
            "description": "Write a new MVCC-versioned memory under a logical key. Fails if the key already has an active version (use memory_replace to update existing keys).",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": put_props,
                "required": ["key", "body"]
            }
        }),
        json!({
            "name": "memory_replace",
            "description": "Atomically replace the current version of a key using MVCC optimistic concurrency (expected_id). Omitted metadata, including namespace, is retained. The old version remains in audit history.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": replace_props,
                "required": ["key", "expected_id", "body"]
            }
        }),
        json!({
            "name": "memory_retract",
            "description": "Retract the current version of a key so it disappears from active search while keeping full immutable history.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "key": { "type": "string", "description": "Logical key to retract." },
                    "expected_id": { "type": "string", "description": "Current active version ID of `key`." }
                },
                "required": ["key", "expected_id"]
            }
        }),
        json!({
            "name": "memory_search",
            "description": if engine {
                "Search active memories with hybrid semantic recall, reranking and source-backed delivery blocks."
            } else {
                "Search active memories with entity-inherited BM25, optionally scoped by namespace and tags."
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": search_props,
                "required": ["query"]
            }
        }),
        json!({
            "name": "memory_get",
            "description": "Read a memory record by logical key (current version or point-in-time at `revision`) or by immutable version `id` (including superseded or retracted versions).",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "key": { "type": "string", "description": "Logical key to look up." },
                    "revision": { "type": "integer", "minimum": 0, "description": "Optional committed revision number for point-in-time lookup with `key`." },
                    "id": { "type": "string", "description": "Exact immutable version ID (takes precedence over `key`)." }
                }
            }
        }),
        json!({
            "name": "memory_audit",
            "description": "Inspect the full MVCC version timeline (puts, replacements, retractions) for a logical key, or return overall store status when `key` is omitted.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "key": { "type": "string", "description": "Logical key to audit (omit for overall store status)." },
                    "include_records": { "type": "boolean", "default": false, "description": "Include full record bodies for each version in the timeline." }
                }
            }
        }),
        json!({
            "name": "memory_compact",
            "description": "Strip raw FP32 vectors from cold sealed WAL segments into CompactSq8 (~75% smaller vectors) and/or archive fully retired WAL segments into .memoryh-archive/.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "compact_vectors": { "type": "boolean", "default": true, "description": "Whether to compact FP32 vectors to CompactSq8." },
                    "keep_recent_fp32": { "type": "integer", "minimum": 0, "default": 0, "description": "Leave the newest N sealed segments untouched, counted after any rotation. Requires compact_vectors when non-zero." },
                    "rotate_active": { "type": "boolean", "default": false, "description": "Seal the nonempty active WAL before applying keep_recent_fp32. Requires compact_vectors." },
                    "archive_keep_recent": { "type": "integer", "minimum": 0, "description": "If set, move fully retired sealed segments older than the newest N segments to .memoryh-archive/." }
                }
            }
        }),
    ]
}

fn serve_stdio(server: &Server, reader: impl BufRead, mut writer: impl Write) -> io::Result<()> {
    for line in reader.lines() {
        let line = line?;
        if let Some(reply) = server.handle_line(&line) {
            serde_json::to_writer(&mut writer, &reply)?;
            writer.write_all(b"\n")?;
            writer.flush()?;
        }
    }
    Ok(())
}

fn run_with_config(config: Config) -> Result<(), String> {
    let backend = Backend::open(&config).map_err(|e| format!("failed to open MemoryH: {e}"))?;
    eprintln!(
        "{SERVER_NAME} {SERVER_VERSION} opened (mode={}, read_only={}, dir={}, vector_storage={:?})",
        backend.mode_name(),
        backend.read_only(),
        Path::new(&config.dir).display(),
        config.options.vector_storage
    );
    let server = Server::new(
        backend,
        config.dir,
        config.options.vector_storage,
        config.default_namespace,
    );
    if let Some(http) = config.http {
        return http.serve(server).map_err(|e| format!("HTTP server: {e}"));
    }
    let stdin = io::stdin();
    let stdout = io::stdout();
    serve_stdio(
        &server,
        BufReader::new(stdin.lock()),
        BufWriter::new(stdout.lock()),
    )
    .map_err(|e| format!("stdio I/O error: {e}"))
}

fn main() {
    match Config::from_args(env::args()) {
        Ok(None) => {}
        Ok(Some(config)) => {
            if let Err(err) = run_with_config(config) {
                eprintln!("{SERVER_NAME} error: {err}");
                std::process::exit(1);
            }
        }
        Err(err) => {
            eprintln!("{SERVER_NAME} error: {err}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
#[path = "memoryh_mcp/agent_tests.rs"]
mod agent_tests;

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn test_server(default_ns: Option<&str>) -> (tempfile::TempDir, Server) {
        let dir = tempfile::tempdir().unwrap();
        let options = Options {
            segment_bytes: 2048,
            vector_storage: VectorStorage::CompactSq8,
            ..Default::default()
        };
        let store = Store::open(dir.path(), options.clone()).unwrap();
        let server = Server::new(
            Backend::from_store(store),
            dir.path().to_path_buf(),
            options.vector_storage,
            default_ns.map(str::to_owned),
        );
        (dir, server)
    }

    fn call(server: &Server, req: Value) -> Value {
        server
            .handle_line(&req.to_string())
            .expect("expected JSON-RPC response")
    }

    #[test]
    fn rotation_precedes_retention_even_when_zero_is_explicit() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path(), Options::default()).unwrap();
        let server = Server::new(
            Backend::from_store(store),
            dir.path().to_owned(),
            VectorStorage::Fp32,
            None,
        );
        let put = |id: &str| {
            let db = match &server.backend {
                Backend::Store { db, .. } => db,
                #[cfg(feature = "engine")]
                Backend::Engine(_) => unreachable!(),
            };
            db.apply_with_embeddings(
                &[Mutation::Put(Memory {
                    key: id.into(),
                    id: id.into(),
                    body: id.into(),
                    ..Default::default()
                })],
                &[Some(&[1., 0.])],
            )
            .unwrap();
        };
        let compact = |args: Value| {
            call(
                &server,
                json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
                "params":{"name":"memory_compact","arguments":args}}),
            )["result"]
                .clone()
        };
        let rotate = |keep| {
            compact(json!({"rotate_active":true,"keep_recent_fp32":keep}))
            ["structuredContent"]["compacted_vectors"].as_u64().unwrap()
        };
        put("one");
        assert_eq!(
            compact(json!({"compact_vectors":false,"rotate_active":true}))["isError"],
            true
        );
        assert_eq!(
            compact(json!({"compact_vectors":false,"keep_recent_fp32":1}))["isError"],
            true
        );
        assert!(
            compact(json!({"compact_vectors":false,"keep_recent_fp32":0,"rotate_active":false}))
                ["isError"]
                .is_null()
        );
        assert!(!dir.path().join("0000000000000002.mhl").exists());
        assert_eq!(rotate(1), 0);
        assert!(dir.path().join("0000000000000002.mhl").is_file());
        put("two");
        assert_eq!(rotate(1), 1);
        assert_eq!(rotate(0), 1);
        assert!(!dir.path().join("0000000000000004.mhl").exists());
        put("three");
        assert_eq!(rotate(0), 1);
        put("four");
        assert_eq!(
            compact(json!({"rotate_active":true}))["structuredContent"]["compacted_vectors"],
            1
        );
    }

    #[test]
    fn search_schema_and_validation_follow_the_open_backend() {
        let (_dir, server) = test_server(None);
        let list = call(
            &server,
            json!({"jsonrpc":"2.0", "id":1, "method":"tools/list"}),
        );
        let properties = |tools: &[Value]| {
            tools.iter().find(|t| t["name"] == "memory_search").unwrap()["inputSchema"]["properties"].clone()
        };
        let store = properties(list["result"]["tools"].as_array().unwrap());
        let definitions = tool_definitions(true);
        let engine = properties(&definitions);
        let recall = definitions
            .iter()
            .find(|t| t["name"] == "memory_recall")
            .unwrap();
        let date = &engine["question_date"];
        assert_eq!(date["format"], "date");
        assert_eq!(date["pattern"], "^[0-9]{4}-[0-9]{2}-[0-9]{2}$");
        assert_eq!(recall["inputSchema"]["properties"]["question_date"], *date);
        let search = |params| {
            call(
                &server,
                json!({
                    "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": { "name": "memory_search", "arguments": params }
                }),
            )
        };
        let omitted = search(json!({"query":"needle"}));
        assert!(omitted["result"]["structuredContent"].is_object());
        assert_eq!(
            search(json!({
                "query":"needle", "as_of_ms":null, "question_date":null, "hybrid":null
            })),
            omitted
        );
        for (field, value) in [
            ("as_of_ms", json!(2000)),
            ("question_date", json!("2025-01-02")),
            ("hybrid", json!(false)),
        ] {
            assert!(store.get(field).is_none());
            assert!(engine.get(field).is_some());
            let response = call(
                &server,
                json!({
                    "jsonrpc":"2.0", "id":2, "method":"tools/call",
                    "params":{"name":"memory_search", "arguments":{"query":"needle", (field):value}}
                }),
            );
            assert_eq!(response["result"]["isError"], true);
            assert!(
                response["result"]["content"][0]["text"]
                    .as_str()
                    .unwrap()
                    .contains(field)
            );
        }
    }

    #[test]
    fn mcp_lifecycle_mvcc_filter_audit_and_compact() {
        let (_dir, server) = test_server(None);

        // 1. Initialize & notifications/initialized
        let init = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": { "name": "test", "version": "1.0" } }
            }),
        );
        assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(init["result"]["serverInfo"]["name"], "memoryh-mcp");
        assert!(
            server
                .handle_line(
                    &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string()
                )
                .is_none()
        );
        assert_eq!(
            call(
                &server,
                json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" })
            )["result"],
            json!({})
        );

        // 2. tools/list
        let tools = call(
            &server,
            json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }),
        );
        let names: Vec<&str> = tools["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "memory_remember",
                "memory_recall",
                "memory_put",
                "memory_replace",
                "memory_retract",
                "memory_search",
                "memory_get",
                "memory_audit",
                "memory_compact",
            ]
        );

        // 3. memory_put with explicit metadata + namespace/tags
        let put1 = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "memory_put",
                    "arguments": {
                        "id": "coffee-v1",
                        "key": "prefs.coffee",
                        "source": "2026-06-01 Session 1",
                        "body": "Iced Americano without milk",
                        "namespace": "personal",
                        "tags": ["drink", "diet"]
                    }
                }
            }),
        );
        assert_eq!(put1["result"]["structuredContent"]["revision"], 1);

        let put_work = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "memory_put",
                    "arguments": {
                        "key": "work.coffee",
                        "body": "Office espresso machine uses dark roast beans",
                        "namespace": "work",
                        "tags": ["drink"]
                    }
                }
            }),
        );
        assert_eq!(put_work["result"]["structuredContent"]["revision"], 2);
        assert!(
            put_work["result"]["structuredContent"]["id"]
                .as_str()
                .unwrap()
                .starts_with("mem-")
        );

        // Duplicate put fails as tool-level isError (not protocol crash)
        let dup = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "memory_put",
                    "arguments": { "key": "prefs.coffee", "body": "duplicate" }
                }
            }),
        );
        assert_eq!(dup["result"]["isError"], true);

        // 4. memory_replace updates atomically and hides old fact from active search
        let rep = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "memory_replace",
                    "arguments": {
                        "id": "coffee-v2",
                        "key": "prefs.coffee",
                        "expected_id": "coffee-v1",
                        "source": "2026-06-15 Session 2",
                        "body": "Hot oat-milk latte without sugar",
                        "namespace": "personal",
                        "tags": ["drink", "diet"]
                    }
                }
            }),
        );
        assert_eq!(rep["result"]["structuredContent"]["revision"], 3);

        // Search scoped to namespace="personal" + tags=["diet"] finds v2, not work or v1
        let search = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "memory_search",
                    "arguments": {
                        "query": "latte oat-milk",
                        "namespace": "personal",
                        "tags": ["drink", "diet"],
                        "top_k": 5
                    }
                }
            }),
        );
        let recs = search["result"]["structuredContent"]["records"]
            .as_array()
            .unwrap();
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0]["id"], "coffee-v2");

        // Old version does not leak into active search
        let stale_search = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "memory_search",
                    "arguments": { "query": "Americano", "namespace": "personal" }
                }
            }),
        );
        assert_eq!(stale_search["result"]["structuredContent"]["count"], 0);

        // 5. Point-in-time memory_get and immutable ID lookup
        let at_rev1 = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "memory_get",
                    "arguments": { "key": "prefs.coffee", "revision": 1 }
                }
            }),
        );
        assert_eq!(
            at_rev1["result"]["structuredContent"]["record"]["id"],
            "coffee-v1"
        );

        // 6. memory_retract + memory_audit
        let retract = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "memory_retract",
                    "arguments": { "key": "prefs.coffee", "expected_id": "coffee-v2" }
                }
            }),
        );
        assert_eq!(retract["result"]["structuredContent"]["revision"], 4);

        let audit = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "memory_audit",
                    "arguments": { "key": "prefs.coffee", "include_records": true }
                }
            }),
        );
        let versions = audit["result"]["structuredContent"]["versions"]
            .as_array()
            .unwrap();
        assert_eq!(versions.len(), 3);
        assert_eq!(versions[0]["id"], "coffee-v1");
        assert_eq!(versions[1]["id"], "coffee-v2");
        assert_eq!(versions[2]["action"], "retract");

        // Status audit without key
        let status = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": { "name": "memory_audit", "arguments": {} }
            }),
        );
        assert_eq!(status["result"]["structuredContent"]["revision"], 4);
        assert_eq!(
            status["result"]["structuredContent"]["vector_storage"],
            "compact_sq8"
        );

        // 7. memory_compact succeeds cleanly
        let compact = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {
                    "name": "memory_compact",
                    "arguments": { "rotate_active": true, "archive_keep_recent": 0 }
                }
            }),
        );
        assert!(compact["result"]["isError"].is_null());
    }

    #[test]
    fn stdio_loop_handles_multiple_requests_and_parse_errors() {
        let (_dir, server) = test_server(Some("team-a"));
        let input = format!(
            "{}\n{}\n{}\n{}\n",
            json!({ "jsonrpc": "2.0", "id": "a", "method": "ping" }),
            "not valid json",
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
            json!({
                "jsonrpc": "2.0",
                "id": "b",
                "method": "tools/call",
                "params": {
                    "name": "memory_put",
                    "arguments": { "key": "note:1", "body": "default namespace test" }
                }
            }),
        );
        let mut out = Vec::new();
        serve_stdio(&server, io::Cursor::new(input.as_bytes()), &mut out).unwrap();
        let lines: Vec<&str> = std::str::from_utf8(&out).unwrap().lines().collect();
        assert_eq!(lines.len(), 3);
        let r0: Value = serde_json::from_str(lines[0]).unwrap();
        let r1: Value = serde_json::from_str(lines[1]).unwrap();
        let r2: Value = serde_json::from_str(lines[2]).unwrap();
        assert_eq!(r0["id"], "a");
        assert_eq!(r1["error"]["code"], -32700);
        assert_eq!(r2["id"], "b");
        assert_eq!(r2["result"]["structuredContent"]["revision"], 1);

        // Search without explicit namespace uses default_namespace="team-a"
        let hit = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": "c",
                "method": "tools/call",
                "params": {
                    "name": "memory_search",
                    "arguments": { "query": "default namespace" }
                }
            }),
        );
        assert_eq!(hit["result"]["structuredContent"]["count"], 1);
    }

    #[test]
    fn env_parsing_fails_closed_and_help_runs_first() {
        assert_eq!(
            parse_namespace_env(Err(env::VarError::NotPresent)),
            Ok(None)
        );
        assert_eq!(
            parse_namespace_env(Ok("personal".into())),
            Ok(Some("personal".into()))
        );
        assert!(parse_namespace_env(Ok(String::new())).is_err());
        assert!(
            parse_namespace_env(Err(env::VarError::NotUnicode(std::ffi::OsString::from(
                "bad"
            ))))
            .is_err()
        );

        assert_eq!(
            parse_vector_storage_env(Err(env::VarError::NotPresent)),
            Ok(None)
        );
        assert_eq!(
            parse_vector_storage_env(Ok("compact_sq8".into())),
            Ok(Some(VectorStorage::CompactSq8))
        );
        assert!(
            parse_vector_storage_env(Err(env::VarError::NotUnicode(std::ffi::OsString::from(
                "bad"
            ))))
            .is_err()
        );

        assert!(
            Config::from_args([
                "memoryh-mcp".into(),
                "--http".into(),
                "0.0.0.0:8787".into(),
                "--help".into(),
            ])
            .unwrap()
            .is_none()
        );
        assert!(
            Config::from_args([
                "memoryh-mcp".into(),
                "--http".into(),
                "0.0.0.0:8787".into(),
                "--version".into(),
            ])
            .unwrap()
            .is_none()
        );
        assert!(Config::from_args(["memoryh-mcp".into(), "--dir".into(), String::new()]).is_err());
        #[cfg(feature = "engine")]
        assert!(
            Config::from_args(["memoryh-mcp".into(), "--ort-lib".into(), String::new()]).is_err()
        );
        let remember_schema = tool_definitions(false)
            .into_iter()
            .find(|t| t["name"] == "memory_remember")
            .unwrap();
        assert!(
            remember_schema["inputSchema"]["properties"]["key"]["description"]
                .as_str()
                .unwrap()
                .contains("prefs.<name>")
        );
    }
}
