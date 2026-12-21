//! Operations shared by the MCP and REST adapters. No HTTP or JSON-RPC envelopes.
use crate::{
    agent,
    backend::{Backend, SearchHits},
    retry,
    schema::tool_definitions,
};
use memoryh::{
    CompactionOptions, CompactionStats, Memory, MemoryFilter, MemoryMeta, Mutation, Record,
    VectorStorage,
};
use serde_json::{Map, Value, json};
use std::{
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Debug, thiserror::Error)]
pub(crate) enum ServiceError {
    #[error("unknown operation")]
    Unknown,
    #[error(
        "this directory has an embedding space and is read-only in Store mode. Reopen in Engine mode with the original models to write"
    )]
    ReadOnly,
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Engine(#[from] memoryh::Error),
}

impl From<String> for ServiceError {
    fn from(message: String) -> Self {
        Self::Invalid(message)
    }
}

static ID_SEQ: AtomicU64 = AtomicU64::new(1);

pub(crate) struct Server {
    pub(crate) requests: retry::Requests,
    pub(crate) backend: Backend,
    pub(crate) tools: Vec<Value>,
    pub(crate) dir: PathBuf,
    pub(crate) vector_storage: VectorStorage,
    pub(crate) default_namespace: Option<String>,
}

pub(crate) fn mutating_tool(name: &str) -> bool {
    matches!(
        name,
        "memory_remember" | "memory_put" | "memory_replace" | "memory_retract" | "memory_compact"
    )
}

impl Server {
    pub(crate) fn new(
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

    pub(crate) fn execute(
        &self,
        name: &str,
        args: &Map<String, Value>,
    ) -> Result<Value, ServiceError> {
        if self.backend.read_only() && mutating_tool(name) {
            return Err(ServiceError::ReadOnly);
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
            return Err(ServiceError::Invalid(format!(
                "unsupported parameter `{field}` for {name} in {} mode",
                self.backend.mode_name()
            )));
        }
        match name {
            "memory_remember" => self.tool_remember(args).map_err(Into::into),
            "memory_recall" => self.tool_recall(args).map_err(Into::into),
            "memory_put" => self.put_memory(args),
            "memory_replace" => self.replace_memory(args),
            "memory_retract" => self.retract_memory(args),
            "memory_search" => self.search_memory(args),
            "memory_get" => self.get_memory(args),
            "memory_audit" => self.audit_memory(args),
            "memory_compact" => self.tool_compact(args).map_err(Into::into),
            _ => Err(ServiceError::Unknown),
        }
    }

    pub(crate) fn build_memory(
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

    fn put_memory(&self, args: &Map<String, Value>) -> Result<Value, ServiceError> {
        let mut memory = self.build_memory(args, None)?;
        agent::ensure_context_tag(&mut memory);
        let id = memory.id.clone();
        let key = memory.key.clone();
        let revision = self.backend.apply(&[Mutation::Put(memory)])?;
        Ok(json!({
            "status": "committed",
            "id": id,
            "key": key,
            "revision": revision,
        }))
    }

    fn replace_memory(&self, args: &Map<String, Value>) -> Result<Value, ServiceError> {
        let expected_id = req_str(args, "expected_id")?;
        let current = self
            .backend
            .get(&original_key(args)?)?
            .filter(|r| r.memory.id == expected_id)
            .ok_or_else(|| memoryh::Error::Conflict("expected_id is no longer active".into()))?;
        // Inherit exactly the version guarded by the CAS below, including its
        // namespace when the caller did not explicitly supply one.
        let mut memory = self.build_memory(args, Some(&current.memory))?;
        agent::ensure_context_tag(&mut memory);
        let id = memory.id.clone();
        let key = memory.key.clone();
        let revision = self.backend.apply(&[Mutation::Replace {
            expected_id: expected_id.clone(),
            memory,
        }])?;
        Ok(json!({
            "status": "replaced",
            "id": id,
            "key": key,
            "supersedes": expected_id,
            "revision": revision,
        }))
    }

    fn retract_memory(&self, args: &Map<String, Value>) -> Result<Value, ServiceError> {
        let key = original_key(args)?;
        let expected_id = req_str(args, "expected_id")?;
        let revision = self.backend.apply(&[Mutation::Retract {
            key: key.clone(),
            expected_id: expected_id.clone(),
        }])?;
        Ok(json!({
            "status": "retracted",
            "key": key,
            "retracted_id": expected_id,
            "revision": revision,
        }))
    }

    pub(crate) fn search(
        &self,
        args: &Map<String, Value>,
        top_k: usize,
        tagged: memoryh::TaggedContext<'_>,
    ) -> Result<SearchHits, ServiceError> {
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

    fn search_memory(&self, args: &Map<String, Value>) -> Result<Value, ServiceError> {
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

    pub(crate) fn list_memories(
        &self,
        namespace: Option<String>,
        after: &str,
        limit: usize,
    ) -> Result<Value, ServiceError> {
        if !(1..=100).contains(&limit) {
            return Err(ServiceError::Invalid(
                "limit must be between 1 and 100".into(),
            ));
        }
        let namespace = namespace
            .or_else(|| self.default_namespace.clone())
            .filter(|ns| !ns.is_empty());
        let filter = MemoryFilter {
            namespace,
            tags: vec![],
        };
        let (records, more) = self.backend.list(&filter, after, limit)?;
        let next_after = records.last().filter(|_| more).map(|r| &r.memory.key);
        Ok(
            json!({"records":records.iter().map(record_json).collect::<Vec<_>>(), "next_after": next_after}),
        )
    }

    fn get_memory(&self, args: &Map<String, Value>) -> Result<Value, ServiceError> {
        let id = opt_str(args, "id")?;
        let key = opt_str(args, "key")?;
        let revision = opt_u64(args, "revision")?;
        let record = match (id, key, revision) {
            (Some(id), _, _) => self.backend.get_by_id(&id)?,
            (None, Some(key), Some(rev)) => self.backend.get_at(&key, rev)?,
            (None, Some(key), None) => self.backend.get(&key)?,
            (None, None, _) => {
                return Err(ServiceError::Invalid(
                    "either `key` or `id` is required".into(),
                ));
            }
        };
        Ok(match record {
            Some(r) => json!({
                "found": true,
                "record": record_json(&r),
            }),
            None => json!({ "found": false }),
        })
    }

    fn audit_memory(&self, args: &Map<String, Value>) -> Result<Value, ServiceError> {
        let Some(key) = opt_str(args, "key")? else {
            let current_revision = self.backend.revision()?;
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
        let (current_revision, versions) = self.backend.history_with_revision(&key)?;
        let mut items = Vec::with_capacity(versions.len());
        for v in versions {
            let mut entry = json!({
                "revision": v.revision,
                "id": v.id,
                "action": if v.id.is_some() { "write" } else { "retract" },
            });
            if include_records
                && let Some(id) = &v.id
                && let Some(rec) = self.backend.get_by_id(id)?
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

pub(crate) fn req_str(args: &Map<String, Value>, key: &str) -> Result<String, String> {
    match args.get(key) {
        Some(Value::String(s)) if !s.is_empty() => Ok(s.clone()),
        Some(Value::String(_)) => Err(format!("`{key}` must not be empty")),
        Some(_) => Err(format!("`{key}` must be a string")),
        None => Err(format!("missing required parameter `{key}`")),
    }
}

pub(crate) fn opt_str(args: &Map<String, Value>, key: &str) -> Result<Option<String>, String> {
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

pub(crate) fn opt_u64(args: &Map<String, Value>, key: &str) -> Result<Option<u64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be a non-negative integer")),
    }
}

pub(crate) fn search_limit(args: &Map<String, Value>) -> Result<usize, String> {
    match opt_u64(args, "top_k")?.unwrap_or(5) {
        n @ 1..=50 => Ok(n as usize),
        _ => Err("top_k must be between 1 and 50".into()),
    }
}

pub(crate) fn opt_i64(args: &Map<String, Value>, key: &str) -> Result<Option<i64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be an integer")),
    }
}

pub(crate) fn opt_bool(args: &Map<String, Value>, key: &str) -> Result<Option<bool>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("`{key}` must be a boolean")),
    }
}

pub(crate) fn resolve_namespace(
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

pub(crate) fn record_json(record: &Record) -> Value {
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
