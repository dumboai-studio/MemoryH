//! High-level memory operations for embedded callers, Python and servers.
//! The service owns one open store or engine and its lazy request journal.
//! It does not start a listener or load additional models.
//!
//! ```
//! use memoryh::{Options, Store, agent::MemoryService};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let dir = tempfile::tempdir()?;
//! let memory = MemoryService::from_store(Store::open(dir.path(), Options::default())?);
//! let saved = memory.remember("prefs.editor", "Use vim")?;
//! let context = memory.recall("editor")?;
//! assert_eq!(context["records"][0]["id"], saved["id"]);
//! # Ok(()) }
//! ```
mod backend;
mod duplicates;
#[cfg(feature = "engine")]
mod graph;
mod operations;
mod retry;
#[cfg(test)]
mod tests;

use crate::{
    CompactionOptions, CompactionStats, Memory, MemoryFilter, MemoryMeta, Mutation, Record,
    VectorStorage,
};
use backend::{Backend, SearchHits};
use serde_json::{Map, Value, json};
use std::{
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Debug, thiserror::Error)]
pub enum ServiceError {
    #[error("{0}")]
    Journal(String),
    #[error(
        "this directory has an embedding space and is read-only in Store mode. Reopen in Engine mode with the original models to write"
    )]
    ReadOnly,
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Engine(#[from] crate::Error),
}

impl From<String> for ServiceError {
    fn from(message: String) -> Self {
        Self::Invalid(message)
    }
}

impl From<&str> for ServiceError {
    fn from(message: &str) -> Self {
        Self::Invalid(message.to_owned())
    }
}

static ID_SEQ: AtomicU64 = AtomicU64::new(1);

/// A shared entry point for versioned writes, bounded recall and raw operations.
/// Use one instance per directory. Share it across callers with an Arc.
pub struct MemoryService {
    requests: retry::Requests,
    backend: Backend,
    dir: PathBuf,
    vector_storage: VectorStorage,
    default_namespace: Option<String>,
}

#[derive(Clone, Copy)]
pub enum Operation {
    Put,
    Replace,
    Retract,
    Search,
    Get,
    Audit,
    Remember,
    Recall,
    Compact,
}

impl Operation {
    /// Resolve an operation name without a transport prefix.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "remember" => Self::Remember,
            "recall" => Self::Recall,
            "put" => Self::Put,
            "replace" => Self::Replace,
            "retract" => Self::Retract,
            "search" => Self::Search,
            "get" => Self::Get,
            "audit" => Self::Audit,
            "compact" => Self::Compact,
            _ => return None,
        })
    }

    pub fn writes(self) -> bool {
        matches!(
            self,
            Self::Put | Self::Replace | Self::Retract | Self::Remember | Self::Compact
        )
    }

    // Never silently ignore a misspelled scope or version precondition.
    fn accepts(self, field: &str) -> bool {
        match self {
            Self::Put | Self::Replace | Self::Remember => match field {
                "key" | "body" | "source" | "namespace" | "tags" | "session_id" | "turn_index"
                | "standalone" | "role" | "timestamp_ms" | "entities" => true,
                "id" => !matches!(self, Self::Remember),
                "expected_id" => !matches!(self, Self::Put),
                "request_id" | "confirm_distinct" => matches!(self, Self::Remember),
                _ => false,
            },
            Self::Search | Self::Recall => match field {
                "query" | "top_k" | "namespace" | "tags" | "question_date" | "as_of_ms"
                | "hybrid" => true,
                "project" | "include_preferences" | "max_chars" => matches!(self, Self::Recall),
                _ => false,
            },
            Self::Retract => matches!(field, "key" | "expected_id"),
            Self::Get => matches!(field, "key" | "id" | "revision"),
            Self::Audit => matches!(field, "key" | "include_records"),
            Self::Compact => matches!(
                field,
                "compact_vectors" | "keep_recent_fp32" | "rotate_active" | "archive_keep_recent"
            ),
        }
    }
}

impl MemoryService {
    /// Use keyword retrieval. A store already bound to a model opens read-only.
    pub fn from_store(store: crate::Store) -> Self {
        let dir = store.log.directory().to_owned();
        let vector_storage = store.vector_storage();
        Self {
            requests: Default::default(),
            backend: Backend::from_store(store),
            dir,
            vector_storage,
            default_namespace: None,
        }
    }

    /// Reuse the engine's model handles and its exclusive directory lock.
    #[cfg(feature = "engine")]
    pub fn from_engine(engine: crate::engine::MemoryEngine) -> crate::Result<Self> {
        let (dir, vector_storage) = engine.storage_info()?;
        Ok(Self {
            dir,
            vector_storage,
            requests: Default::default(),
            backend: Backend::Engine(Box::new(engine)),
            default_namespace: None,
        })
    }

    /// Set the fallback scope for operations that omit the namespace.
    pub fn with_namespace(mut self, namespace: Option<String>) -> Self {
        self.default_namespace = namespace.filter(|ns| !ns.is_empty());
        self
    }

    pub fn mode_name(&self) -> &'static str {
        self.backend.mode_name()
    }
    pub fn read_only(&self) -> bool {
        self.backend.read_only()
    }
    pub fn revision(&self) -> crate::Result<u64> {
        self.backend.revision()
    }

    #[cfg(feature = "engine")]
    pub fn engine(&self) -> Option<&crate::engine::MemoryEngine> {
        match &self.backend {
            Backend::Engine(engine) => Some(engine),
            Backend::Store { .. } => None,
        }
    }

    /// Access the keyword store for lower-level writes, if opened writable.
    pub fn store(&self) -> Option<&crate::SharedStore> {
        match &self.backend {
            Backend::Store {
                db,
                read_only: false,
            } => Some(db),
            _ => None,
        }
    }

    /// Save a durable fact under a stable key. For guarded writes or retries with
    /// an explicit request_id, use [Self::execute] with [Operation::Remember].
    pub fn remember(&self, key: &str, body: &str) -> Result<Value, ServiceError> {
        self.execute(
            Operation::Remember,
            &Map::from_iter([("key".into(), key.into()), ("body".into(), body.into())]),
        )
    }

    /// Retrieve a bounded context including preferences, using the default scope.
    pub fn recall(&self, query: &str) -> Result<Value, ServiceError> {
        self.execute(
            Operation::Recall,
            &Map::from_iter([("query".into(), query.into())]),
        )
    }

    /// Execute an operation with its JSON argument object, without protocol envelopes.
    /// The result is the same structured payload exposed by the server.
    pub fn execute(
        &self,
        operation: Operation,
        args: &Map<String, Value>,
    ) -> Result<Value, ServiceError> {
        if self.backend.read_only() && operation.writes() {
            return Err(ServiceError::ReadOnly);
        }
        if let Some(field) = args.keys().find(|field| !operation.accepts(field)) {
            return Err(ServiceError::Invalid(format!(
                "unsupported parameter `{field}`"
            )));
        }
        match operation {
            Operation::Remember => self.remember_inner(args),
            Operation::Recall => self.recall_inner(args),
            Operation::Put => self.put_memory(args),
            Operation::Replace => self.replace_memory(args),
            Operation::Retract => self.retract_memory(args),
            Operation::Search => self.search_memory(args),
            Operation::Get => self.get_memory(args),
            Operation::Audit => self.audit_memory(args),
            Operation::Compact => self.compact(args),
        }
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
        let mut meta = MemoryMeta {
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
        if let Some(tag) = operations::context_tag(&key)
            && !meta.tags.contains(&tag)
        {
            meta.tags.push(tag);
        }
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
        let memory = self.build_memory(args, None)?;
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
            .ok_or_else(|| crate::Error::Conflict("expected_id is no longer active".into()))?;
        // Inherit exactly the version guarded by the CAS below, including its
        // namespace when the caller did not explicitly supply one.
        let memory = self.build_memory(args, Some(&current.memory))?;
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

    fn query_filter(&self, args: &Map<String, Value>) -> Result<MemoryFilter, ServiceError> {
        Ok(MemoryFilter {
            namespace: resolve_namespace(args, self.default_namespace.as_deref())?,
            tags: opt_str_vec(args, "tags")?,
        })
    }

    fn search(
        &self,
        args: &Map<String, Value>,
        top_k: usize,
        tagged: crate::TaggedContext<'_>,
    ) -> Result<SearchHits, ServiceError> {
        let query = req_str(args, "query")?;
        self.backend
            .search(&query, top_k, &self.query_filter(args)?, args, tagged)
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

    /// List active keys in lexicographic order, strictly after the supplied cursor.
    pub fn list_memories(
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

    fn compact(&self, args: &Map<String, Value>) -> Result<Value, ServiceError> {
        let compact = opt_bool(args, "compact_vectors")?.unwrap_or(true);
        let rotate_active = opt_bool(args, "rotate_active")?.unwrap_or(false);
        let keep_recent_fp32 = usize::try_from(opt_u64(args, "keep_recent_fp32")?.unwrap_or(0))
            .map_err(|_| "keep_recent_fp32 is too large")?;
        let archive_keep_recent = opt_u64(args, "archive_keep_recent")?;

        let stats = if compact {
            self.backend.compact_vectors(CompactionOptions {
                rotate_active,
                keep_recent_fp32,
            })?
        } else if rotate_active || keep_recent_fp32 > 0 {
            return Err(
                "rotate_active and keep_recent_fp32 require compact_vectors to be enabled".into(),
            );
        } else {
            CompactionStats::default()
        };
        let archived = match archive_keep_recent {
            Some(keep) => self.backend.archive_retired_segments(keep)?,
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
    crate::validate_original_key(&key).map_err(|e| e.to_string())?;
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
