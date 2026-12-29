use super::{Write, annotated, compaction_stats, python_error};
use crate::agent::{MemoryService, Operation, ServiceError};
use crate::engine::{
    EmbeddingAdapter, EngineModels, EvidenceMode, MemoryEngine, QueryContext, RerankAdapter,
    embedding_from_env,
    llm::{CompletionError, LlmAdapter, LlmRole, ResourceKind, StructuredRequest},
    parse_question_date,
};
use crate::{Mutation, Options};
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use serde_json::{Map, Value, json};
use std::path::PathBuf;

struct PythonAdapter {
    resource: ResourceKind,
    callback: Py<PyAny>,
    marker: String,
    dimension: usize,
    yuanbao: bool,
    probability: bool,
    concurrency: usize,
}

impl EmbeddingAdapter for PythonAdapter {
    fn resource_kind(&self) -> ResourceKind {
        self.resource
    }
    fn marker(&self) -> &str {
        &self.marker
    }
    fn dimension(&self) -> usize {
        self.dimension
    }
    fn embed(&self, texts: &[&str], timeout: std::time::Duration) -> crate::Result<Vec<Vec<f32>>> {
        Python::try_attach(|py| -> PyResult<_> {
            let request = PyDict::new(py);
            request.set_item("texts", texts.to_vec())?;
            request.set_item("timeout_s", timeout.as_secs_f64())?;
            self.callback.call1(py, (request,))?.extract(py)
        })
        .ok_or_else(|| crate::inference::inference_error("Python interpreter unavailable"))?
        .map_err(crate::inference::inference_error)
    }
}
impl RerankAdapter for PythonAdapter {
    fn resource_kind(&self) -> ResourceKind {
        self.resource
    }
    fn is_yuanbao(&self) -> bool {
        self.yuanbao
    }
    fn concurrency(&self) -> usize {
        self.concurrency
    }
    fn calibration(&self) -> Option<crate::engine::ScoreCalibration> {
        Some(if self.probability {
            crate::engine::ScoreCalibration::Probability
        } else {
            crate::engine::ScoreCalibration::LogOdds
        })
    }
    fn score(
        &self,
        instruction: &str,
        pairs: &[(&str, &str)],
        timeout: std::time::Duration,
    ) -> crate::Result<Vec<f32>> {
        Python::try_attach(|py| -> PyResult<_> {
            let request = PyDict::new(py);
            request.set_item("instruction", instruction)?;
            request.set_item("pairs", pairs.to_vec())?;
            request.set_item("timeout_s", timeout.as_secs_f64())?;
            self.callback.call1(py, (request,))?.extract(py)
        })
        .ok_or_else(|| crate::inference::inference_error("Python interpreter unavailable"))?
        .map_err(crate::inference::inference_error)
    }
}

impl LlmAdapter for PythonAdapter {
    fn resource_kind(&self) -> ResourceKind {
        self.resource
    }
    fn complete(&self, req: StructuredRequest<'_>) -> Result<Value, CompletionError> {
        let request = json!({"role":req.role.as_str(),"instruction":req.instruction,"input":req.input,
            "schema":req.schema.native(),"grammar":req.schema.grammar(),"max_tokens":req.max_tokens,"timeout_s":req.timeout.as_secs_f64()});
        Python::try_attach(|py| -> PyResult<Value> {
            let args = pythonize::pythonize(py, &request)?;
            let reply = self.callback.call1(py, (args,))?;
            Ok(pythonize::depythonize(reply.bind(py))?)
        })
        .ok_or_else(|| CompletionError::failed("Python interpreter unavailable"))?
        .map_err(|err| {
            Python::attach(|py| {
                if err.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) {
                    CompletionError::Timeout
                } else {
                    CompletionError::failed(err)
                }
            })
        })
    }
}

#[pyclass(name = "MemoryEngine")]
pub(super) struct PyMemoryEngine(Option<MemoryService>);

impl PyMemoryEngine {
    fn service(&self) -> PyResult<&MemoryService> {
        self.0
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("MemoryH store is closed"))
    }

    fn store(&self) -> PyResult<&MemoryEngine> {
        Ok(self
            .service()?
            .engine()
            .expect("Python MemoryEngine wraps an engine"))
    }

    fn agent_call(
        &self,
        py: Python<'_>,
        operation: Operation,
        required: impl IntoIterator<Item = (&'static str, String)>,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let service = self.service()?;
        let mut args: Map<String, Value> = options
            .map(|opts| pythonize::depythonize(opts.as_any()))
            .transpose()?
            .unwrap_or_default();
        args.extend(
            required
                .into_iter()
                .map(|(k, v)| (k.into(), Value::String(v))),
        );
        let result = py
            .detach(|| service.execute(operation, &args))
            .map_err(service_error)?;
        Ok(pythonize::pythonize(py, &result)?.unbind())
    }
}

fn service_error(error: ServiceError) -> PyErr {
    match error {
        ServiceError::Engine(e) => python_error(e),
        ServiceError::Invalid(msg) => PyValueError::new_err(msg),
        _ => PyRuntimeError::new_err(error.to_string()),
    }
}

// Keep the public keyword-only names, types and defaults together. Check
// unknown keys before extracting values in declaration order, like PyO3.
macro_rules! keyword_args {
    ($method:expr, $args:ident, $($name:ident: $ty:ty = $default:expr),+ $(,)?) => {
        $(let mut $name = None;)+
        for (key, value) in $args.into_iter().flat_map(|d| d.iter()) {
            match key.extract::<&str>()? {
                $(stringify!($name) => $name = Some(value),)+
                other => return Err(PyTypeError::new_err(format!(
                    "MemoryEngine.{}() got an unexpected keyword argument '{other}'", $method
                ))),
            }
        }
        $(let $name: $ty = match &$name {
            Some(value) => argument(stringify!($name), value)?,
            None => $default,
        };)+
    };
}

fn argument<'a, 'py, T: FromPyObject<'a, 'py>>(
    name: &str,
    value: &'a Bound<'py, PyAny>,
) -> PyResult<T> {
    value.extract::<T>().map_err(|error| {
        let error: PyErr = error.into();
        let py = value.py();
        if error.get_type(py).is(py.get_type::<PyTypeError>()) {
            let named = PyTypeError::new_err(format!("argument '{name}': {}", error.value(py)));
            named.set_cause(py, error.cause(py));
            named
        } else {
            error
        }
    })
}

fn storage_options(
    cache_bytes: Option<usize>,
    segment_bytes: Option<u64>,
    vector_storage: &str,
) -> PyResult<Options> {
    let mut storage = Options::default()
        .with_vector_storage(vector_storage.parse().map_err(PyValueError::new_err)?);
    if let Some(size) = cache_bytes {
        storage.cache_bytes = size;
    }
    if let Some(size) = segment_bytes {
        storage.segment_bytes = size;
    }
    Ok(storage)
}

#[pymethods]
impl PyMemoryEngine {
    #[new]
    #[pyo3(
        signature = (path, encoder, reranker, runtime, threads=4, **options),
        text_signature = r#"(path, encoder, reranker, runtime, threads=4, *, callbacks=None, cache_bytes=None, segment_bytes=None, embedding_space=None, embedding_dimension=1024, rerank_family="yuanbao", rerank_concurrency=1, vector_storage="fp32", graph=None)"#
    )]
    fn new(
        py: Python<'_>,
        path: PathBuf,
        encoder: PathBuf,
        reranker: PathBuf,
        runtime: PathBuf,
        threads: usize,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        keyword_args!("__new__", options,
            callbacks: Option<Bound<'_, PyDict>> = None,
            cache_bytes: Option<usize> = None,
            segment_bytes: Option<u64> = None,
            embedding_space: Option<String> = None,
            embedding_dimension: usize = 1024,
            rerank_family: &str = "yuanbao",
            rerank_concurrency: usize = 1,
            vector_storage: &str = "fp32",
            graph: Option<bool> = None,
        );
        let storage = storage_options(cache_bytes, segment_bytes, vector_storage)?;
        if embedding_dimension == 0 {
            return Err(PyValueError::new_err(
                "embedding_dimension must be positive",
            ));
        }
        // An omitted dimension must not override a custom HTTP dimension.
        let explicit_dimension = options
            .map(|opts| opts.contains("embedding_dimension"))
            .transpose()?
            .unwrap_or(false)
            .then_some(embedding_dimension);
        let (yuanbao, probability) = match rerank_family {
            "yuanbao" => (true, false),
            "log_odds" => (false, false),
            "probability" => (false, true),
            _ => {
                return Err(PyValueError::new_err(
                    "expected yuanbao, log_odds or probability",
                ));
            }
        };
        if !(1..=64).contains(&rerank_concurrency) {
            return Err(PyValueError::new_err("rerank_concurrency must be 1..64"));
        }
        let (mut embedding, mut rerank) = (None, None);
        let mut overrides = Vec::new();
        let mut default = None;
        for (key, val) in callbacks.iter().flat_map(|callbacks| callbacks.iter()) {
            let name = key.extract::<String>()?;
            let (resource, callback) = val.extract::<(String, Py<PyAny>)>()?;
            let resource = match resource.as_str() {
                "local_gpu" => ResourceKind::LocalGpu,
                "remote_api" => ResourceKind::RemoteApi,
                _ => return Err(PyValueError::new_err("expected local_gpu or remote_api")),
            };
            if !callback.bind(py).is_callable() {
                return Err(PyValueError::new_err("expected a callable adapter"));
            }
            let adapter = PythonAdapter {
                resource,
                callback,
                marker: embedding_space.clone().unwrap_or_default(),
                dimension: embedding_dimension,
                yuanbao,
                probability,
                concurrency: rerank_concurrency,
            };
            match name.as_str() {
                "embedding" => {
                    if adapter.marker.is_empty() {
                        return Err(PyValueError::new_err(
                            "an embedding callback requires embedding_space. Use memoryh_store.FP16_MARKER only for compatible Qwen FP16 vectors",
                        ));
                    }
                    embedding =
                        Some(std::sync::Arc::new(adapter) as std::sync::Arc<dyn EmbeddingAdapter>)
                }
                "rerank" => {
                    rerank = Some(std::sync::Arc::new(adapter) as std::sync::Arc<dyn RerankAdapter>)
                }
                "default" => default = Some(adapter),
                "plan" => overrides.push((LlmRole::Plan, adapter)),
                "followup" => overrides.push((LlmRole::FollowUp, adapter)),
                "inventory" => overrides.push((LlmRole::Inventory, adapter)),
                "distill" => overrides.push((LlmRole::Distill, adapter)),
                _ => return Err(PyValueError::new_err("unknown LLM role")),
            }
        }
        py.detach(move || {
            if embedding.is_none() && (embedding_space.is_some() || explicit_dimension.is_some()) {
                embedding = embedding_from_env(embedding_space.as_deref(), explicit_dimension)?;
            }
            let mut models = EngineModels::load_with_adapters(
                &encoder, &reranker, &runtime, threads, None, embedding, rerank,
            )?;
            if let Some(enabled) = graph {
                models = models.with_graph(enabled);
            }
            let mut router = models.llm_router().clone();
            if let Some(adapter) = default {
                router = router.with_default(adapter);
            }
            for (role, adapter) in overrides {
                router = router.with_role(role, adapter);
            }
            MemoryEngine::open(path, storage, models.with_llm_router(router))
                .and_then(MemoryService::from_engine)
                .map(|service| Self(Some(service)))
        })
        .map_err(python_error)
    }

    /// Open with the same model selection as the server. If config is omitted,
    /// use MEMORYH_CONFIG, ~/.memoryh/models.toml or the model directory variables.
    #[staticmethod]
    #[pyo3(signature = (path, config=None, **options),
        text_signature = r#"(path, config=None, *, threads=4, cache_bytes=None, segment_bytes=None, vector_storage="fp32", graph=None)"#)]
    fn from_config(
        py: Python<'_>,
        path: PathBuf,
        config: Option<PathBuf>,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        keyword_args!("from_config", options,
            threads: usize = 4,
            cache_bytes: Option<usize> = None,
            segment_bytes: Option<u64> = None,
            vector_storage: &str = "fp32",
            graph: Option<bool> = None,
        );
        let storage = storage_options(cache_bytes, segment_bytes, vector_storage)?;
        py.detach(move || {
            let mut models = EngineModels::from_config(config.as_deref(), threads)?;
            if let Some(enabled) = graph {
                models = models.with_graph(enabled);
            }
            MemoryEngine::open(path, storage, models)
                .and_then(MemoryService::from_engine)
                .map(|service| Self(Some(service)))
        })
        .map_err(python_error)
    }

    /// Save a durable fact. Use request_id for retries and expected_id for guarded edits.
    #[pyo3(signature = (key, body, **options))]
    fn remember(
        &self,
        py: Python<'_>,
        key: String,
        body: String,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        self.agent_call(
            py,
            Operation::Remember,
            [("key", key), ("body", body)],
            options,
        )
    }

    /// Recall a bounded set of records. Accepts namespace, project, top_k and max_chars.
    #[pyo3(signature = (query, **options))]
    fn recall(
        &self,
        py: Python<'_>,
        query: String,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        self.agent_call(py, Operation::Recall, [("query", query)], options)
    }

    /// Atomically apply a list of raw put, replace and retract dictionaries.
    fn apply_mutations(
        &self,
        py: Python<'_>,
        mutations: &Bound<'_, pyo3::types::PyList>,
    ) -> PyResult<Py<PyAny>> {
        let service = self.service()?;
        let items: Value = pythonize::depythonize(mutations.as_any())?;
        let args = Map::from_iter([("mutations".into(), items)]);
        let result = py
            .detach(|| service.execute(Operation::Apply, &args))
            .map_err(service_error)?;
        Ok(pythonize::pythonize(py, &result)?.unbind())
    }

    /// Return an active page of records and the next_after cursor (None at the end).
    #[pyo3(signature = (*, namespace=None, after="", limit=50, tags=None))]
    fn list_memories(
        &self,
        py: Python<'_>,
        namespace: Option<String>,
        after: &str,
        limit: usize,
        tags: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        let service = self.service()?;
        let result = py
            .detach(|| {
                service.list_memories_with_tags(namespace, tags.unwrap_or_default(), after, limit)
            })
            .map_err(service_error)?;
        Ok(pythonize::pythonize(py, &result)?.unbind())
    }

    /// Beta. Browse the derived graph or expand one node, using the same scope as search.
    /// Enable with graph=True at open or set MEMORYH_GRAPH=1 before loading models.
    #[pyo3(signature = (node_id=None, *, after="", limit=100, **scope),
        text_signature = r#"($self, node_id=None, *, after="", limit=100, question_date=None, namespace=None, tags=None, as_of_ms=None)"#)]
    fn graph(
        &self,
        py: Python<'_>,
        node_id: Option<&str>,
        after: &str,
        limit: usize,
        scope: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let (engine, context) = self.scoped_query("graph", scope)?;
        let page = py
            .detach(|| engine.graph(node_id, after, limit, &context))
            .map_err(python_error)?;
        Ok(pythonize::pythonize(py, &page)?.unbind())
    }

    /// Beta. Current originals related by a shared topic or entity, with supporting version IDs.
    #[pyo3(signature = (memory_id, *, limit=10, **scope),
        text_signature = "($self, memory_id, *, limit=10, question_date=None, namespace=None, tags=None, as_of_ms=None)")]
    fn related(
        &self,
        py: Python<'_>,
        memory_id: &str,
        limit: usize,
        scope: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let (engine, context) = self.scoped_query("related", scope)?;
        let records = py
            .detach(|| engine.related(memory_id, limit, &context))
            .map_err(python_error)?;
        Ok(pythonize::pythonize(py, &records)?.unbind())
    }

    /// Rotate the active segment and compact all FP32 vectors into SQ8.
    fn compact_vectors(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let store = self.store()?;
        compaction_stats(
            py,
            py.detach(|| store.compact_vectors())
                .map_err(python_error)?,
        )
    }

    /// Compact sealed segments except for the most recent keep_recent_fp32.
    #[pyo3(signature = (keep_recent_fp32=0))]
    fn compact_sealed_vectors(
        &self,
        py: Python<'_>,
        keep_recent_fp32: usize,
    ) -> PyResult<Py<PyDict>> {
        let store = self.store()?;
        compaction_stats(
            py,
            py.detach(|| store.compact_sealed_vectors(keep_recent_fp32))
                .map_err(python_error)?,
        )
    }
    #[pyo3(signature=(records,*,metadata=None))]
    fn apply(
        &self,
        py: Python<'_>,
        records: Vec<Write>,
        metadata: Option<&Bound<'_, pyo3::types::PyList>>,
    ) -> PyResult<u64> {
        let ops = annotated(records, metadata)?;
        let store = self.store()?;
        py.detach(|| store.apply(&ops)).map_err(python_error)
    }
    #[pyo3(signature=(records,*,metadata=None))]
    fn ingest(
        &self,
        py: Python<'_>,
        records: Vec<Write>,
        metadata: Option<&Bound<'_, pyo3::types::PyList>>,
    ) -> PyResult<u64> {
        let ops = annotated(records, metadata)?;
        let store = self.store()?;
        py.detach(|| store.ingest(&ops)).map_err(python_error)
    }

    fn get_at(&self, py: Python<'_>, key: &str, revision: u64) -> PyResult<Option<Py<PyDict>>> {
        let store = self.store()?;
        py.detach(|| store.get_at(key, revision))
            .map_err(python_error)?
            .map(|r| super::record_dict(py, r))
            .transpose()
    }

    fn history(&self, py: Python<'_>, key: &str) -> PyResult<Vec<(u64, Option<String>)>> {
        let store = self.store()?;
        py.detach(|| {
            store
                .history(key)
                .map(|h| h.into_iter().map(|v| (v.revision, v.id)).collect())
        })
        .map_err(python_error)
    }

    fn retract(&self, py: Python<'_>, key: String, expected_id: String) -> PyResult<u64> {
        let store = self.store()?;
        py.detach(|| store.apply(&[Mutation::Retract { key, expected_id }]))
            .map_err(python_error)
    }
    #[pyo3(
        signature = (question, k=None, **scope),
        text_signature = "($self, question, k=None, *, question_date=None, namespace=None, tags=None, as_of_ms=None)"
    )]
    fn search(
        &self,
        py: Python<'_>,
        question: &str,
        k: Option<usize>,
        scope: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Vec<(String, String, String)>> {
        let (store, context) = self.scoped_query("search", scope)?;
        py.detach(|| {
            store
                .retrieve_profiled_with_context(question, k, &context)
                .map(|result| {
                    result
                        .records
                        .into_iter()
                        .map(|r| (r.memory.id, r.memory.source, r.memory.body))
                        .collect()
                })
        })
        .map_err(python_error)
    }
    /// Budgeted reader evidence with immutable source and anchor IDs.
    #[pyo3(
        signature = (question, k=None, *, hybrid=false, **scope),
        text_signature = "($self, question, k=None, *, question_date=None, hybrid=False, namespace=None, tags=None, as_of_ms=None)"
    )]
    fn search_blocks(
        &self,
        py: Python<'_>,
        question: &str,
        k: Option<usize>,
        hybrid: bool,
        scope: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Vec<Py<PyDict>>> {
        let (store, context) = self.scoped_query("search_blocks", scope)?;
        let mode = if hybrid {
            EvidenceMode::Hybrid
        } else {
            EvidenceMode::OriginalsOnly
        };
        let blocks = py
            .detach(|| {
                store
                    .retrieve_with_options(question, k, &context, mode)
                    .map(|p| p.delivery_blocks)
            })
            .map_err(python_error)?;
        blocks
            .into_iter()
            .map(|block| {
                let row = PyDict::new(py);
                row.set_item("text", block.text)?;
                row.set_item("anchor_ids", block.anchor_ids)?;
                row.set_item("source_ids", block.source_ids)?;
                if let Some(lines) = block.line_sources {
                    row.set_item("line_sources", lines)?;
                }
                Ok(row.unbind())
            })
            .collect()
    }
    fn close(&mut self, py: Python<'_>) {
        py.detach(|| drop(self.0.take()));
    }
}

impl PyMemoryEngine {
    fn scoped_query(
        &self,
        method: &str,
        scope: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<(&MemoryEngine, QueryContext)> {
        keyword_args!(method, scope,
            question_date: Option<&str> = None,
            namespace: Option<String> = None,
            tags: Option<Vec<String>> = None,
            as_of_ms: Option<i64> = None,
        );
        let store = self.store()?;
        let question_date = question_date
            .map(|s| {
                parse_question_date(s).ok_or_else(|| {
                    PyValueError::new_err("invalid question_date, expected YYYY-MM-DD")
                })
            })
            .transpose()?;
        let context = QueryContext {
            question_date,
            filter: crate::MemoryFilter {
                namespace,
                tags: tags.unwrap_or_default(),
            },
            as_of_ms,
            ..Default::default()
        };
        Ok((store, context))
    }
}

impl Drop for PyMemoryEngine {
    fn drop(&mut self) {
        // A distillation callback may be waiting on the GIL while the worker joins.
        if self.0.is_some()
            && Python::try_attach(|py| self.close(py)).is_none()
            && let Some(store) = self.0.take()
        {
            std::thread::spawn(move || drop(store));
        }
    }
}
