//! Thin Node-API binding. All storage and inference work runs on libuv workers.
use memoryh::{
    Options, Store, VectorStorage,
    agent::{MemoryService, Operation, ServiceError},
    engine::{EngineModels, MemoryEngine},
};
use napi::{
    Env, Error, Result, ScopedTask, Status, Task,
    bindgen_prelude::{AsyncTask, Unknown},
};
use napi_derive::napi;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::{path::PathBuf, sync::Arc};

fn invalid(error: impl ToString) -> Error {
    Error::new(Status::InvalidArg, error.to_string())
}

fn failure(error: impl ToString) -> Error {
    Error::from_reason(error.to_string())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenOptions {
    mode: Option<String>,
    config: Option<PathBuf>,
    threads: Option<usize>,
    graph: Option<bool>,
    namespace: Option<String>,
    vector_storage: Option<VectorStorage>,
    cache_bytes: Option<usize>,
    segment_bytes: Option<u64>,
}

pub struct Open {
    path: PathBuf,
    options: OpenOptions,
}

#[napi]
pub fn open(path: String, options: Value) -> Result<AsyncTask<Open>> {
    if path.is_empty() {
        return Err(invalid("path must not be empty"));
    }
    let options = serde_json::from_value(options).map_err(invalid)?;
    Ok(AsyncTask::new(Open {
        path: path.into(),
        options,
    }))
}

impl Task for Open {
    type Output = MemoryService;
    type JsValue = Handle;

    fn compute(&mut self) -> Result<MemoryService> {
        let o = &mut self.options;
        if o.namespace.as_deref() == Some("") {
            return Err(invalid("namespace must not be empty"));
        }
        let defaults = Options::default();
        let options = Options {
            vector_storage: o.vector_storage.unwrap_or(defaults.vector_storage),
            cache_bytes: o.cache_bytes.unwrap_or(defaults.cache_bytes),
            segment_bytes: o.segment_bytes.unwrap_or(defaults.segment_bytes),
        };
        let memory = match o.mode.as_deref().unwrap_or("store") {
            "store" => {
                if o.config.is_some() || o.threads.is_some() {
                    return Err(invalid("config and threads require engine mode"));
                }
                if o.graph == Some(true) {
                    return Err(invalid("Graph Beta requires engine mode"));
                }
                MemoryService::from_store(Store::open(&self.path, options).map_err(failure)?)
            }
            "engine" => {
                let threads = o.threads.unwrap_or(4);
                if threads == 0 {
                    return Err(invalid("threads must be positive"));
                }
                let mut models =
                    EngineModels::from_config(o.config.as_deref(), threads).map_err(failure)?;
                if let Some(enabled) = o.graph {
                    models = models.with_graph(enabled);
                }
                let engine = MemoryEngine::open(&self.path, options, models).map_err(failure)?;
                MemoryService::from_engine(engine).map_err(failure)?
            }
            _ => return Err(invalid("mode must be store or engine")),
        };
        Ok(memory.with_namespace(o.namespace.take()))
    }

    fn resolve(&mut self, _: Env, memory: MemoryService) -> Result<Handle> {
        Ok(Handle {
            memory: Some(Arc::new(memory)),
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Page {
    namespace: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    after: Option<String>,
    limit: Option<usize>,
}

enum Command {
    Execute(Operation, Map<String, Value>),
    List(Page),
    Graph(Map<String, Value>),
    Related(Map<String, Value>),
    Close,
}

#[napi]
pub struct Handle {
    memory: Option<Arc<MemoryService>>,
}

#[napi]
impl Handle {
    #[napi]
    pub fn call(&self, name: String, args: Value) -> Result<AsyncTask<Work>> {
        let command = if name == "list" {
            Command::List(serde_json::from_value(args).map_err(invalid)?)
        } else {
            let Value::Object(args) = args else {
                return Err(invalid("expected an argument object"));
            };
            match name.as_str() {
                "graph" => Command::Graph(args),
                "related" => Command::Related(args),
                _ => {
                    let op =
                        Operation::from_name(&name).ok_or_else(|| invalid("unknown operation"))?;
                    Command::Execute(op, args)
                }
            }
        };
        Ok(AsyncTask::new(Work {
            memory: self.memory.clone(),
            command,
        }))
    }

    #[napi]
    pub fn close(&mut self) -> AsyncTask<Work> {
        AsyncTask::new(Work {
            memory: self.memory.take(),
            command: Command::Close,
        })
    }
}

pub struct Work {
    memory: Option<Arc<MemoryService>>,
    command: Command,
}

impl<'env> ScopedTask<'env> for Work {
    type Output = Value;
    type JsValue = Unknown<'env>;

    fn compute(&mut self) -> Result<Value> {
        // Release the handle here, including the final engine shutdown on close.
        let memory = self
            .memory
            .take()
            .ok_or_else(|| failure("MemoryH is closed"))?;
        match &self.command {
            Command::Execute(op, args) => memory.execute(*op, args),
            Command::Graph(args) => memory.graph(args),
            Command::Related(args) => memory.related(args),
            Command::List(page) => memory.list_memories_with_tags(
                page.namespace.clone(),
                page.tags.clone(),
                page.after.as_deref().unwrap_or(""),
                page.limit.unwrap_or(50),
            ),
            Command::Close => return Ok(Value::Null),
        }
        .map_err(|e| match e {
            ServiceError::Invalid(_) | ServiceError::Engine(memoryh::Error::InvalidQuery(_)) => {
                invalid(e)
            }
            _ => failure(e),
        })
    }

    fn resolve(&mut self, env: &'env Env, output: Value) -> Result<Self::JsValue> {
        env.to_js_value(&output)
    }
}
