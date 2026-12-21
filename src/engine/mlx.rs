//! Local MLX adapters. One private, persistent child shares Metal across both roles.
//! Tokenization, windowing, scheduling and storage remain in the Rust engine.
use super::{
    DenseEncoder, EmbeddingAdapter, RerankAdapter, RerankBatch, adapters,
    llm::ResourceKind,
    yuanbao::{self, MEMORY_INSTRUCTION, Preparer},
};
use crate::{Result, inference::inference_error};
use serde::de::DeserializeOwned;
use std::{
    io::{BufRead, BufReader, Write},
    os::{fd::OwnedFd, unix::net::UnixStream},
    path::Path,
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    time::Duration,
};
use tokenizers::Tokenizer;

const WORKER: &str = concat!(
    include_str!("../../scripts/model_weights.py"),
    "\n",
    include_str!("mlx.py")
);

pub struct Adapters {
    pub embedding: Option<Arc<dyn EmbeddingAdapter>>,
    pub rerank: Option<Arc<dyn RerankAdapter>>,
}

/// Load only the requested checkpoints. Validate both before opening the data directory.
pub fn load(python: &Path, embedding: Option<&Path>, rerank: Option<&Path>) -> Result<Adapters> {
    let tokenizer = embedding.map(DenseEncoder::tokenizer).transpose()?;
    let prompt = rerank
        .map(|dir| Preparer::load(dir, MEMORY_INSTRUCTION))
        .transpose()?;
    let (stream, pipe) = UnixStream::pair()?;
    stream.set_read_timeout(Some(adapters::TIMEOUT))?;
    let mut command = Command::new(python);
    command
        .args(["-I", "-B", "-u", "-c", WORKER])
        .arg(embedding.unwrap_or(Path::new("")))
        .arg(rerank.unwrap_or(Path::new("")));
    if let Some((p, _, _)) = &prompt {
        command.args(p.decision_ids()?.map(|id| id.to_string()));
    }
    let child = command
        .stdin(Stdio::from(OwnedFd::from(pipe.try_clone()?)))
        .stdout(Stdio::from(OwnedFd::from(pipe)))
        .spawn()
        .map_err(|e| {
            inference_error(format!(
                "cannot start MLX with {}: {e}. Run memoryh-server setup mlx",
                python.display()
            ))
        })?;
    drop(command);
    let mut worker = Worker {
        child,
        io: BufReader::new(stream),
    };
    worker.read::<bool>()?;
    let shared = Arc::new(Mutex::new(worker));
    Ok(Adapters {
        embedding: tokenizer.map(|(t, _)| Arc::new(Encoder(t, shared.clone())) as _),
        rerank: prompt.map(|(p, _, _)| Arc::new(Ranker(p, shared)) as _),
    })
}

struct Worker {
    child: Child,
    io: BufReader<UnixStream>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Worker {
    fn read<T: DeserializeOwned>(&mut self) -> Result<T> {
        let mut line = String::new();
        if self.io.read_line(&mut line)? == 0 {
            return Err(inference_error(
                "MLX worker exited. Check stderr and run memoryh-server setup mlx",
            ));
        }
        if line.starts_with('{') {
            return Err(inference_error(format!("MLX: {}", line.trim())));
        }
        serde_json::from_str(&line).map_err(inference_error)
    }

    fn run<T: DeserializeOwned>(
        &mut self,
        task: &str,
        ids: &[Vec<u32>],
        timeout: Duration,
    ) -> Result<Vec<T>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        if ids.iter().any(Vec::is_empty) {
            return Err(inference_error("empty MLX token sequence"));
        }
        let mut message = serde_json::to_vec(&(task, ids)).map_err(inference_error)?;
        message.push(b'\n');
        let stream = self.io.get_mut();
        stream.set_write_timeout(Some(timeout))?;
        stream.set_read_timeout(Some(timeout))?;
        // Never let a late reply after a timeout get attributed to a new batch.
        let result = stream
            .write_all(&message)
            .map_err(Into::into)
            .and_then(|_| self.read::<Vec<T>>())
            .and_then(|rows| {
                if rows.len() != ids.len() {
                    return Err(inference_error("MLX row count mismatch"));
                }
                Ok(rows)
            });
        if result.is_err() {
            let _ = self.child.kill();
        }
        result
    }
}

struct Encoder(Tokenizer, Arc<Mutex<Worker>>);
impl EmbeddingAdapter for Encoder {
    fn resource_kind(&self) -> ResourceKind {
        ResourceKind::LocalGpu
    }
    fn marker(&self) -> &str {
        "qwen3-embedding-0.6b-mlx-bf16-standalone-v1"
    }
    fn embed(&self, texts: &[&str], timeout: Duration) -> Result<Vec<Vec<f32>>> {
        let rows = self
            .0
            .encode_batch(texts.to_vec(), true)
            .map_err(inference_error)?
            .into_iter()
            .map(|e| e.get_ids().to_vec())
            .collect::<Vec<_>>();
        self.1.lock().unwrap().run("embed", &rows, timeout)
    }
}

struct Ranker(Preparer, Arc<Mutex<Worker>>);
impl RerankAdapter for Ranker {
    fn resource_kind(&self) -> ResourceKind {
        ResourceKind::LocalGpu
    }
    fn is_yuanbao(&self) -> bool {
        true
    }
    fn score(
        &self,
        instruction: &str,
        pairs: &[(&str, &str)],
        timeout: Duration,
    ) -> Result<Vec<f32>> {
        adapters::score_pairs(self, instruction, pairs, timeout)
    }
    fn score_batch(
        &self,
        instruction: &str,
        batch: RerankBatch<'_, '_>,
        timeout: Duration,
    ) -> Result<Vec<f32>> {
        let prepared = self.0.prepare(
            instruction,
            batch.keywords,
            batch.pairs,
            batch.document,
            batch.cache,
        )?;
        batch
            .whole_documents
            .set(prepared.whole_documents(batch.pairs.len()));
        batch.extra_windows.set(prepared.extra_owners.len());
        let scores = self
            .1
            .lock()
            .unwrap()
            .run("rerank", &prepared.prompts(), timeout)?;
        Ok(yuanbao::pool(scores, &prepared.extra_owners))
    }
}
