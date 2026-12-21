//! In-process MLX inference for the pinned BF16 Qwen3 and Yuanbao models.
mod native;

use super::{
    DenseEncoder, EmbeddingAdapter, RerankAdapter, RerankBatch, adapters,
    encoder::DIMENSION,
    llm::ResourceKind,
    yuanbao::{self, MEMORY_INSTRUCTION, Preparer},
};
use crate::{Result, inference::inference_error};
use native::Model;
use ring::digest::{Context, SHA256};
use std::{
    io::Read,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};
use tokenizers::Tokenizer;

pub struct Adapters {
    pub embedding: Option<Arc<dyn EmbeddingAdapter>>,
    pub rerank: Option<Arc<dyn RerankAdapter>>,
}

// The embedding space and native model layout both depend on these exact files,
// including when the user supplies a custom directory instead of running setup.
fn verify(dir: &Path, role: &str) -> Result<()> {
    let mut buffer = vec![0; 128 * 1024];
    for line in include_str!("../../scripts/model-weights.sha256").lines() {
        let (expected, path) = line.split_once("  ").unwrap();
        let Some(file) = path.strip_prefix(role) else {
            continue;
        };
        let path = dir.join(file);
        let mut hash = Context::new(&SHA256);
        let mut input = std::fs::File::open(&path)
            .map_err(|e| inference_error(format!("{}: {e}", path.display())))?;
        loop {
            let n = input.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            hash.update(&buffer[..n]);
        }
        let actual: String = hash
            .finish()
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if actual != expected {
            return Err(inference_error(format!(
                "unexpected MLX checkpoint: {}",
                path.display()
            )));
        }
    }
    Ok(())
}

pub fn load(lib: &Path, embedding: Option<&Path>, rerank: Option<&Path>) -> Result<Adapters> {
    let mut models = Adapters {
        embedding: None,
        rerank: None,
    };
    if let Some(dir) = embedding {
        verify(dir, "qwen/")?;
        let (tokenizer, _) = DenseEncoder::tokenizer(dir)?;
        let model = Model::open(lib, &dir.join("model.safetensors"), None)?;
        models.embedding = Some(Arc::new(Encoder(tokenizer, model)));
    }
    if let Some(dir) = rerank {
        verify(dir, "yuanbao/")?;
        let (prompt, _, _) = Preparer::load(dir, MEMORY_INSTRUCTION)?;
        let model = Model::open(
            lib,
            &dir.join("model.safetensors"),
            Some(prompt.decision_ids()?),
        )?;
        models.rerank = Some(Arc::new(Ranker(prompt, model)));
    }
    Ok(models)
}

impl Model {
    fn run(
        &self,
        rows: &[Vec<u32>],
        timeout: Duration,
        mut store: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        let start = Instant::now();
        let check_deadline = || {
            if start.elapsed() >= timeout {
                return Err(inference_error("MLX inference timed out"));
            }
            Ok(())
        };
        if rows.iter().any(Vec::is_empty) {
            return Err(inference_error("empty MLX token sequence"));
        }
        // Group similar lengths. Bound padded activations to 4096 tokens
        // and restore original order before pooling split documents.
        let mut order: Vec<_> = (0..rows.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(rows[i].len()));
        let mut rest = order.as_slice();
        while let Some(&first) = rest.first() {
            let width = rows[first].len();
            let (indices, next) = rest.split_at((4096 / width).clamp(1, 32).min(rest.len()));
            // A Metal command already in flight runs to completion.
            check_deadline()?;
            let values = self.batch(rows, indices, width)?;
            check_deadline()?;
            for (&index, value) in indices.iter().zip(values.chunks_exact(self.width)) {
                store(index, value);
            }
            rest = next;
        }
        Ok(())
    }
}

struct Encoder(Tokenizer, Model);
impl EmbeddingAdapter for Encoder {
    fn resource_kind(&self) -> ResourceKind {
        ResourceKind::LocalGpu
    }
    fn marker(&self) -> &str {
        "qwen3-embedding-0.6b-mlx-bf16-standalone-v1"
    }
    fn embed(&self, texts: &[&str], timeout: Duration) -> Result<Vec<Vec<f32>>> {
        let rows: Vec<_> = self
            .0
            .encode_batch(texts.to_vec(), true)
            .map_err(inference_error)?
            .into_iter()
            .map(|e| e.get_ids().to_vec())
            .collect();
        let mut vectors = vec![Vec::new(); rows.len()];
        self.1.run(&rows, timeout, |i, v| vectors[i] = v.to_vec())?;
        Ok(vectors)
    }
}

struct Ranker(Preparer, Model);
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
        let prompts = prepared.prompts();
        let mut scores = vec![0.; prompts.len()];
        self.1.run(&prompts, timeout, |i, v| scores[i] = v[0])?;
        Ok(yuanbao::pool(scores, &prepared.extra_owners))
    }
}

#[test]
#[ignore = "requires memoryh-server setup mlx and MEMORYH_MODEL_DIR on Apple Silicon"]
fn native_mlx_preserves_bf16_retrieval_and_batch_order() -> Result<()> {
    let root = std::path::PathBuf::from(std::env::var_os("MEMORYH_MODEL_DIR").unwrap());
    let models = load(
        &root.join("mlx-native/libmemoryh-mlx-ffi.dylib"),
        Some(&root.join("qwen")),
        Some(&root.join("yuanbao")),
    )?;
    let encoder = models.embedding.unwrap();
    let ranker = models.rerank.unwrap();
    let query = "支付按钮被手势条遮住怎么处理？";
    let relevant = "移动端更新后，支付按钮被底部导航条挡住了。";
    let other = "我不喝咖啡。";
    // Cross the row limit with mixed lengths and a duplicate in the final batch.
    let mut rows = vec![other; 34];
    rows[1] = relevant;
    rows[2] = query;
    let vectors = encoder.embed(&rows, adapters::TIMEOUT)?;
    let dot = |i: usize, j: usize| {
        vectors[i]
            .iter()
            .zip(&vectors[j])
            .map(|(x, y)| x * y)
            .sum::<f32>()
    };
    assert_eq!(vectors.len(), rows.len());
    assert_eq!(vectors[0].len(), DIMENSION);
    assert!((dot(0, 0) - 1.).abs() < 1e-4);
    assert!(dot(0, 33) > 0.999);
    assert!(dot(2, 1) > dot(2, 0));
    let scores = ranker.score(
        MEMORY_INSTRUCTION,
        &[(query, other), (query, relevant)],
        adapters::TIMEOUT,
    )?;
    // Previous MLX-LM BF16 scores, allowing for different Metal kernels.
    assert!((scores[0] + 11.12).abs() < 0.5);
    assert!((scores[1] - 5.56).abs() < 0.5);
    Ok(())
}
