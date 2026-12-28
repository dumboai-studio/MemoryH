//! One document embedding and a short rerank pass. No query planning,
//! generated summaries, neighbor expansion or additional model is needed.
use super::{MemoryEngine, QueryContext, RecomputeOptions};
use crate::{MemoryFilter, Query, Record, Result, RetrievalIndex};

impl MemoryEngine {
    pub(crate) fn similar_originals(
        &self,
        index: &RetrievalIndex,
        body: &str,
        filter: &MemoryFilter,
        cached: &mut Option<Vec<f32>>,
    ) -> Result<Vec<Record>> {
        if !index.has_vectors(filter) {
            return Ok(Vec::new());
        }
        let _foreground = self.models.foreground();
        let text = self.models.encoder.index_body(body)?;
        let embedding = match cached.as_ref() {
            Some(vector) => vector,
            None => cached.insert(self.models.encoder.embed(&[&text])?.remove(0)),
        };
        // Use the same live context as search after a preceding turn changes.
        let context = QueryContext {
            filter: filter.clone(),
            ..Default::default()
        };
        let index = index.for_query(&context, None);
        let recomputer = self.recomputer();
        let pool = index.candidates_with_recompute(
            &[Query {
                text: body,
                embedding: Some(embedding),
            }],
            self.scann.library.options,
            &self.scann.current(),
            filter,
            RecomputeOptions {
                max_recompute: 0,
                ..self.models.recompute
            },
            |ids, batch| recomputer.resolve(&index, &self.store, ids, batch),
        )?;
        // Cosine is a screening threshold, never permission to discard a fact.
        let threshold = if self.models.yuanbao { 0.80 } else { 0.92 };
        let candidates: Vec<_> = pool.lanes[0]
            .vector
            .iter()
            .filter(|hit| hit.score >= threshold)
            .take(12)
            .collect();
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let ids: Vec<_> = candidates.iter().map(|hit| hit.id.clone()).collect();
        let records = self.store.recalled_records(&ids)?;
        let pairs: Vec<_> = (0..records.len()).map(|i| (body, i)).collect();
        let scores = self.models.reranker.score_timed(
            &pairs,
            |i| &records[i].memory.body,
            None,
            &[],
            &mut Default::default(),
            &mut Default::default(),
        )?;
        // Only calibrated rankers have a meaningful absolute log-odds scale.
        let mut ranked: Vec<_> = records
            .into_iter()
            .zip(scores)
            .enumerate()
            .filter(|(_, (_, score))| !self.models.yuanbao || *score >= 1.0)
            .collect();
        ranked.sort_by(|(i, (_, a)), (j, (_, b))| b.total_cmp(a).then(i.cmp(j)));
        Ok(ranked
            .into_iter()
            .take(3)
            .map(|(_, (record, _))| record)
            .collect())
    }
}
