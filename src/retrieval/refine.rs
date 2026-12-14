//! Coordinate neural refinement after lexical and vector recall have both run.
use super::{RecallHit, RecomputeOptions, dot, rows};
use crate::Result;
use std::{
    collections::{BinaryHeap, HashMap, HashSet},
    sync::Arc,
    time::Instant,
};

const CONTEXT_BATCH: usize = 128;

#[derive(Default)]
pub(super) struct ScoredBatch<'a> {
    // FP32, SQ8 with refinement disabled, and partitioned search results.
    pub hits: Vec<Vec<RecallHit>>,
    // Exact-scan SQ8 lanes retain their intervals instead of ranked hits.
    // A partitioned search may fall back to a scan for just some variants.
    pub pools: Vec<Vec<rows::Candidate<'a>>>,
}

#[derive(Clone, Copy)]
pub(super) struct Refinement {
    pub limit: usize,
    pub options: RecomputeOptions,
}

impl Refinement {
    /// Merge a disjoint exact lane into the stable winners. Retaining K after
    /// each batch keeps memory bounded even for a broad scope change.
    fn merge(
        self,
        hits: &mut [Vec<RecallHit>],
        queries: &[&[f32]],
        exact: &HashMap<String, Arc<Vec<f32>>>,
        ceilings: Option<&[f32]>,
    ) {
        for (i, (lane, q)) in hits.iter_mut().zip(queries).enumerate() {
            let ceiling = ceilings.map_or(f32::INFINITY, |scores| scores[i]);
            lane.extend(exact.iter().map(|(id, vector)| RecallHit {
                id: id.clone(),
                score: f64::from(dot(q, vector).min(ceiling)),
            }));
            if lane.len() > self.limit {
                lane.select_nth_unstable_by(self.limit, rank);
                lane.truncate(self.limit);
            }
            lane.sort_unstable_by(rank);
        }
    }

    /// Old contextual scores have no usable residual bound. Score changed
    /// visible inputs independently, even without any keyword or vector hit.
    /// Try keyword hits first when they could fill K. The remaining originals
    /// can only be skipped if *all* variants already saturate cosine and the
    /// smallest remaining ID loses the tie break.
    pub fn score_scoped<'a>(
        self,
        queries: &[&[f32]],
        keywords: &[Vec<RecallHit>],
        rows: impl ExactSizeIterator<Item = (&'a str, Option<&'a [f32]>)>,
        mut resolve: impl FnMut(&[&str]) -> Result<HashMap<String, Arc<Vec<f32>>>>,
    ) -> Result<(Vec<Vec<RecallHit>>, usize)> {
        if self.limit == 0 {
            return Ok((vec![Vec::new(); queries.len()], 0));
        }
        // Only exact scores may prove saturation. A normalized FP32 query
        // can score slightly above 1 against itself. Apply the same ceiling
        // to the warm and cold paths to keep their tie breaks identical.
        let ceilings: Vec<_> = queries.iter().map(|q| dot(q, q).max(1.)).collect();
        let mut heaps: Vec<_> = queries.iter().map(|_| BinaryHeap::new()).collect();
        let mut pending = Vec::new();
        let total = rows.len();
        for (id, vector) in rows {
            // Read each cell once. A concurrent fill may resolve a pending
            // input, but it can neither skip a document nor score it twice.
            if let Some(v) = vector {
                for ((heap, q), &ceiling) in heaps.iter_mut().zip(queries).zip(&ceilings) {
                    rows::Neighbor::observe(heap, self.limit, id, dot(q, v).min(ceiling));
                }
            } else {
                pending.push(id);
            }
        }
        let mut hits: Vec<_> = heaps.into_iter().map(rows::Neighbor::into_hits).collect();
        if pending.is_empty() {
            return Ok((hits, total));
        }
        let ready = total - pending.len();
        let ids = pending.into_iter();
        let priority = if ids.len() > self.limit && self.limit <= CONTEXT_BATCH {
            keywords
                .iter()
                .flatten()
                .map(|h| h.id.as_str())
                .collect::<HashSet<_>>()
        } else {
            HashSet::new()
        };
        let (mut first, mut rest): (Vec<_>, Vec<_>) = ids.partition(|id| priority.contains(id));
        if first.len() < self.limit {
            rest.append(&mut first);
        }
        rest.sort_unstable();
        let mut count = 0;
        for batch in first
            .chunks(CONTEXT_BATCH)
            .chain(rest.chunks(CONTEXT_BATCH))
        {
            if count >= first.len()
                && hits.iter().zip(&ceilings).all(|(lane, &ceiling)| {
                    let ceiling = f64::from(ceiling);
                    lane.len() == self.limit
                        && lane.last().is_some_and(|last| {
                            last.score == ceiling && last.id.as_str() < batch[0]
                        })
                })
            {
                break;
            }
            let exact = resolve(batch)?;
            if batch.iter().any(|&id| !exact.contains_key(id)) {
                return Err(crate::Error::InvalidQuery(
                    "missing visible-context embedding".into(),
                ));
            }
            self.merge(&mut hits, queries, &exact, Some(&ceilings));
            count += batch.len();
        }
        Ok((hits, ready + count))
    }

    pub fn finish<'a>(
        self,
        batch: ScoredBatch<'a>,
        queries: &[&[f32]],
        scoped: &'a [Vec<RecallHit>],
        mut recompute: impl FnMut(&[&str]) -> Result<HashMap<String, Arc<Vec<f32>>>>,
    ) -> Result<(Vec<Vec<RecallHit>>, super::rows::RecomputeStats)> {
        let ScoredBatch {
            mut hits,
            mut pools,
        } = batch;
        for (i, exact) in scoped.iter().enumerate() {
            if let Some(pool) = pools.get_mut(i).filter(|pool| !pool.is_empty()) {
                pool.extend(exact.iter().map(|h| rows::Candidate {
                    id: &h.id,
                    score: h.score as f32,
                    band: 0.,
                    exact: true,
                }));
            } else {
                hits[i].extend_from_slice(exact);
                hits[i].sort_unstable_by(rank);
            }
        }
        for pool in &mut pools {
            pool.sort_unstable_by(rows::Candidate::cmp_rank);
        }
        let uncertain = rows::select_uncertain_ids(&pools, self.limit, self.options);
        // Allow demoted hits to be replaced, including when a scoped score
        // displaced a previously stable winner at the edge of the lane.
        let keep = self.limit.saturating_add(uncertain.len());
        for (lane, pool) in hits.iter_mut().zip(pools) {
            lane.extend(pool.into_iter().take(keep).map(|c| RecallHit {
                id: c.id.to_owned(),
                score: f64::from(c.score),
            }));
        }
        let mut stats = super::rows::RecomputeStats::default();
        let ids = uncertain;
        if !ids.is_empty() {
            let now = Instant::now();
            let exact = recompute(&ids)?;
            stats.elapsed = now.elapsed();
            stats.recomputed = exact.len();
            for lane in &mut hits {
                lane.retain(|hit| !exact.contains_key(&hit.id));
            }
            self.merge(&mut hits, queries, &exact, None);
        }
        for lane in &mut hits {
            lane.truncate(self.limit);
        }
        Ok((hits, stats))
    }
}

fn rank(a: &RecallHit, b: &RecallHit) -> std::cmp::Ordering {
    b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id))
}
