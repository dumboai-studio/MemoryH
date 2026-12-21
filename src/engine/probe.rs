//! Whole-question work that can finish while the planner is generating a split.
use super::*;
use crate::retrieval::RecallPool;

pub(super) const SIZE: usize = 16;

pub(super) struct Probe {
    pub pool: RecallPool,
    pub recall: Duration,
}

impl Probe {
    pub fn run(
        engine: &MemoryEngine,
        read: &distilled::ReadSnapshot,
        question: &str,
        vector: &[f32],
        scoring: &mut ScoreStats,
        memo: &mut scorer::ScoreMemo,
    ) -> Result<Self> {
        let start = Instant::now();
        let pool = read.recall_raw(&[Query {
            text: question,
            embedding: Some(vector),
        }])?;
        // When planning and ranking share the GPU, a candidate set that already
        // fits a single device wave gains no scheduling slot from a second forward.
        let min_candidates = if engine.models.gpu_ranker()
            && engine
                .models
                .splitter
                .router
                .adapter(llm::LlmRole::Plan)
                .resource_kind()
                == llm::ResourceKind::LocalGpu
        {
            SIZE.max(ggml::budgets()?.0)
        } else {
            SIZE
        };
        if pool.ids.len() <= min_candidates {
            return Ok(Self {
                pool,
                recall: start.elapsed(),
            });
        }
        let order = gated_order(&pool.ids, &pool.lanes, true);
        let mut ids: Vec<_> = order
            .iter()
            .take(SIZE)
            .map(|&i| pool.ids[i].clone())
            .collect();
        ids.sort_unstable();
        let records = read.records(&ids, &Default::default())?;
        let recall = start.elapsed();
        let indices: Vec<_> = (0..records.len()).collect();
        // Memoize only exact model inputs. The plan may add keywords,
        // neighbours or summaries, changing both admission and passages.
        // Failures here are retried by the authoritative scoring wave.
        let _ = score_originals(
            engine,
            read.context,
            question,
            &records,
            &indices,
            scoring,
            memo,
        );
        Ok(Self { pool, recall })
    }
}

fn score_originals(
    engine: &MemoryEngine,
    context: &QueryContext,
    question: &str,
    records: &[Record],
    indices: &[usize],
    scoring: &mut ScoreStats,
    memo: &mut scorer::ScoreMemo,
) -> Result<Vec<f32>> {
    let turns = evidence::turn_map(records);
    let mut keys = Vec::with_capacity(indices.len());
    let mut docs = Vec::with_capacity(indices.len());
    for &i in indices {
        let r = &records[i];
        let adjacent = evidence::neighbors(r, false, &turns);
        keys.push(yuanbao::DocKey::for_record(context, r, &adjacent));
        docs.push(evidence::passage(context, r, &adjacent));
    }
    let asked = context.query(question);
    let pairs: Vec<_> = (0..docs.len()).map(|i| (asked.as_str(), i)).collect();
    engine.models.reranker.score_timed(
        &pairs,
        |i| &docs[i],
        Some((&engine.token_cache, &keys)),
        &[],
        scoring,
        memo,
    )
}

pub(super) struct WholeQuestionWork<'a> {
    pub vector: Option<&'a [f32]>,
    pub probe: Option<Probe>,
    pub scoring: ScoreStats,
    pub memo: scorer::ScoreMemo,
}

/// Search the original question when planning is disabled or unavailable.
pub(super) fn whole_question(
    engine: &MemoryEngine,
    read: &distilled::ReadSnapshot,
    question: &str,
    k: usize,
    work: WholeQuestionWork<'_>,
    mut profile: SearchProfile,
) -> Result<SearchProfile> {
    let WholeQuestionWork {
        vector,
        probe,
        mut scoring,
        mut memo,
    } = work;
    let start = Instant::now();
    profile.probe_pairs = scoring.pairs;
    profile.variants = crate::query_variants(question)
        .into_iter()
        .map(str::to_owned)
        .collect();
    let queries: Vec<_> = profile
        .variants
        .iter()
        .enumerate()
        .map(|(i, text)| Query {
            text,
            embedding: if i == 0 { vector } else { None },
        })
        .collect();
    let recall = |queries: &[Query]| read.recall_raw(queries);
    let mut pool = if let Some(probe) = probe {
        profile.recall = probe.recall;
        let mut pool = probe.pool;
        if queries.len() > 1 {
            let other = recall(&queries[1..])?;
            pool.ids.extend(other.ids);
            pool.ids.sort_unstable();
            pool.ids.dedup();
            pool.lanes.extend(other.lanes);
            pool.vector_time += other.vector_time;
            pool.recomputed_vectors += other.recomputed_vectors;
            pool.scoped_vectors += other.scoped_vectors;
            pool.recompute_time += other.recompute_time;
        }
        pool
    } else {
        recall(&queries)?
    };
    pool.ids = fusion_order(&pool.ids, &pool.lanes)
        .into_iter()
        .map(|i| pool.ids[i].clone())
        .collect::<Vec<_>>();
    let records = read.materialize(&mut pool, &Default::default())?;
    profile.candidate_count = records.len();
    profile.recall_lanes = pool.lanes;
    profile.vector = pool.vector_time;
    profile.recomputed_vectors = pool.recomputed_vectors;
    profile.scoped_vectors = pool.scoped_vectors;
    profile.recompute_time = pool.recompute_time;
    profile.recall += start.elapsed();

    let start = Instant::now();
    let limit = if engine.models.yuanbao {
        engine.models.main_budget.ceiling
    } else {
        records.len()
    };
    // Fusion decides the budget even when the probe saw a different
    // subset. ScoreMemo reuses only passages rendered with the same context.
    let admitted: Vec<_> = (0..records.len().min(limit)).collect();
    let scored = score_originals(
        engine,
        read.context,
        question,
        &records,
        &admitted,
        &mut scoring,
        &mut memo,
    );
    // Preserve best-effort retrieval during a planner outage. A deliberately
    // unplanned query still requires the configured reranker to work.
    let scores = match scored {
        Err(_) if profile.planner_fallback.is_some() => Vec::new(),
        result => result?,
    };
    profile.probe_accepted = !scores.is_empty() && scoring.memo_hits > 0;
    profile.first_pass_rerank_calls =
        usize::from(profile.probe_pairs > 0) + usize::from(scoring.pairs > profile.probe_pairs);
    let scores: HashMap<_, _> = records
        .iter()
        .zip(scores)
        .map(|(r, s)| (r.memory.id.clone(), s))
        .collect();
    // A stable sort preserves reciprocal-rank fusion for ties and unscored rows.
    let mut records = records;
    records.sort_by(|a, b| {
        let score = |r: &Record| {
            scores
                .get(&r.memory.id)
                .copied()
                .unwrap_or(f32::NEG_INFINITY)
        };
        score(b).total_cmp(&score(a))
    });
    profile.direct_pairs = scores.len();
    profile.scored_pairs = scoring.pairs;
    profile.extra_window_pairs = scoring.extra_windows;
    profile.model_scoring = scoring.elapsed;
    profile.rerank = start.elapsed();
    profile.ranked_ids = records.iter().map(|r| r.memory.id.clone()).collect();
    records.truncate(k);
    let start = Instant::now();
    profile.delivery_blocks = delivery::Delivery {
        core_anchors: 0,
        heads: read.heads,
        source_heads: read.source_heads,
        context: read.context,
        sources: &Default::default(),
        budget: engine.models.delivery_tokens,
        tokenizer: engine.models.card_tokenizer.as_ref(),
    }
    .build(
        &records,
        &(0..records.len()).collect::<Vec<_>>(),
        |ids| read.originals(ids),
        question,
        &[],
    )?;
    profile.delivery_time = start.elapsed();
    profile.records = records;
    Ok(profile)
}
