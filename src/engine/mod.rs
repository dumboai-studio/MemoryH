//! Local Qwen semantic recall, independent keyword recall and cross-encoder reranking.
mod adapters;
mod config;
mod context_vectors;
mod delivery;
mod distilled;
mod duplicates;
mod encoder;
mod evidence;
pub(crate) use evidence::role_body;
mod ggml;
mod hop;
mod inventory;
pub mod llm;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod mlx;
mod models;
mod probe;
mod ranking;
mod rerank;
mod scorer;
mod search;
mod splitter;
#[cfg(test)]
mod tests;
mod yuanbao;

pub use crate::retrieval::{RecallHit, RecallOptions, RecomputeOptions, VariantRecall};
#[cfg(feature = "python")]
pub(crate) use adapters::embedding_from_env;
pub use adapters::{
    EmbeddingAdapter, FP16_MARKER, HttpEmbeddingAdapter, HttpRerankAdapter, RerankAdapter,
    RerankBatch, RerankDialect, ScoreCalibration,
};
pub use config::ModelConfig;
pub use delivery::DeliveryBlock;
pub use distilled::{
    DistilledKind, DistilledMeta, FacetDomain, GraphEdge, GraphNode, GraphPage, RelatedMemory,
    RelationReason,
};
pub use encoder::DenseEncoder;
pub use evidence::{Date, QueryContext, parse_question_date, session_date};
pub use models::EngineModels;
pub use splitter::QueryIntent;
pub use yuanbao::MEMORY_INSTRUCTION;

use crate::inference::{EncodedBatch, encode_inputs};
use crate::retrieval::context::SessionAnchors;
use crate::{Mutation, Options, Query, Record, Result, SharedStore, Store};
use inventory::{CachedInventory, select_inventory};
#[cfg(test)]
pub(in crate::engine) use inventory::{InventoryOptions, InventorySelection};
use models::{MODEL_MARKER, MPS_MARKER, Q8_MARKER, bind_model, positive_setting};
#[cfg(test)]
use ranking::lookup_covered;
use ranking::{
    add_aspect_pairs, aggregate_question, aspect_candidates, effective_scores,
    enough_positive_originals, fusion_order, fusion_scores, gated_order, lookup_settled,
    prioritize_expansion, scored_inventory_hit,
};
use scorer::ScoreStats;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const TOP_K: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceMode {
    #[default]
    OriginalsOnly,
    Hybrid,
}

#[derive(Default)]
pub struct SearchProfile {
    pub evidence_mode: EvidenceMode,
    /// Last fully processed source revision in the pinned v2 sidecar.
    pub distilled_through_revision: u64,
    /// Eligible rewritten candidates and their immutable original IDs across all hops.
    pub summary_sources: BTreeMap<String, Vec<String>>,
    pub records: Vec<Record>,
    /// Reader evidence in anchor rank order, within the configured evidence budget.
    pub delivery_blocks: Vec<DeliveryBlock>,
    pub delivery_time: Duration,
    pub variants: Vec<String>,
    pub bm25_keywords: Vec<String>,
    pub neighbor_candidates: usize,
    /// Number of eligible records before same-source summaries and originals compete.
    pub candidate_count: usize,
    /// Evidence order after provenance selection. Returned records are its prefix.
    pub ranked_ids: Vec<String>,
    pub scored_pairs: usize,
    /// Additional physical Yuanbao rows beyond the logical query/document pairs.
    pub extra_window_pairs: usize,
    pub direct_pairs: usize,
    pub gate_time: Duration,
    /// Logical scoring waves in the first pass, including the speculative probe and any adaptive tail.
    pub first_pass_rerank_calls: usize,
    /// Remaining whole-question candidates skipped after a strong grounded lookup hit.
    pub lookup_pairs_skipped: usize,
    pub follow_up_time: Duration,
    pub hop2_queries: Vec<String>,
    pub hop2_new_candidates: usize,
    pub follow_up_hops: usize,
    pub hop2_pairs: usize,
    pub hop2_error: Option<String>,
    /// Per variant, in the same order as variants, before candidate deduplication.
    pub recall_lanes: Vec<VariantRecall>,
    pub intent: QueryIntent,
    /// Evidence identities extracted for inventory selection, keyed by candidate ID.
    pub inventory_facts: BTreeMap<String, BTreeSet<String>>,
    pub inventory_cached_records: usize,
    pub inventory_online_records: usize,
    pub inventory_skipped_chunks: usize,
    pub inventory_skipped_matches: usize,
    pub inventory_budget_exhausted: bool,
    pub inventory_time: Duration,
    /// Reason the inventory stage could not verify some or all selected originals.
    pub inventory_fallback: Option<String>,
    pub planner_fallback: Option<String>,
    pub probe_pairs: usize,
    /// At least one speculative score was reused for an identical model input.
    pub probe_accepted: bool,
    pub split: Duration,
    pub encode: Duration,
    pub recall: Duration,
    /// Wall time to assemble query-local, as-of preference cards. Included in recall.
    pub rollup_time: Duration,
    /// Wall time for vector search across all variants, included in recall.
    pub vector: Duration,
    /// Number of optional exact refinements at SQ8 boundaries.
    pub recomputed_vectors: usize,
    /// Additional visible-context vectors scored independently of the SQ8 budget.
    /// Includes persisted replacements and in-memory hits, not just model calls.
    pub scoped_vectors: usize,
    /// Wall time spent resolving and merging both types of exact embeddings.
    pub recompute_time: Duration,
    pub rerank: Duration,
    /// Time spent scoring whole-question and subquestion/document pairs with the cross-encoder.
    pub model_scoring: Duration,
}

// Reserve the entire set at once: multi-session imports cannot deadlock or
// observe a session's anchors between another writer's encoding and commit.
#[derive(Default)]
struct SessionWriters {
    active: Mutex<BTreeSet<String>>,
    released: std::sync::Condvar,
}

struct WritingSessions<'a> {
    writers: &'a SessionWriters,
    prefixes: BTreeSet<String>,
}

impl SessionWriters {
    fn acquire(
        &self,
        mutations: &[Mutation],
        index: &crate::RetrievalIndex,
    ) -> Result<WritingSessions<'_>> {
        let mut prefixes = BTreeSet::new();
        let mut add = |key: &str| {
            if let Some((prefix, _, _)) = crate::retrieval::context::turn(key) {
                prefixes.insert(prefix.to_owned());
            }
        };
        // Walk backwards so earlier writes satisfy guards in this call,
        // including across ingest chunks. Only external IDs need a lookup.
        let mut external = HashSet::new();
        for m in mutations.iter().rev() {
            if let Mutation::Put(m) | Mutation::Replace { memory: m, .. } = m {
                external.remove(m.id.as_str());
                add(&m.index_key());
            }
            if let Mutation::Replace { expected_id, .. } | Mutation::Retract { expected_id, .. } = m
            {
                external.insert(expected_id.as_str());
            }
        }
        // An ID can retire while we wait, but it can never change coordinates
        // or become live again. A missing ID, in contrast, could be committed
        // by another writer before our CAS, leaving its real session unlocked.
        for id in external {
            let key = index.document_key(id).ok_or_else(|| {
                crate::Error::Conflict(format!("expected version {id:?} is not active"))
            })?;
            add(key);
        }
        let mut active = self
            .released
            .wait_while(self.active.lock().unwrap(), |set| {
                prefixes.iter().any(|prefix| set.contains(prefix))
            })
            .unwrap();
        active.extend(prefixes.iter().map(|prefix| prefix.to_string()));
        Ok(WritingSessions {
            writers: self,
            prefixes,
        })
    }
}

impl Drop for WritingSessions<'_> {
    fn drop(&mut self) {
        if self.prefixes.is_empty() {
            return;
        }
        let mut active = self.writers.active.lock().unwrap();
        for prefix in &self.prefixes {
            active.remove(prefix);
        }
        self.writers.released.notify_all();
    }
}

#[derive(Clone)]
pub struct MemoryEngine {
    token_cache: Arc<yuanbao::TokenCache>,
    context_vectors: Arc<context_vectors::ContextVectors>,
    recompute_cache: Option<Arc<distilled::RecomputeCache>>,
    store: SharedStore,
    models: EngineModels,
    writers: Arc<SessionWriters>,
    distilled: Option<Arc<distilled::Distiller>>,
}

impl MemoryEngine {
    pub fn open(path: impl AsRef<Path>, options: Options, models: EngineModels) -> Result<Self> {
        let path = path.as_ref();
        models.recall.validate()?;
        let mut store = Store::open(path, options)?;
        bind_model(
            path,
            &store,
            models.encoder.marker(),
            models.encoder.dimension(),
        )?;
        store.mark_model_bound();
        let store = store.into_shared();
        let distilled = if models.derived_views_enabled()? {
            Some(Arc::new(distilled::Distiller::open(
                path,
                store.clone(),
                models.clone(),
            )?))
        } else {
            None
        };
        let recompute_cache = std::num::NonZeroUsize::new(models.recompute.cache_capacity)
            .map(|cap| Arc::new(Mutex::new(lru::LruCache::new(cap))));
        Ok(Self {
            store,
            distilled,
            writers: Arc::default(),
            token_cache: Arc::default(),
            context_vectors: Arc::new(context_vectors::ContextVectors::new(
                path,
                models.encoder.dimension(),
            )),
            recompute_cache,
            models,
        })
    }

    /// Strip raw FP32 vectors from cold sealed WAL segments into compact SQ8 format.
    pub fn compact_sealed_vectors(
        &self,
        keep_recent_fp32: usize,
    ) -> Result<crate::CompactionStats> {
        self.compact_vectors_with(crate::CompactionOptions {
            keep_recent_fp32,
            ..Default::default()
        })
    }

    /// Rotate the active segment and strip raw FP32 vectors from all sealed segments.
    pub fn compact_vectors(&self) -> Result<crate::CompactionStats> {
        self.compact_vectors_with(crate::CompactionOptions {
            rotate_active: true,
            ..Default::default()
        })
    }

    pub fn compact_vectors_with(
        &self,
        options: crate::CompactionOptions,
    ) -> Result<crate::CompactionStats> {
        self.store.compact_vectors_with(options)
    }

    pub fn apply(&self, mutations: &[Mutation]) -> Result<u64> {
        self.apply_batch(mutations, Default::default(), None)
    }

    /// Also reject changes to any target key since this snapshot, including
    /// retractions that occurred while the caller or the encoder was busy.
    pub fn apply_if_unchanged(&self, mutations: &[Mutation], since: u64) -> Result<u64> {
        self.apply_batch(
            mutations,
            crate::storage::WriteGuard {
                since: Some(since),
                ..Default::default()
            },
            None,
        )
    }

    fn recomputer(&self) -> distilled::Recomputer<'_> {
        distilled::Recomputer {
            context_vectors: &self.context_vectors,
            encoder: &self.models.encoder,
            options: self.models.recompute,
            cache: self.recompute_cache.as_deref(),
        }
    }

    pub(crate) fn shared_store(&self) -> &SharedStore {
        &self.store
    }

    pub(crate) fn apply_batch(
        &self,
        mutations: &[Mutation],
        guard: crate::storage::WriteGuard,
        cached: Option<&[f32]>,
    ) -> Result<u64> {
        let _foreground = self.models.foreground();
        crate::metadata::validate_originals(mutations)?;
        let reservation = self
            .writers
            .acquire(mutations, self.store.retrieval_snapshot()?.as_ref())?;
        let snapshot = self.store.retrieval_snapshot()?;
        let mut sessions = snapshot.context.sessions.clone();
        let mut written = HashMap::new();
        let batch = self.encode_turns(&snapshot, &mut sessions, &mut written, mutations, cached)?;
        let revision = batch.commit(&self.store, mutations, guard)?;
        if !mutations.is_empty() {
            self.after_commit(mutations.len() > 1);
            self.refresh_changes(&snapshot, &reservation);
        }
        Ok(revision)
    }

    /// Ordered bulk import with independent durable commits of up to 128 mutations.
    /// An error can leave a committed prefix. Use apply for a single atomic transaction.
    pub fn ingest(&self, mutations: &[Mutation]) -> Result<u64> {
        let _foreground = self.models.foreground();
        crate::metadata::validate_originals(mutations)?;
        let reservation = self
            .writers
            .acquire(mutations, self.store.retrieval_snapshot()?.as_ref())?;
        let snapshot = self.store.retrieval_snapshot()?;
        let mut sessions = snapshot.context.sessions.clone();
        let mut written = HashMap::new();
        let result = crate::inference::ingest_encoded(
            &self.store,
            mutations,
            |batch| self.encode_turns(&snapshot, &mut sessions, &mut written, batch, None),
            || self.after_commit(true),
        );
        self.refresh_changes(&snapshot, &reservation);
        result
    }

    pub(crate) fn storage_info(&self) -> Result<(std::path::PathBuf, crate::VectorStorage)> {
        Ok((self.store.directory()?, self.store.vector_storage()))
    }

    pub fn revision(&self) -> Result<u64> {
        self.store.revision()
    }

    /// Browse current records without invoking an encoder or reranker.
    pub fn list(
        &self,
        filter: &crate::MemoryFilter,
        after: &str,
        limit: usize,
    ) -> Result<(Vec<Record>, bool)> {
        self.store.list(filter, after, limit)
    }

    pub fn get(&self, key: &str) -> Result<Option<Record>> {
        self.store.get(key)
    }

    /// Return the snapshot revision and the head at that revision together.
    pub fn get_with_revision(&self, key: &str) -> Result<(u64, Option<Record>)> {
        self.store.get_with_revision(key)
    }

    pub fn get_by_id(&self, id: &str) -> Result<Option<Record>> {
        self.store.get_by_id(id)
    }

    pub fn archive_retired_segments(&self, keep_recent: u64) -> Result<u64> {
        self.store.archive_retired_segments(keep_recent)
    }

    pub fn get_at(&self, key: &str, revision: u64) -> Result<Option<Record>> {
        self.store.get_at(key, revision)
    }

    pub fn history(&self, key: &str) -> Result<Vec<crate::Version>> {
        self.store.history(key)
    }

    /// Read the directory revision and key history at one commit boundary.
    pub fn history_with_revision(&self, key: &str) -> Result<(u64, Vec<crate::Version>)> {
        self.store.history_with_revision(key)
    }

    fn after_commit(&self, bulk: bool) {
        if let Some(d) = &self.distilled {
            d.notify(bulk);
        }
    }

    fn encode_turns(
        &self,
        snapshot: &crate::RetrievalIndex,
        sessions: &mut SessionAnchors,
        written: &mut HashMap<String, String>,
        batch: &[Mutation],
        cached: Option<&[f32]>,
    ) -> Result<EncodedBatch> {
        let prepared = crate::retrieval::PreparedText::batch(batch);
        let inputs = batch
            .iter()
            .zip(&prepared)
            .map(|(m, text)| {
                if let Mutation::Replace { expected_id, .. }
                | Mutation::Retract { expected_id, .. } = m
                {
                    let old = written.remove(expected_id);
                    if let Some(key) = old
                        .as_deref()
                        .or_else(|| snapshot.document_key(expected_id))
                    {
                        let doc = snapshot.document_number(expected_id).unwrap_or(u64::MAX);
                        sessions.set(key, doc, None);
                    }
                }
                if let Mutation::Put(memory) | Mutation::Replace { memory, .. } = m {
                    let view = memory.index_key();
                    if crate::retrieval::context::turn(&view).is_some() {
                        written.insert(memory.id.clone(), view.into_owned());
                    }
                }
                sessions.envelope(
                    m,
                    text.as_ref().map_or(&[], |t| t.anchors.as_slice()),
                    |body| self.models.encoder.index_body(body),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let mut encoded = encode_inputs(inputs.into_iter(), |texts| {
            // Reuse the duplicate probe only for the identical model input.
            // Session context or a role prefix can change a turn's envelope.
            if let (Some(vector), [Mutation::Put(memory)], [text]) = (cached, batch, texts)
                && *text == self.models.encoder.index_body(&memory.body)?.as_ref()
            {
                return Ok(vec![vector.to_vec()]);
            }
            self.models.encoder.embed(texts)
        })?;
        encoded.prepared = prepared;
        Ok(encoded)
    }

    /// Inventory queries return up to five originals. Other intents default to three.
    pub fn retrieve(&self, question: &str) -> Result<Vec<Record>> {
        self.retrieve_with_context(question, &QueryContext::default())
    }

    /// Return up to k reranked originals from the same deduplicated candidate pool.
    pub fn retrieve_top_k(&self, question: &str, k: usize) -> Result<Vec<Record>> {
        Ok(self.retrieve_profiled(question, k)?.records)
    }

    pub fn retrieve_profiled(&self, question: &str, k: usize) -> Result<SearchProfile> {
        self.retrieve_profiled_with_context(question, Some(k), &QueryContext::default())
    }

    pub fn retrieve_with_context(
        &self,
        question: &str,
        context: &QueryContext,
    ) -> Result<Vec<Record>> {
        Ok(self
            .retrieve_profiled_with_context(question, None, context)?
            .records)
    }

    pub fn retrieve_profiled_with_context(
        &self,
        question: &str,
        k: Option<usize>,
        context: &QueryContext,
    ) -> Result<SearchProfile> {
        self.retrieve_with_options(question, k, context, EvidenceMode::OriginalsOnly)
    }

    pub fn retrieve_with_options(
        &self,
        question: &str,
        k: Option<usize>,
        context: &QueryContext,
        mode: EvidenceMode,
    ) -> Result<SearchProfile> {
        self.retrieve_with_tagged_context(question, k, context, mode, Default::default())
            .map(|(profile, _)| profile)
    }

    /// Retrieve once, also returning recent active originals for each (tag, limit).
    /// Context shares the ranked query's snapshot, namespace, tags and time cutoff.
    /// Already ranked originals are not repeated in the returned context.
    pub fn retrieve_with_tagged_context(
        &self,
        question: &str,
        k: Option<usize>,
        context: &QueryContext,
        mode: EvidenceMode,
        tagged: crate::TaggedContext<'_>,
    ) -> Result<(SearchProfile, Vec<Record>)> {
        let _foreground = self.models.foreground();
        if k == Some(0) || question.trim().is_empty() {
            let extra = if tagged.recent.is_empty() {
                Vec::new()
            } else {
                let snapshot = self.store.retrieval_snapshot()?;
                let snapshot = snapshot.for_query(context, tagged.exclude_tag);
                let ids =
                    snapshot.recent_tagged(&context.filter, tagged.recent, std::iter::empty());
                if ids.is_empty() {
                    Vec::new()
                } else {
                    self.store.recalled_records(&ids)?
                }
            };
            return Ok((
                SearchProfile {
                    evidence_mode: mode,
                    ..Default::default()
                },
                extra,
            ));
        }
        let mut side = self
            .distilled
            .as_ref()
            .map(|d| d.snapshot())
            .unwrap_or_default();
        let (snapshot, heads, source_heads, revision) = self.store.retrieval_directories()?;
        if let Some(tag) = tagged.exclude_tag {
            side.exclude_tag(tag);
        }
        let snapshot = snapshot.for_query(context, tagged.exclude_tag);
        // No visible original can supply evidence, including for derived
        // cards. An empty scope must work even when inference is offline.
        if !snapshot.has_matches(&context.filter) {
            let variants: Vec<_> = crate::query_variants(question)
                .into_iter()
                .map(str::to_owned)
                .collect();
            let recall_lanes = variants
                .iter()
                .map(|_| VariantRecall {
                    vector: Vec::new(),
                    keyword: Vec::new(),
                })
                .collect();
            return Ok((
                SearchProfile {
                    evidence_mode: mode,
                    distilled_through_revision: side.through_revision,
                    variants,
                    recall_lanes,
                    ..Default::default()
                },
                Vec::new(),
            ));
        }
        side.restrict_time(context, &snapshot);
        let read = distilled::ReadSnapshot {
            distiller: self.distilled.as_deref(),
            raw: &snapshot,
            source: &self.store,
            side: &side,
            recall: self.models.recall,
            heads: &heads,
            source_heads: &source_heads,
            revision: revision.revision(),
            exclude_tag: tagged.exclude_tag,
            context,
            recomputer: Some(self.recomputer()),
        };
        let profile = search::run(self, &read, question, k, mode)?;
        // A selected hybrid card already represents its source records.
        // Avoid returning them again as recent background.
        let ranked = profile.records.iter().flat_map(|r| {
            let id = r.memory.id.as_str();
            std::iter::once(id).chain(
                profile
                    .summary_sources
                    .get(id)
                    .into_iter()
                    .flatten()
                    .map(String::as_str),
            )
        });
        let ids = snapshot.recent_tagged(&context.filter, tagged.recent, ranked);
        let extra = if ids.is_empty() {
            Vec::new()
        } else {
            self.store.recalled_records(&ids)?
        };
        Ok((profile, extra))
    }
}
