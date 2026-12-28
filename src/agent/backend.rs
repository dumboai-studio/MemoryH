//! Select a storage or inference backend for the same operations.
use super::ServiceError;
#[cfg(feature = "engine")]
use super::{opt_bool, opt_i64, opt_str};
use crate::{
    CompactionOptions, CompactionStats, MemoryFilter, Mutation, Query, Record, SearchMethod,
    SearchOptions, SharedStore, Store, Version,
};
use serde_json::{Map, Value};

pub(super) struct SearchHits {
    pub(super) ranked: Vec<Record>,
    pub(super) background: Vec<Record>,
    pub(super) summary_sources: std::collections::BTreeMap<String, Vec<String>>,
    #[cfg(feature = "engine")]
    pub(super) evidence: Option<(Vec<crate::engine::DeliveryBlock>, usize, usize)>,
}

pub(super) enum Backend {
    Store {
        db: SharedStore,
        read_only: bool,
    },
    #[cfg(feature = "engine")]
    Engine(Box<crate::engine::MemoryEngine>),
}

#[cfg(feature = "engine")]
pub(super) fn query_context(
    args: &Map<String, Value>,
    filter: MemoryFilter,
) -> Result<crate::engine::QueryContext, ServiceError> {
    let question_date = opt_str(args, "question_date")?
        .map(|date| {
            crate::engine::parse_question_date(&date)
                .ok_or_else(|| format!("invalid question_date {date:?}, expected YYYY-MM-DD"))
        })
        .transpose()?;
    Ok(crate::engine::QueryContext {
        filter,
        as_of_ms: opt_i64(args, "as_of_ms")?,
        question_date,
        ..Default::default()
    })
}

impl Backend {
    pub(super) fn from_store(store: Store) -> Self {
        Self::Store {
            read_only: store.has_embedding_space(),
            db: store.into_shared(),
        }
    }

    pub(super) fn read_only(&self) -> bool {
        matches!(
            self,
            Self::Store {
                read_only: true,
                ..
            }
        )
    }

    pub(super) fn mode_name(&self) -> &'static str {
        match self {
            Self::Store { .. } => "store",
            #[cfg(feature = "engine")]
            Self::Engine(_) => "engine",
        }
    }

    pub(super) fn revision(&self) -> crate::Result<u64> {
        match self {
            Self::Store { db, .. } => db.revision(),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.revision(),
        }
    }

    pub(super) fn apply(&self, mutations: &[Mutation]) -> crate::Result<u64> {
        match self {
            Self::Store { db, .. } => db.apply(mutations),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.apply(mutations),
        }
    }

    pub(super) fn originals(&self) -> &SharedStore {
        match self {
            Self::Store { db, .. } => db,
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.shared_store(),
        }
    }

    pub(super) fn apply_guarded(
        &self,
        mutations: &[Mutation],
        guard: crate::storage::WriteGuard,
        _cached: Option<&[f32]>,
    ) -> crate::Result<u64> {
        match self {
            Self::Store { db, .. } => db.submit_prepared(mutations, None, Vec::new(), guard),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.apply_batch(mutations, guard, _cached),
        }
    }

    pub(super) fn get_with_revision(&self, key: &str) -> crate::Result<(u64, Option<Record>)> {
        match self {
            Self::Store { db, .. } => db.get_with_revision(key),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.get_with_revision(key),
        }
    }

    pub(super) fn list(
        &self,
        filter: &MemoryFilter,
        after: &str,
        limit: usize,
    ) -> crate::Result<(Vec<Record>, bool)> {
        match self {
            Self::Store { db, .. } => db.list(filter, after, limit),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.list(filter, after, limit),
        }
    }

    pub(super) fn get(&self, key: &str) -> crate::Result<Option<Record>> {
        match self {
            Self::Store { db, .. } => db.get(key),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.get(key),
        }
    }

    pub(super) fn get_at(&self, key: &str, revision: u64) -> crate::Result<Option<Record>> {
        match self {
            Self::Store { db, .. } => db.get_at(key, revision),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.get_at(key, revision),
        }
    }

    pub(super) fn get_by_id(&self, id: &str) -> crate::Result<Option<Record>> {
        match self {
            Self::Store { db, .. } => db.get_by_id(id),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.get_by_id(id),
        }
    }

    pub(super) fn history_with_revision(&self, key: &str) -> crate::Result<(u64, Vec<Version>)> {
        match self {
            Self::Store { db, .. } => db.history_with_revision(key),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.history_with_revision(key),
        }
    }

    pub(super) fn compact_vectors(
        &self,
        options: CompactionOptions,
    ) -> crate::Result<CompactionStats> {
        match self {
            Self::Store { db, .. } => db.compact_vectors_with(options),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.compact_vectors_with(options),
        }
    }

    pub(super) fn archive_retired_segments(&self, keep_recent: u64) -> crate::Result<u64> {
        match self {
            Self::Store { db, .. } => db.archive_retired_segments(keep_recent),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.archive_retired_segments(keep_recent),
        }
    }

    pub(super) fn search(
        &self,
        query: &str,
        top_k: usize,
        filter: &MemoryFilter,
        args: &Map<String, Value>,
        tagged: crate::TaggedContext<'_>,
    ) -> Result<SearchHits, ServiceError> {
        match self {
            Self::Store { db, .. } => {
                for name in ["question_date", "as_of_ms", "hybrid"] {
                    if args.get(name).is_some_and(|v| !v.is_null()) {
                        return Err(ServiceError::Invalid(format!(
                            "`{name}` requires Engine mode and is unsupported in Store mode"
                        )));
                    }
                }
                let (ranked, background) = db.retrieve_with_tagged_context(
                    &[Query {
                        text: query,
                        embedding: None,
                    }],
                    &SearchOptions {
                        top_k,
                        ..Default::default()
                    },
                    SearchMethod::Keywords,
                    filter,
                    tagged,
                )?;
                Ok(SearchHits {
                    ranked,
                    background,
                    summary_sources: Default::default(),
                    #[cfg(feature = "engine")]
                    evidence: None,
                })
            }
            #[cfg(feature = "engine")]
            Self::Engine(e) => {
                let context = query_context(args, filter.clone())?;
                let hybrid = opt_bool(args, "hybrid")?.unwrap_or(false);
                let mode = if hybrid {
                    crate::engine::EvidenceMode::Hybrid
                } else {
                    crate::engine::EvidenceMode::OriginalsOnly
                };
                let (profile, background) =
                    e.retrieve_with_tagged_context(query, Some(top_k), &context, mode, tagged)?;
                Ok(SearchHits {
                    ranked: profile.records,
                    background,
                    summary_sources: profile.summary_sources,
                    evidence: Some((
                        profile.delivery_blocks,
                        profile.recomputed_vectors,
                        profile.scoped_vectors,
                    )),
                })
            }
        }
    }
}
