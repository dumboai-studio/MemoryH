//! One store or inference engine per server, shared by both transports.
#[cfg(feature = "engine")]
use crate::service::{opt_bool, opt_i64, opt_str};
use crate::{config::Config, service::ServiceError};
use memoryh::{
    CompactionOptions, CompactionStats, MemoryFilter, Mutation, Query, Record, SearchMethod,
    SearchOptions, SharedStore, Store, Version,
};
use serde_json::{Map, Value};
#[cfg(feature = "engine")]
use std::path::PathBuf;

pub(crate) struct SearchHits {
    pub(crate) ranked: Vec<Record>,
    pub(crate) background: Vec<Record>,
    pub(crate) summary_sources: std::collections::BTreeMap<String, Vec<String>>,
    #[cfg(feature = "engine")]
    pub(crate) evidence: Option<(Vec<memoryh::engine::DeliveryBlock>, usize, usize)>,
}

pub(crate) enum Backend {
    Store {
        db: SharedStore,
        read_only: bool,
    },
    #[cfg(feature = "engine")]
    Engine(Box<memoryh::engine::MemoryEngine>),
}

impl Backend {
    pub(crate) fn open(config: &Config) -> memoryh::Result<Self> {
        #[cfg(feature = "engine")]
        if let (Some(enc), Some(rerank)) = (&config.encoder_dir, &config.reranker_dir) {
            let ort = config
                .ort_lib
                .clone()
                .unwrap_or_else(|| PathBuf::from("libonnxruntime.so"));
            let models = memoryh::engine::EngineModels::load(enc, rerank, &ort, config.threads)?;
            let engine =
                memoryh::engine::MemoryEngine::open(&config.dir, config.options.clone(), models)?;
            return Ok(Self::Engine(Box::new(engine)));
        }
        Ok(Self::from_store(Store::open(
            &config.dir,
            config.options.clone(),
        )?))
    }

    pub(crate) fn from_store(store: Store) -> Self {
        Self::Store {
            read_only: store.has_embedding_space(),
            db: store.into_shared(),
        }
    }

    pub(crate) fn read_only(&self) -> bool {
        matches!(
            self,
            Self::Store {
                read_only: true,
                ..
            }
        )
    }

    pub(crate) fn mode_name(&self) -> &'static str {
        match self {
            Self::Store { .. } => "store",
            #[cfg(feature = "engine")]
            Self::Engine(_) => "engine",
        }
    }

    pub(crate) fn revision(&self) -> memoryh::Result<u64> {
        match self {
            Self::Store { db, .. } => db.revision(),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.revision(),
        }
    }

    pub(crate) fn apply(&self, mutations: &[Mutation]) -> memoryh::Result<u64> {
        match self {
            Self::Store { db, .. } => db.apply(mutations),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.apply(mutations),
        }
    }

    pub(crate) fn apply_if_unchanged(
        &self,
        mutations: &[Mutation],
        since: u64,
    ) -> memoryh::Result<u64> {
        match self {
            Self::Store { db, .. } => db.apply_if_unchanged(mutations, since),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.apply_if_unchanged(mutations, since),
        }
    }

    pub(crate) fn get_with_revision(&self, key: &str) -> memoryh::Result<(u64, Option<Record>)> {
        match self {
            Self::Store { db, .. } => db.get_with_revision(key),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.get_with_revision(key),
        }
    }

    pub(crate) fn list(
        &self,
        filter: &MemoryFilter,
        after: &str,
        limit: usize,
    ) -> memoryh::Result<(Vec<Record>, bool)> {
        match self {
            Self::Store { db, .. } => db.list(filter, after, limit),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.list(filter, after, limit),
        }
    }

    pub(crate) fn get(&self, key: &str) -> memoryh::Result<Option<Record>> {
        match self {
            Self::Store { db, .. } => db.get(key),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.get(key),
        }
    }

    pub(crate) fn get_at(&self, key: &str, revision: u64) -> memoryh::Result<Option<Record>> {
        match self {
            Self::Store { db, .. } => db.get_at(key, revision),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.get_at(key, revision),
        }
    }

    pub(crate) fn get_by_id(&self, id: &str) -> memoryh::Result<Option<Record>> {
        match self {
            Self::Store { db, .. } => db.get_by_id(id),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.get_by_id(id),
        }
    }

    pub(crate) fn history_with_revision(&self, key: &str) -> memoryh::Result<(u64, Vec<Version>)> {
        match self {
            Self::Store { db, .. } => db.history_with_revision(key),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.history_with_revision(key),
        }
    }

    pub(crate) fn compact_vectors(
        &self,
        options: CompactionOptions,
    ) -> memoryh::Result<CompactionStats> {
        match self {
            Self::Store { db, .. } => db.compact_vectors_with(options),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.compact_vectors_with(options),
        }
    }

    pub(crate) fn archive_retired_segments(&self, keep_recent: u64) -> memoryh::Result<u64> {
        match self {
            Self::Store { db, .. } => db.archive_retired_segments(keep_recent),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.archive_retired_segments(keep_recent),
        }
    }

    pub(crate) fn search(
        &self,
        query: &str,
        top_k: usize,
        filter: &MemoryFilter,
        args: &Map<String, Value>,
        tagged: memoryh::TaggedContext<'_>,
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
                let question_date = opt_str(args, "question_date")?;
                let as_of_ms = opt_i64(args, "as_of_ms")?;
                let hybrid = opt_bool(args, "hybrid")?.unwrap_or(false);
                let mut context = memoryh::engine::QueryContext {
                    filter: filter.clone(),
                    as_of_ms,
                    ..Default::default()
                };
                if let Some(raw_date) = question_date.as_deref() {
                    let parsed =
                        memoryh::engine::parse_question_date(raw_date).ok_or_else(|| {
                            format!("invalid question_date {raw_date:?}, expected YYYY-MM-DD")
                        })?;
                    context.question_date = Some(parsed);
                }
                let mode = if hybrid {
                    memoryh::engine::EvidenceMode::Hybrid
                } else {
                    memoryh::engine::EvidenceMode::OriginalsOnly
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
