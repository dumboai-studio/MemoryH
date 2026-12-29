#![cfg(feature = "engine")]
//! End-to-end recall against in-process, context-sensitive model adapters.
use memoryh::engine::{
    EmbeddingAdapter, EngineModels, MemoryEngine, QueryContext, RerankAdapter,
    llm::{CallbackAdapter, ModelRouter, ResourceKind, StructuredRequest},
};
use memoryh::{Memory, MemoryMeta, Mutation, Options, Result, VectorStorage};
use serde_json::json;
use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::Duration,
};
use tempfile::tempdir;
fn mem(id: &str, body: &str) -> Memory {
    Memory {
        id: id.into(),
        key: id.into(),
        body: body.into(),
        ..Default::default()
    }
}

struct Fake(Arc<Mutex<Vec<Vec<String>>>>);
impl EmbeddingAdapter for Fake {
    fn resource_kind(&self) -> ResourceKind {
        ResourceKind::RemoteApi
    }
    fn marker(&self) -> &str {
        "context-test-v1"
    }
    fn dimension(&self) -> usize {
        32
    }
    fn embed(&self, texts: &[&str], _: Duration) -> Result<Vec<Vec<f32>>> {
        self.0
            .lock()
            .unwrap()
            .push(texts.iter().map(|t| t.to_string()).collect());
        Ok(texts
            .iter()
            .map(|t| {
                let mut v = vec![0.0; 32];
                v[0] = 1.;
                v[1] = 0.1234;
                if t.contains("temporary bakery") {
                    if !t.contains("Session context: Barbara") {
                        v[0] = 0.;
                        v[1] = 1.;
                    }
                } else if t.starts_with("old bakery ") {
                    // Below saturation so the 960-row refresh test exercises
                    // every batch, including cold reads from disk.
                    v[1] = 0.25;
                } else if *t == "rival near saturation" {
                    v[1] = 0.1245;
                } else if *t == "she runs the other bakery" {
                    v[1] = 0.6002;
                } else if let Some(n) = t.strip_prefix("strong match ") {
                    let i = n.parse::<u32>().unwrap();
                    v[1] = if i < 16 {
                        0.22 + i as f32 * 0.015
                    } else {
                        0.51
                    };
                } else if t.starts_with("rival") {
                    v[1] = 0.6;
                } else if t.starts_with("past")
                    || t.ends_with("past correction")
                    || t.contains("Session context: Barbara")
                {
                    v[0] = 0.2;
                    v[1] = 1.;
                }
                v
            })
            .collect())
    }
}
impl RerankAdapter for Fake {
    fn resource_kind(&self) -> ResourceKind {
        ResourceKind::RemoteApi
    }
    fn is_yuanbao(&self) -> bool {
        false
    }
    fn score(&self, _: &str, pairs: &[(&str, &str)], _: Duration) -> Result<Vec<f32>> {
        Ok(vec![3.; pairs.len()])
    }
}

fn models(dir: &Path, seen: Arc<Mutex<Vec<Vec<String>>>>) -> Result<EngineModels> {
    let planner = CallbackAdapter::new(ResourceKind::RemoteApi, |_: StructuredRequest<'_>| {
        Ok(
            json!({"intent":"lookup","keywords":["needle","shop"],"subquestions":[],"bridge_needed":false}),
        )
    });
    let adapter = Arc::new(Fake(seen));
    EngineModels::load_with_adapters(dir, dir, dir, 1, None, Some(adapter.clone()), Some(adapter))?
        .with_derived_views(false)
        .with_llm_router(ModelRouter::new(planner))
        .with_max_hops(1)
}

#[test]
fn custom_http_encoder_cannot_bind_by_replacing_a_configured_adapter() -> Result<()> {
    use memoryh::engine::HttpEmbeddingAdapter;
    let dir = tempdir()?;
    let adapter = || HttpEmbeddingAdapter::new("http://127.0.0.1:1", "custom", None);
    let base = models(dir.path(), Default::default())?;
    let invalid = base.clone().with_embedding_adapter(adapter()?);
    let directory = dir.path().join("store");
    let Err(err) = MemoryEngine::open(&directory, Options::default(), invalid) else {
        panic!("unbound HTTP encoder claimed a store");
    };
    assert!(err.to_string().contains("embedding space"));
    let valid = base.with_embedding_adapter(adapter()?.with_space("basis-a", 32)?);
    let engine = MemoryEngine::open(&directory, Options::default(), valid)?;
    assert!(directory.join("MEMORYH_EMBED_SPACE_basis-a").is_file());
    drop(engine);
    Ok(())
}

#[test]
fn guarded_engine_batch_observes_retractions_after_compaction_and_reopen() -> Result<()> {
    let dir = tempdir()?;
    let open = || {
        MemoryEngine::open(
            dir.path(),
            Options {
                segment_bytes: 64,
                ..Default::default()
            },
            models(dir.path(), Default::default())?,
        )
    };
    let engine = open()?;
    let (observed, head) = engine.get_with_revision("fact")?;
    assert!(head.is_none());
    engine.apply(&[Mutation::Put(mem("fact", "first"))])?;
    engine.apply(&[Mutation::Retract {
        key: "fact".into(),
        expected_id: "fact".into(),
    }])?;
    let (after_retraction, head) = engine.get_with_revision("fact")?;
    assert!(head.is_none());
    engine.apply(&[Mutation::Put(mem("unrelated", "newer"))])?;
    engine.compact_vectors()?;
    drop(engine);
    let engine = open()?;
    let mut next = mem("reserved", "second");
    next.key = "fact".into();
    let changes = [
        Mutation::Put(mem("other", "same batch")),
        Mutation::Put(next),
    ];
    assert!(matches!(
        engine.apply_if_unchanged(&changes, observed),
        Err(memoryh::Error::Conflict(_))
    ));
    assert_eq!(engine.revision()?, 3);
    assert!(engine.get_by_id("other")?.is_none());
    assert!(engine.get_by_id("reserved")?.is_none());
    assert_eq!(engine.apply_if_unchanged(&changes, after_retraction)?, 4);
    let (revision, head) = engine.get_with_revision("fact")?;
    assert_eq!(revision, 4);
    assert_eq!(head.unwrap().memory.id, "reserved");
    Ok(())
}

#[test]
fn pending_versions_cannot_supply_an_unlocked_session_to_another_writer() -> Result<()> {
    use std::sync::mpsc;

    struct Paused {
        entered: mpsc::Sender<()>,
        release: Mutex<mpsc::Receiver<()>>,
        model: Fake,
    }
    impl EmbeddingAdapter for Paused {
        fn resource_kind(&self) -> ResourceKind {
            ResourceKind::RemoteApi
        }
        fn marker(&self) -> &str {
            self.model.marker()
        }
        fn dimension(&self) -> usize {
            self.model.dimension()
        }
        fn embed(&self, texts: &[&str], timeout: Duration) -> Result<Vec<Vec<f32>>> {
            if texts.contains(&"I met Barbara") {
                self.entered.send(()).unwrap();
                self.release
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(10))
                    .unwrap();
            }
            self.model.embed(texts, timeout)
        }
    }

    let dir = tempdir()?;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let (entered, wait) = mpsc::channel();
    let (release, resume) = mpsc::channel();
    let model = models(dir.path(), Default::default())?.with_embedding_adapter(Paused {
        entered,
        release: Mutex::new(resume),
        model: Fake(calls.clone()),
    });
    let engine = MemoryEngine::open(dir.path(), Options::default(), model)?;
    let mut old = mem("old", "I met Barbara").with_metadata(MemoryMeta {
        session_id: Some("D".into()),
        turn_index: Some(1),
        ..Default::default()
    });
    old.key = "B:1".into();
    let mut moved = mem("moved", "moving away").with_metadata(MemoryMeta {
        namespace: Some("other".into()),
        ..Default::default()
    });
    moved.key = old.key.clone();
    let replace = [Mutation::Replace {
        expected_id: old.id.clone(),
        memory: moved,
    }];
    let retract = [
        Mutation::Retract {
            key: old.key.clone(),
            expected_id: old.id.clone(),
        },
        Mutation::Put(mem("independent", "not committed")),
    ];
    std::thread::scope(|scope| -> Result<()> {
        let writer = scope.spawn(|| engine.apply(&[Mutation::Put(old)]));
        wait.recv_timeout(Duration::from_secs(5)).unwrap();
        // The guard does not exist in the lock-planning snapshot. Even a
        // later successful CAS would not protect session D during encoding.
        let attempts = [
            engine.apply(&replace),
            engine.apply_if_unchanged(&retract, 0),
            engine.ingest(&replace),
            engine.ingest(&retract),
        ];
        let before_commit = calls.lock().unwrap().clone();
        release.send(()).unwrap();
        assert_eq!(writer.join().unwrap()?, 1);
        assert!(
            attempts
                .iter()
                .all(|r| matches!(r, Err(memoryh::Error::Conflict(_))))
        );
        assert!(before_commit.is_empty(), "{before_commit:?}");
        Ok(())
    })?;
    assert_eq!(engine.apply(&replace)?, 2);
    engine.apply(&[Mutation::Put(mem("D:2", "she owns a bakery"))])?;
    assert_eq!(
        calls.lock().unwrap().last().unwrap(),
        &["she owns a bakery"]
    );
    Ok(())
}

#[test]
fn guards_can_reference_local_versions_across_ingest_chunks() -> Result<()> {
    for bulk in [false, true] {
        let dir = tempdir()?;
        let calls = Arc::new(Mutex::new(Vec::new()));
        let engine = MemoryEngine::open(
            dir.path(),
            Options::default(),
            models(dir.path(), calls.clone())?,
        )?;
        let mut ops: Vec<_> = (0..127)
            .map(|i| Mutation::Put(mem(&format!("r{i}"), "rival")))
            .collect();
        ops.push(Mutation::Put(mem("D:1", "I met Barbara")));
        let mut edited = mem("edited", "I met Carmen");
        edited.key = "D:1".into();
        ops.push(Mutation::Replace {
            expected_id: "D:1".into(),
            memory: edited,
        });
        ops.push(Mutation::Put(mem("D:2", "she owns a bakery")));
        ops.push(Mutation::Retract {
            key: "D:1".into(),
            expected_id: "edited".into(),
        });
        ops.push(Mutation::Put(mem("D:3", "no context")));
        if bulk {
            assert_eq!(engine.ingest(&ops)?, 2);
        } else {
            assert_eq!(engine.apply(&ops)?, 1);
        }
        let calls = calls.lock().unwrap();
        assert!(
            calls
                .iter()
                .flatten()
                .any(|t| t == "[Session context: Carmen]\nshe owns a bakery")
        );
        assert!(calls.iter().flatten().any(|t| t == "no context"));
    }
    Ok(())
}

#[test]
fn recompute_uses_the_same_session_date_role_and_entities_as_ingestion() -> Result<()> {
    let dir = tempdir()?;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let models = models(dir.path(), calls.clone())?;
    let store = MemoryEngine::open(
        dir.path(),
        Options::default().with_vector_storage(VectorStorage::CompactSq8),
        models,
    )?;
    let m = |id: &str, n: u64, body: &str| {
        mem(id, body).with_metadata(MemoryMeta {
            session_id: Some("conv".into()),
            turn_index: Some(n),
            role: Some("user".into()),
            timestamp_ms: Some(1735689600000),
            ..Default::default()
        })
    };
    store.apply(&[
        Mutation::Put(m("host1", 1, "I met Alice")),
        Mutation::Put(m("host2", 2, "a needle")),
    ])?;
    let p = store.retrieve_profiled("needle shop", 2)?;
    let calls = calls.lock().unwrap();
    assert!(calls[0].iter().any(|text| text.contains("Date: 2025-01-01")
        && text.contains("Session context: Alice")
        && text.ends_with("user: a needle")));
    let mut first = calls[0].clone();
    let mut second = calls.last().unwrap().clone();
    first.sort();
    second.sort();
    assert!(
        p.recomputed_vectors > 0,
        "this case must exercise SQ8 recomputation"
    );
    assert_eq!(
        first, second,
        "same input for initial encoding and recomputation"
    );
    Ok(())
}

#[test]
fn future_hits_do_not_exhaust_either_recall_lane() -> Result<()> {
    let dir = tempdir()?;
    let models = models(dir.path(), Default::default())?;
    for n in [0, 128] {
        let path = dir.path().join(format!("case-{n}"));
        let store = MemoryEngine::open(&path, Options::default(), models.clone())?;
        let mut batch = vec![Mutation::Put(
            mem("past", "past needle shop").with_metadata(MemoryMeta {
                timestamp_ms: Some(1000),
                ..Default::default()
            }),
        )];
        for i in 0..n {
            batch.push(Mutation::Put(
                mem(&format!("future{i:03}"), "needle shop").with_metadata(MemoryMeta {
                    timestamp_ms: Some(3000),
                    ..Default::default()
                }),
            ));
        }
        store.apply(&batch)?;
        let ctx = QueryContext {
            as_of_ms: Some(2000),
            ..Default::default()
        };
        let p = store.retrieve_profiled_with_context("needle shop", Some(1), &ctx)?;
        assert_eq!(p.recall_lanes[0].vector[0].id, "past");
        assert_eq!(p.recall_lanes[0].keyword[0].id, "past");
        assert_eq!(
            p.ranked_ids,
            ["past"],
            "future events cannot consume both candidate lists"
        );
    }
    Ok(())
}

#[test]
fn recompute_never_inherits_entities_from_a_different_namespace() -> Result<()> {
    let dir = tempdir()?;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let models = models(dir.path(), calls.clone())?;
    let store = MemoryEngine::open(
        dir.path(),
        Options::default().with_vector_storage(VectorStorage::CompactSq8),
        models,
    )?;
    let records = vec![
        Mutation::Put(mem("conv:1", "I like Redwoods").with_metadata(MemoryMeta {
            entities: vec!["Redwoods".into()],
            ..Default::default()
        })),
        Mutation::Put(mem("conv:2", "needle").with_metadata(MemoryMeta {
            namespace: Some("blue".into()),
            ..Default::default()
        })),
        Mutation::Put(mem("conv:3", "shop").with_metadata(MemoryMeta {
            namespace: Some("blue".into()),
            ..Default::default()
        })),
    ];
    store.apply(&records)?;
    let ctx = QueryContext {
        filter: memoryh::MemoryFilter {
            namespace: Some("blue".into()),
            ..Default::default()
        },
        ..Default::default()
    };
    let p = store.retrieve_profiled_with_context("needle shop", Some(2), &ctx)?;
    assert_eq!(p.ranked_ids.len(), 2);
    let calls = calls.lock().unwrap();
    assert!(
        p.recomputed_vectors > 0,
        "this case must exercise SQ8 recomputation"
    );
    assert!(
        calls
            .iter()
            .skip(1)
            .flatten()
            .all(|text| !text.contains("Redwoods")),
        "names must stay within the embedding request's namespace"
    );
    Ok(())
}

#[test]
fn scoped_queries_do_not_inherit_hidden_names_or_reuse_the_unfiltered_vector() -> Result<()> {
    let dir = tempdir()?;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let engine = MemoryEngine::open(
        dir.path(),
        Options::default().with_vector_storage(VectorStorage::CompactSq8),
        models(dir.path(), calls.clone())?,
    )?;
    engine.apply(&[
        Mutation::Put(mem("D:1", "I met Barbara").with_metadata(MemoryMeta {
            timestamp_ms: Some(3000),
            entities: vec!["Barbara".into()],
            ..Default::default()
        })),
        Mutation::Put(mem("D:2", "she owns a bakery").with_metadata(MemoryMeta {
            timestamp_ms: Some(1000),
            tags: vec!["public".into()],
            ..Default::default()
        })),
    ])?;
    let query = |ctx: &QueryContext| -> Result<_> {
        let p = engine.retrieve_profiled_with_context("Barbara", Some(2), ctx)?;
        let lane = &p.recall_lanes[0];
        let score = lane.vector.iter().find(|h| h.id == "D:2").unwrap().score;
        Ok((lane.keyword.iter().any(|h| h.id == "D:2"), score))
    };
    let full = query(&QueryContext::default())?;
    assert!(full.0);
    calls.lock().unwrap().clear();
    for ctx in [
        QueryContext {
            as_of_ms: Some(2000),
            ..Default::default()
        },
        QueryContext {
            filter: memoryh::MemoryFilter {
                tags: vec!["public".into()],
                ..Default::default()
            },
            ..Default::default()
        },
    ] {
        let (inherited, score) = query(&ctx)?;
        assert!(
            !inherited,
            "filter {:?}, cutoff {:?}",
            ctx.filter, ctx.as_of_ms
        );
        assert!(score > full.1 + 0.5);
    }
    let requests = calls.lock().unwrap().clone();
    assert!(
        requests
            .iter()
            .flatten()
            .any(|t| t.contains("she owns a bakery"))
    );
    assert!(
        requests
            .iter()
            .flatten()
            .all(|t| !t.contains("Session context: Barbara"))
    );
    assert_eq!(query(&QueryContext::default())?, full);
    Ok(())
}

#[test]
fn hybrid_checks_every_source_day_for_both_cutoffs() -> Result<()> {
    use memoryh::engine::{EvidenceMode, llm::LlmRole, session_date};
    struct DistillRank;
    impl RerankAdapter for DistillRank {
        fn resource_kind(&self) -> ResourceKind {
            ResourceKind::RemoteApi
        }
        fn is_yuanbao(&self) -> bool {
            false
        }
        fn score(&self, _: &str, pairs: &[(&str, &str)], _: Duration) -> Result<Vec<f32>> {
            Ok(pairs
                .iter()
                .map(|(_, d)| if d.contains("switched") { 9.0 } else { 2.0 })
                .collect())
        }
    }
    let dir = tempdir()?;
    let adapter = Arc::new(Fake(Default::default()));
    let planner = CallbackAdapter::new(ResourceKind::RemoteApi, |r: StructuredRequest<'_>| {
        if r.role == LlmRole::Plan {
            return Ok(
                json!({"intent":"lookup","keywords":["tea","coffee"],"subquestions":[],"bridge_needed":false}),
            );
        }
        let fields = &r.schema.native()["properties"];
        if fields.get("memories").is_some() {
            return Ok(
                json!({"memories":[[[1,2],"preference","diet","I switched from tea to coffee.",["tea","coffee"],null]]}),
            );
        }
        let mut v = json!({});
        for k in fields.as_object().unwrap().keys() {
            v[k] = json!([]);
        }
        Ok(v)
    });
    let models = EngineModels::load_with_adapters(
        dir.path(),
        dir.path(),
        dir.path(),
        1,
        None,
        Some(adapter),
        Some(Arc::new(DistillRank)),
    )?
    .with_graph(true)
    .with_derived_views(true)
    .with_llm_router(ModelRouter::new(planner))
    .with_max_hops(1)?;
    let store = MemoryEngine::open(dir.path(), Options::default(), models)?;
    let mut a = mem("D:1", "User: I like tea. Should I try another drink?");
    a.source = "2025-01-01".into();
    let mut b = mem("D:2", "User: Now I choose coffee instead of tea.");
    b.source = "2025-01-03".into();
    let a = a.with_metadata(MemoryMeta {
        tags: vec!["project:m".into(), "preference".into()],
        ..Default::default()
    });
    let b = b.with_metadata(MemoryMeta {
        tags: vec!["project:m".into()],
        ..Default::default()
    });
    store.apply(&[Mutation::Put(a), Mutation::Put(b)])?;
    let start = std::time::Instant::now();
    loop {
        let p = store.retrieve_profiled("Which drink?", 3)?;
        if p.distilled_through_revision == 1 {
            assert!(!p.summary_sources.is_empty());
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(8),
            "did not receive summary"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let both = store.graph(Some("topic:coffee"), "", 10, &QueryContext::default())?;
    assert_eq!(both.edges.len(), 2);
    assert!(
        both.edges
            .iter()
            .all(|link| link.source_ids == ["D:1", "D:2"])
    );
    let mut restricted = QueryContext::default();
    restricted.filter.tags.push("preference".into());
    assert!(store.graph(None, "", 10, &restricted)?.edges.is_empty());
    assert!(store.related("D:1", 10, &restricted)?.is_empty());
    let recall = |exclude_tag| {
        store.retrieve_with_tagged_context(
            "Which drink?",
            Some(1),
            &QueryContext::default(),
            EvidenceMode::Hybrid,
            memoryh::TaggedContext {
                recent: &[("project:m", 2)],
                exclude_tag,
            },
        )
    };
    let (card, background) = recall(None)?;
    assert_eq!(
        card.summary_sources[&card.records[0].memory.id],
        ["D:1", "D:2"]
    );
    assert!(
        background.is_empty(),
        "the card already covers both originals"
    );
    // Only one source is excluded. Its tag is absent from the card's tag
    // intersection, so the per-source visibility check must reject it.
    let (partial, background) = recall(Some("preference"))?;
    assert!(partial.summary_sources.is_empty());
    assert_eq!(partial.ranked_ids, ["D:2"]);
    assert!(background.is_empty());
    let day = session_date("2025-01-02").unwrap();
    let ms = day.midnight().assume_utc().unix_timestamp() * 1000;
    for ctx in [
        QueryContext {
            question_date: Some(day),
            ..Default::default()
        },
        QueryContext {
            as_of_ms: Some(ms),
            ..Default::default()
        },
    ] {
        let p = store.retrieve_with_options("Which drink?", Some(3), &ctx, EvidenceMode::Hybrid)?;
        assert!(
            p.delivery_blocks
                .iter()
                .flat_map(|b| &b.source_ids)
                .all(|id| id != "D:2"),
            "derived evidence must respect every source date"
        );
        assert_eq!(p.ranked_ids, ["D:1"]);
        let page = store.graph(None, "", 10, &ctx)?;
        assert!(page.edges.is_empty());
        assert_eq!(page.nodes.len(), 1);
        assert!(store.related("D:1", 10, &ctx)?.is_empty());
    }
    store.apply(&[Mutation::Retract {
        key: "D:2".into(),
        expected_id: "D:2".into(),
    }])?;
    assert!(
        store
            .graph(Some("topic:coffee"), "", 10, &QueryContext::default())?
            .nodes
            .is_empty()
    );
    Ok(())
}

#[test]
fn earlier_correction_produces_the_same_score_hot_and_cold() -> Result<()> {
    let dir = tempdir()?;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let models = models(dir.path(), calls.clone())?;
    let opts = Options::default().with_vector_storage(VectorStorage::CompactSq8);
    let engine = MemoryEngine::open(dir.path(), opts.clone(), models.clone())?;
    engine.apply(&[
        Mutation::Put(mem("D:1", "I met Alice")),
        Mutation::Put(mem("D:2", "she owns a shop")),
    ])?;
    engine.retrieve_profiled("needle shop", 2)?;
    calls.lock().unwrap().clear();
    let mut next = mem("second", "I met Barbara");
    next.key = "D:1".into();
    engine.apply(&[Mutation::Replace {
        memory: next,
        expected_id: "D:1".into(),
    }])?;
    let profile = engine.retrieve_profiled("needle shop", 2)?;
    assert!(
        calls
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .any(|text| text.contains("Session context: Barbara"))
    );
    let hot = profile.recall_lanes[0]
        .vector
        .iter()
        .find(|h| h.id == "D:2")
        .unwrap()
        .score;
    drop(engine);
    let engine = MemoryEngine::open(dir.path(), opts, models)?;
    let profile = engine.retrieve_profiled("needle shop", 2)?;
    let cold = profile.recall_lanes[0]
        .vector
        .iter()
        .find(|h| h.id == "D:2")
        .unwrap()
        .score;
    assert!(
        (hot - cold).abs() < 1e-5,
        "a cache hit must not change the score at a fixed revision"
    );
    Ok(())
}

#[test]
fn changed_context_can_cross_the_old_sq8_cutoff_after_checkpoint_or_retraction() -> Result<()> {
    use memoryh::engine::{RecallOptions, RecomputeOptions};
    let dir = tempdir()?;
    let models = models(dir.path(), Default::default())?
        .with_recall_options(RecallOptions {
            vector_limit: 1,
            ..Default::default()
        })
        .with_recompute_options(RecomputeOptions {
            max_recompute: 1,
            ..Default::default()
        });
    let options = Options {
        vector_storage: VectorStorage::CompactSq8,
        segment_bytes: 64,
        ..Default::default()
    };
    let engine = MemoryEngine::open(dir.path(), options.clone(), models.clone())?;
    let winner = |engine: &MemoryEngine| -> Result<String> {
        let p = engine.retrieve_profiled("needle shop", 1)?;
        assert!(p.recomputed_vectors <= 1);
        Ok(p.recall_lanes[0].vector[0].id.clone())
    };
    engine.apply(&[
        Mutation::Put(mem("D:1", "past Barbara")),
        Mutation::Put(mem("D:2", "she owns a shop")),
        Mutation::Put(mem("other", "rival shop")),
    ])?;
    assert_eq!(winner(&engine)?, "other");
    engine.apply(&[Mutation::Retract {
        key: "D:1".into(),
        expected_id: "D:1".into(),
    }])?;
    assert_eq!(winner(&engine)?, "D:2");
    engine.compact_vectors()?;
    drop(engine);
    let engine = MemoryEngine::open(dir.path(), options, models)?;
    assert_eq!(winner(&engine)?, "D:2");
    // Inserting an earlier turn out of order restores the original context.
    let mut again = mem("again", "past Barbara");
    again.key = "D:1".into();
    engine.apply(&[Mutation::Put(again)])?;
    assert_eq!(winner(&engine)?, "other");
    Ok(())
}

#[test]
fn sq8_excludes_stale_scores_before_selecting_the_boundary() -> Result<()> {
    use memoryh::engine::RecallOptions;
    for (limit, edits) in [(1, 4), (1, 5), (128, 16)] {
        let dir = tempdir()?;
        let model = models(dir.path(), Default::default())?.with_recall_options(RecallOptions {
            vector_limit: limit,
            ..Default::default()
        });
        let options = Options::default().with_vector_storage(VectorStorage::CompactSq8);
        let open = || MemoryEngine::open(dir.path(), options.clone(), model.clone());
        let engine = open()?;
        let mut batch = vec![Mutation::Put(mem("D:1", "I met Barbara"))];
        for i in 2..edits + 2 {
            batch.push(Mutation::Put(mem(&format!("D:{i}"), "temporary bakery")));
        }
        for i in 0..limit {
            batch.push(Mutation::Put(mem(&format!("R{i:03}"), "rival")));
        }
        engine.apply(&batch)?;
        engine.apply(&[Mutation::Retract {
            key: "D:1".into(),
            expected_id: "D:1".into(),
        }])?;
        let check = |engine: &MemoryEngine| -> Result<()> {
            let p = engine.retrieve_profiled("Sourdough", 1)?;
            let lane = &p.recall_lanes[0];
            assert!(lane.keyword.is_empty());
            assert_eq!(p.scoped_vectors, edits);
            assert!(p.recomputed_vectors <= 16);
            assert_eq!(lane.vector.len(), limit);
            assert!(
                lane.vector
                    .iter()
                    .all(|h| h.id.starts_with('R') && h.score > 0.8),
                "{:?}",
                lane.vector.last()
            );
            Ok(())
        };
        check(&engine)?;
        engine.compact_vectors()?;
        drop(engine);
        check(&open()?)?;
    }
    Ok(())
}

#[test]
fn new_turn_uses_its_own_input_when_a_duplicate_producer_masks_a_move() -> Result<()> {
    use memoryh::engine::RecomputeOptions;
    for storage in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        for move_first in [true, false] {
            let dir = tempdir()?;
            let calls = Arc::new(Mutex::new(Vec::new()));
            let model =
                models(dir.path(), calls.clone())?.with_recompute_options(RecomputeOptions {
                    max_recompute: 0,
                    cache_capacity: 0,
                    ..Default::default()
                });
            let open = || {
                MemoryEngine::open(
                    dir.path(),
                    Options::default().with_vector_storage(storage),
                    model.clone(),
                )
            };
            let engine = open()?;
            let mut first = vec![Mutation::Put(mem("D:1", "I met Barbara"))];
            first.extend((0..128).map(|i| Mutation::Put(mem(&format!("R{i:03}"), "rival"))));
            engine.apply(&first)?;
            let mut away = mem("moved", "I met Barbara").with_metadata(MemoryMeta {
                namespace: Some("other".into()),
                ..Default::default()
            });
            away.key = "D:1".into();
            let mut edits = [
                Mutation::Put(mem("D:2", "she owns a bakery")),
                Mutation::Put(mem("D:0", "I met Barbara")),
                Mutation::Replace {
                    expected_id: "D:1".into(),
                    memory: away,
                },
                Mutation::Retract {
                    key: "D:0".into(),
                    expected_id: "D:0".into(),
                },
            ];
            if !move_first {
                edits.swap(2, 3);
            }
            assert_eq!(engine.apply(&edits)?, 2);
            assert!(
                calls
                    .lock()
                    .unwrap()
                    .iter()
                    .flatten()
                    .any(|t| t == "[Session context: Barbara]\nshe owns a bakery")
            );
            let check = |db: &MemoryEngine| -> Result<()> {
                assert!(db.get_at("D:0", 2)?.is_none());
                let result = db.retrieve_profiled("Sourdough", 1)?;
                assert_eq!(
                    result.scoped_vectors, 1,
                    "{storage:?} move_first={move_first}"
                );
                assert_eq!(result.recomputed_vectors, 0);
                assert_eq!(result.recall_lanes[0].vector[0].id, "D:2");
                assert_eq!(result.records[0].memory.id, "D:2");
                Ok(())
            };
            check(&engine)?;
            engine.compact_vectors()?;
            drop(engine);
            check(&open()?)?;
        }
    }
    Ok(())
}

#[test]
fn moving_a_predecessor_out_of_the_unnamed_namespace_invalidates_its_context() -> Result<()> {
    for storage in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        for path in ["replace", "retract-put", "replace-twice"] {
            check_namespace_move(storage, path)?;
        }
    }
    Ok(())
}

fn check_namespace_move(storage: VectorStorage, path: &str) -> Result<()> {
    use memoryh::engine::RecomputeOptions;
    let dir = tempdir()?;
    let opts = Options::default().with_vector_storage(storage);
    let model = models(dir.path(), Default::default())?;
    let open = |max_recompute| {
        MemoryEngine::open(
            dir.path(),
            opts.clone(),
            model.clone().with_recompute_options(RecomputeOptions {
                max_recompute,
                ..Default::default()
            }),
        )
    };
    let engine = open(0)?;
    let mut rows = vec![
        Mutation::Put(mem("D:1", "I met Barbara")),
        Mutation::Put(mem("D:2", "she owns a bakery")),
    ];
    rows.extend((0..128).map(|i| Mutation::Put(mem(&format!("R{i:03}"), "rival"))));
    engine.apply(&rows)?;
    let before = engine.retrieve_profiled("Sourdough", 1)?;
    assert!(before.recall_lanes[0].vector.iter().all(|h| h.id != "D:2"));
    // The displaced row already belongs to a previous checkpoint.
    engine.compact_vectors()?;
    let mut moved = mem("moved", "I met Barbara").with_metadata(MemoryMeta {
        namespace: Some("other".into()),
        ..Default::default()
    });
    moved.key = "D:1".into();
    let replace = |expected_id: &str, memory| Mutation::Replace {
        expected_id: expected_id.into(),
        memory,
    };
    let retract = |expected_id: &str| Mutation::Retract {
        key: "D:1".into(),
        expected_id: expected_id.into(),
    };
    let mut intermediate = mem("intermediate", "no names");
    intermediate.key = "D:1".into();
    let edits = match path {
        "replace" => vec![replace("D:1", moved)],
        "retract-put" => vec![retract("D:1"), Mutation::Put(moved)],
        "replace-twice" => vec![replace("D:1", intermediate), replace("intermediate", moved)],
        _ => unreachable!(),
    };
    engine.apply(&edits)?;
    let check = |engine: &MemoryEngine| -> Result<()> {
        for as_of_ms in [None, Some(1000)] {
            let context = QueryContext {
                as_of_ms,
                ..Default::default()
            };
            let p = engine.retrieve_profiled_with_context("Sourdough", Some(1), &context)?;
            assert_eq!(p.scoped_vectors, 1, "{storage:?} {path} {as_of_ms:?}");
            assert_eq!(p.recall_lanes[0].vector[0].id, "D:2");
            assert_eq!(p.records[0].memory.id, "D:2");
            assert!(!p.ranked_ids.iter().any(|id| id == "moved"));
        }
        Ok(())
    };
    check(&engine)?;
    engine.apply(&[Mutation::Retract {
        key: "D:1".into(),
        expected_id: "moved".into(),
    }])?;
    check(&engine)?;
    // A temporary restoration is invisible outside its transaction.
    let mut temporary = mem("temporary", "I met Barbara");
    temporary.key = "D:1".into();
    engine.apply(&[Mutation::Put(temporary), retract("temporary")])?;
    check(&engine)?;
    engine.apply(&[Mutation::Put(mem("decoy", "other text").with_metadata(
        MemoryMeta {
            namespace: Some("unrelated".into()),
            ..Default::default()
        },
    ))])?;
    check(&engine)?;
    engine.compact_vectors()?;
    engine.apply(&[Mutation::Retract {
        key: "decoy".into(),
        expected_id: "decoy".into(),
    }])?;
    engine.compact_vectors()?;
    check(&engine)?;
    drop(engine);
    check(&open(0)?)?;
    let engine = open(16)?;
    check(&engine)?;
    // Once the original input is restored, the displacement is gone.
    let mut restored = mem("restored", "I met Barbara");
    restored.key = "D:1".into();
    engine.apply(&[Mutation::Put(restored)])?;
    assert_eq!(engine.retrieve_profiled("Sourdough", 1)?.scoped_vectors, 0);
    // The restored source is newer than D:2, but the committed input
    // matches the stored vector again. A second departure must still count.
    let mut again = mem("again", "I met Barbara").with_metadata(MemoryMeta {
        namespace: Some("other".into()),
        ..Default::default()
    });
    again.key = "D:1".into();
    engine.apply(&[replace("restored", again)])?;
    check(&engine)?;
    let mut returned = mem("returned", "I met Barbara");
    returned.key = "D:1".into();
    engine.apply(&[replace("again", returned)])?;
    assert_eq!(engine.retrieve_profiled("Sourdough", 1)?.scoped_vectors, 0);
    // A final ordinary edit also invalidates the old header. Neither a
    // transient named version nor a later retraction changes this result.
    let mut away = mem("away", "I met Barbara").with_metadata(MemoryMeta {
        namespace: Some("other".into()),
        ..Default::default()
    });
    away.key = "D:1".into();
    let mut back = mem("back", "no names");
    back.key = "D:1".into();
    engine.apply(&[replace("returned", away), replace("away", back)])?;
    check(&engine)?;
    engine.apply(&[retract("back")])?;
    check(&engine)?;
    engine.compact_vectors()?;
    drop(engine);
    check(&open(0)?)?;
    Ok(())
}

#[test]
fn unrelated_namespace_never_reencodes_already_refreshed_inputs() -> Result<()> {
    for storage in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        let dir = tempdir()?;
        let seen = Arc::new(Mutex::new(Vec::new()));
        let model = models(dir.path(), seen.clone())?.with_recompute_options(
            memoryh::engine::RecomputeOptions {
                max_recompute: 0,
                cache_capacity: 0,
                ..Default::default()
            },
        );
        let open = || {
            MemoryEngine::open(
                dir.path(),
                Options::default().with_vector_storage(storage),
                model.clone(),
            )
        };
        let engine = open()?;
        let mut batch = Vec::new();
        let mut retired = Vec::new();
        for s in 0..10 {
            let key = format!("D{s}:1");
            batch.push(Mutation::Put(mem(&key, "I met Barbara")));
            retired.push(Mutation::Retract {
                key: key.clone(),
                expected_id: key,
            });
            for n in 2..18 {
                batch.push(Mutation::Put(mem(
                    &format!("D{s}:{n}"),
                    &format!("temporary bakery {s} {n}"),
                )));
            }
        }
        engine.apply(&batch)?;
        seen.lock().unwrap().clear();
        engine.apply(&retired)?;
        assert_eq!(
            seen.lock()
                .unwrap()
                .iter()
                .flatten()
                .filter(|s| s.starts_with("temporary bakery"))
                .count(),
            160
        );
        let check = |engine: &MemoryEngine| -> Result<_> {
            seen.lock().unwrap().clear();
            let p = engine.retrieve_profiled("Sourdough", 1)?;
            assert_eq!((p.scoped_vectors, p.recomputed_vectors), (160, 0));
            assert!(
                !seen
                    .lock()
                    .unwrap()
                    .iter()
                    .flatten()
                    .any(|t| t.contains("temporary bakery"))
            );
            Ok(p.records[0].memory.id.clone())
        };
        let first = check(&engine)?;
        engine.apply(&[Mutation::Put(mem("decoy", "unrelated").with_metadata(
            MemoryMeta {
                namespace: Some("other".into()),
                ..Default::default()
            },
        ))])?;
        assert_eq!(check(&engine)?, first);
        drop(engine);
        let engine = open()?;
        assert_eq!(check(&engine)?, first);
        engine.apply(&[Mutation::Retract {
            key: "decoy".into(),
            expected_id: "decoy".into(),
        }])?;
        assert_eq!(check(&engine)?, first);
        // A temporary producer cannot have contributed to any old vector.
        // A new successor encoded between its put and move did see it.
        let mut transient = mem("transient", "I met Barbara");
        transient.key = "D0:0".into();
        let mut moved = mem("moved", "I met Barbara").with_metadata(MemoryMeta {
            namespace: Some("other".into()),
            ..Default::default()
        });
        moved.key = transient.key.clone();
        let mut added = mem("new", "new bakery");
        added.key = "D0:1".into();
        engine.apply(&[
            Mutation::Put(transient),
            Mutation::Put(added),
            Mutation::Replace {
                expected_id: "transient".into(),
                memory: moved,
            },
        ])?;
        assert_eq!(
            seen.lock()
                .unwrap()
                .iter()
                .flatten()
                .filter(|s| *s == "new bakery")
                .count(),
            1
        );
        let verify = |engine: &MemoryEngine| -> Result<()> {
            seen.lock().unwrap().clear();
            assert_eq!(
                engine.retrieve_profiled("Sourdough", 1)?.scoped_vectors,
                161
            );
            let calls = seen.lock().unwrap();
            assert!(!calls.iter().flatten().any(|t| t == "new bakery"));
            assert!(
                !calls
                    .iter()
                    .flatten()
                    .any(|t| t.contains("temporary bakery"))
            );
            Ok(())
        };
        verify(&engine)?;
        engine.compact_vectors()?;
        drop(engine);
        verify(&open()?)?;
    }
    Ok(())
}

#[test]
fn speculative_scores_obey_the_planned_waves_even_after_invisible_edits() -> Result<()> {
    use std::sync::Condvar;
    #[derive(Default)]
    struct ProbeGate {
        scored: Mutex<usize>,
        ready: Condvar,
    }
    struct Ranker(Arc<ProbeGate>);
    impl RerankAdapter for Ranker {
        fn resource_kind(&self) -> ResourceKind {
            ResourceKind::RemoteApi
        }
        fn is_yuanbao(&self) -> bool {
            false
        }
        fn calibration(&self) -> Option<memoryh::engine::ScoreCalibration> {
            Some(memoryh::engine::ScoreCalibration::LogOdds)
        }
        fn score(&self, _: &str, pairs: &[(&str, &str)], _: Duration) -> Result<Vec<f32>> {
            *self.0.scored.lock().unwrap() += pairs.len();
            self.0.ready.notify_one();
            Ok(pairs
                .iter()
                .map(|(_, text)| {
                    if text.contains("r020") {
                        10.
                    } else if text.contains("r000") {
                        6.
                    } else if text.contains("r001") {
                        5.5
                    } else {
                        -2.
                    }
                })
                .collect())
        }
    }
    for tagged in [false, true] {
        let dir = tempdir()?;
        let gate = Arc::new(ProbeGate::default());
        let wait = gate.clone();
        let planner = CallbackAdapter::new(
            ResourceKind::RemoteApi,
            move |_: StructuredRequest<'_>| {
                // Hold the plan until the speculative scorer has submitted its
                // wave. A disabled probe fails this assertion instead of hanging.
                let (n, _) = wait
                    .ready
                    .wait_timeout_while(wait.scored.lock().unwrap(), Duration::from_secs(5), |n| {
                        *n == 0
                    })
                    .unwrap();
                assert_eq!(*n, 16);
                Ok(
                    json!({"intent":"lookup","keywords":["needle","shop"],"subquestions":[],"bridge_needed":false}),
                )
            },
        );
        let model = models(dir.path(), Default::default())?
            .with_rerank_adapter(Ranker(gate.clone()))?
            .with_llm_router(ModelRouter::new(planner));
        let open = || MemoryEngine::open(dir.path(), Options::default(), model.clone());
        let engine = open()?;
        let fields = |scope: &str| MemoryMeta {
            namespace: (!tagged).then(|| scope.into()),
            tags: if tagged { vec![scope.into()] } else { vec![] },
            ..Default::default()
        };
        let mut batch = (0..80)
            .map(|i| {
                let id = format!("r{i:03}");
                Mutation::Put(
                    mem(&id, &format!("needle shop product {id}")).with_metadata(fields("A")),
                )
            })
            .collect::<Vec<_>>();
        batch.push(Mutation::Put(
            mem("D:1", "I met Barbara").with_metadata(fields("B")),
        ));
        batch.push(Mutation::Put(
            mem("D:2", "she owns a bakery").with_metadata(fields("B")),
        ));
        engine.apply(&batch)?;
        let scope = fields("A");
        let context = QueryContext {
            filter: memoryh::MemoryFilter {
                namespace: scope.namespace,
                tags: scope.tags,
            },
            ..Default::default()
        };
        let check = |engine: &MemoryEngine| -> Result<()> {
            *gate.scored.lock().unwrap() = 0;
            let p = engine.retrieve_profiled_with_context("needle shop", Some(3), &context)?;
            assert!(p.probe_accepted);
            assert_eq!(
                (p.probe_pairs, p.direct_pairs, p.scored_pairs),
                (16, 64, 64)
            );
            assert_eq!(*gate.scored.lock().unwrap(), 64);
            assert_eq!((p.scoped_vectors, p.recomputed_vectors), (0, 0));
            assert_eq!(
                p.records
                    .iter()
                    .map(|r| r.memory.id.as_str())
                    .collect::<Vec<_>>(),
                ["r020", "r000", "r001"]
            );
            Ok(())
        };
        check(&engine)?;
        let mut edit = mem("new", "I met Cynthia").with_metadata(fields("B"));
        edit.key = "D:1".into();
        engine.apply(&[Mutation::Replace {
            expected_id: "D:1".into(),
            memory: edit,
        }])?;
        check(&engine)?;
        drop(engine);
        check(&open()?)?;
    }
    Ok(())
}

#[test]
fn speculative_lookup_never_duplicates_optional_or_mandatory_embeddings() -> Result<()> {
    use memoryh::engine::{RecomputeOptions, ScoreCalibration};
    struct Calibrated;
    impl RerankAdapter for Calibrated {
        fn resource_kind(&self) -> ResourceKind {
            ResourceKind::RemoteApi
        }
        fn is_yuanbao(&self) -> bool {
            false
        }
        fn calibration(&self) -> Option<ScoreCalibration> {
            Some(ScoreCalibration::LogOdds)
        }
        fn score(&self, _: &str, pairs: &[(&str, &str)], _: Duration) -> Result<Vec<f32>> {
            Ok(vec![3.; pairs.len()])
        }
    }
    for scoped in [false, true] {
        let dir = tempdir()?;
        let calls = Arc::new(Mutex::new(Vec::new()));
        let planner = CallbackAdapter::new(
            ResourceKind::RemoteApi,
            move |_: StructuredRequest<'_>| {
                std::thread::sleep(Duration::from_millis(100));
                let questions = if scoped {
                    vec![]
                } else {
                    vec!["When was the lease signed?", "When did school change?"]
                };
                Ok(
                    json!({"intent":"lookup","keywords":["lease","school"],"subquestions":questions,"bridge_needed":false}),
                )
            },
        );
        let model = models(dir.path(), calls.clone())?
            .with_rerank_adapter(Calibrated)?
            .with_llm_router(ModelRouter::new(planner))
            .with_recompute_options(RecomputeOptions {
                cache_capacity: 0,
                ..Default::default()
            });
        let storage = if scoped {
            VectorStorage::Fp32
        } else {
            VectorStorage::CompactSq8
        };
        let engine = MemoryEngine::open(
            dir.path(),
            Options::default().with_vector_storage(storage),
            model,
        )?;
        let mut batch = Vec::new();
        for i in 0..4 {
            if scoped {
                batch.push(Mutation::Put(
                    mem(&format!("D{i}:1"), "I met Barbara").with_metadata(MemoryMeta {
                        timestamp_ms: Some(3000),
                        ..Default::default()
                    }),
                ));
            }
            for n in 2..18 {
                batch.push(Mutation::Put(mem(
                    &format!("D{i}:{n}"),
                    &format!("bakery number {i} {n}"),
                )));
            }
        }
        engine.apply(&batch)?;
        calls.lock().unwrap().clear();
        let context = QueryContext {
            as_of_ms: scoped.then_some(1000),
            ..Default::default()
        };
        let p = engine.retrieve_profiled_with_context(
            "Which came first, signing the lease or changing schools?",
            Some(5),
            &context,
        )?;
        let count = calls
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .filter(|s| s.contains("bakery number"))
            .count();
        assert_eq!(p.variants.len(), if scoped { 1 } else { 3 });
        assert_eq!(
            (p.recomputed_vectors, p.scoped_vectors),
            if scoped { (0, 64) } else { (16, 0) }
        );
        assert_eq!(count, p.recomputed_vectors + p.scoped_vectors);
        assert_eq!(p.probe_pairs, 0);
    }
    Ok(())
}

#[test]
fn scoped_refinement_finds_early_matches_among_many_hidden_predecessors() -> Result<()> {
    use memoryh::engine::{RecallOptions, RecomputeOptions};
    let dir = tempdir()?;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let models = models(dir.path(), calls.clone())?
        .with_recall_options(RecallOptions {
            vector_limit: 1,
            ..Default::default()
        })
        .with_recompute_options(RecomputeOptions {
            max_recompute: 2,
            ..Default::default()
        });
    let engine = MemoryEngine::open(
        dir.path(),
        Options::default().with_vector_storage(VectorStorage::CompactSq8),
        models,
    )?;
    let mut batch = Vec::new();
    for i in 0..128 {
        batch.push(Mutation::Put(
            mem(&format!("D{i}:1"), "past Barbara").with_metadata(MemoryMeta {
                timestamp_ms: Some(3000),
                ..Default::default()
            }),
        ));
        let body = if i == 0 {
            "needle shop"
        } else {
            "she likes tea"
        };
        batch.push(Mutation::Put(mem(&format!("D{i}:2"), body).with_metadata(
            MemoryMeta {
                tags: vec!["public".into()],
                timestamp_ms: Some(1000),
                ..Default::default()
            },
        )));
    }
    for id in ["other1", "other2"] {
        batch.push(Mutation::Put(mem(id, "rival").with_metadata(MemoryMeta {
            tags: vec!["public".into()],
            ..Default::default()
        })));
    }
    engine.apply(&batch)?;
    calls.lock().unwrap().clear();
    for ctx in [
        QueryContext {
            as_of_ms: Some(2000),
            ..Default::default()
        },
        QueryContext {
            filter: memoryh::MemoryFilter {
                tags: vec!["public".into()],
                ..Default::default()
            },
            ..Default::default()
        },
    ] {
        let p = engine.retrieve_profiled_with_context("needle shop", Some(1), &ctx)?;
        assert_eq!(p.recall_lanes[0].vector[0].id, "D0:2");
        // The exact scoped winner is well above both approximate rivals.
        // Their mutual tie is no longer at the requested boundary.
        assert_eq!((p.recomputed_vectors, p.scoped_vectors), (0, 1));
    }
    let calls = calls.lock().unwrap();
    assert!(calls.iter().flatten().all(|text| text != "rival"));
    assert!(
        calls
            .iter()
            .flatten()
            .all(|text| !text.contains("Barbara") && !text.contains("she likes tea"))
    );
    Ok(())
}

#[test]
fn wide_visibility_changes_do_not_evict_the_sq8_boundary_cache() -> Result<()> {
    use memoryh::engine::{RecallOptions, RecomputeOptions};
    let dir = tempdir()?;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let models = models(dir.path(), calls.clone())?
        .with_recall_options(RecallOptions {
            vector_limit: 1,
            ..Default::default()
        })
        .with_recompute_options(RecomputeOptions {
            max_recompute: 2,
            cache_capacity: 2,
            ..Default::default()
        });
    let engine = MemoryEngine::open(
        dir.path(),
        Options::default().with_vector_storage(VectorStorage::CompactSq8),
        models,
    )?;
    let visible = |id: &str, body: &str| {
        Mutation::Put(mem(id, body).with_metadata(MemoryMeta {
            tags: vec!["public".into()],
            ..Default::default()
        }))
    };
    let mut batch = vec![
        visible("left", "rival left"),
        visible("right", "rival right"),
    ];
    for i in 0..3 {
        batch.push(Mutation::Put(mem(&format!("D{i}:1"), "past Barbara")));
        batch.push(visible(&format!("D{i}:2"), &format!("rival scoped {i}")));
    }
    engine.apply(&batch)?;
    let mut ctx = QueryContext::default();
    ctx.filter.tags.push("public".into());
    for cold in [true, false] {
        calls.lock().unwrap().clear();
        let p = engine.retrieve_profiled_with_context("needle shop", Some(1), &ctx)?;
        assert_eq!((p.recomputed_vectors, p.scoped_vectors), (2, 3));
        let seen = calls.lock().unwrap();
        for text in ["rival left", "rival right"] {
            assert_eq!(seen.iter().flatten().any(|t| t == text), cold, "{seen:?}");
        }
        assert!(seen.iter().flatten().all(|t| !t.contains("Barbara")));
    }
    Ok(())
}

#[test]
fn timestamp_precision_overrides_and_scopes_survive_checkpoint_reopen() -> Result<()> {
    use memoryh::engine::session_date;
    let dir = tempdir()?;
    let models = models(dir.path(), Default::default())?;
    let options = Options {
        segment_bytes: 50,
        ..Default::default()
    };
    let engine = MemoryEngine::open(dir.path(), options.clone(), models.clone())?;
    let cutoff = session_date("2025-01-02").unwrap();
    let ms = cutoff.midnight().assume_utc().unix_timestamp() * 1000 + 500;
    for (id, source, stamp, namespace) in [
        ("visible", "2025-01-03", Some(ms), "blue"),
        ("one-ms-late", "2025-01-01", Some(ms + 1), "blue"),
        ("override", "2025-01-03", None, "blue"),
        ("hidden", "", None, "blue"),
        ("unrelated", "", None, "red"),
    ] {
        let mut m = mem(id, "needle shop").with_metadata(MemoryMeta {
            namespace: Some(namespace.into()),
            timestamp_ms: stamp,
            tags: vec!["some".into()],
            ..Default::default()
        });
        m.source = source.into();
        engine.apply(&[Mutation::Put(m)])?;
    }
    let mut context = QueryContext {
        as_of_ms: Some(ms),
        question_date: Some(cutoff),
        filter: memoryh::MemoryFilter {
            namespace: Some("blue".into()),
            tags: vec!["some".into()],
        },
        ..Default::default()
    };
    context.session_dates.insert("override".into(), cutoff);
    context
        .session_dates
        .insert("hidden".into(), cutoff.next_day().unwrap());
    context
        .session_dates
        .insert("one-ms-late".into(), cutoff.previous_day().unwrap());
    let check = |engine: &MemoryEngine| -> Result<()> {
        let p = engine.retrieve_profiled_with_context("needle shop", Some(5), &context)?;
        for hits in [&p.recall_lanes[0].vector, &p.recall_lanes[0].keyword] {
            let mut ids = hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>();
            ids.sort_unstable();
            assert_eq!(ids, ["override", "visible"]);
        }
        Ok(())
    };
    check(&engine)?;
    engine.compact_vectors()?;
    drop(engine);
    let engine = MemoryEngine::open(dir.path(), options, models)?;
    check(&engine)?;
    assert_eq!(
        engine
            .retrieve_profiled_with_context(
                "needle shop",
                Some(5),
                &QueryContext {
                    filter: context.filter,
                    ..Default::default()
                }
            )?
            .recall_lanes[0]
            .vector
            .len(),
        4
    );
    Ok(())
}

#[test]
fn tagged_context_uses_the_ranked_query_scope_and_visible_time() -> Result<()> {
    let dir = tempdir()?;
    let models = models(dir.path(), Arc::default())?;
    let engine = MemoryEngine::open(dir.path(), Options::default(), models)?;
    let entry = |id: &str, ns: &str, ms: i64, tags: &[&str]| {
        Mutation::Put(mem(id, "needle shop").with_metadata(MemoryMeta {
            namespace: Some(ns.into()),
            timestamp_ms: Some(ms),
            tags: tags.iter().map(|t| t.to_string()).collect(),
            ..Default::default()
        }))
    };
    let tags = &["group", "pref"];
    let mut rows = vec![entry("old", "mine", 10, tags)];
    for n in 0..256 {
        rows.push(entry(&format!("hidden{n}"), "mine", 30, tags));
    }
    rows.push(entry("both", "mine", 20, &["group", "pref", "task"]));
    rows.push(entry("wrong-tag", "mine", 10, &["pref"]));
    rows.push(entry("wrong-ns", "other", 10, tags));
    engine.apply(&rows)?;
    let ctx = QueryContext {
        filter: memoryh::MemoryFilter {
            namespace: Some("mine".into()),
            tags: vec!["group".into()],
        },
        as_of_ms: Some(20),
        ..Default::default()
    };
    let (profile, extra) = engine.retrieve_with_tagged_context(
        "needle shop",
        Some(1),
        &ctx,
        memoryh::engine::EvidenceMode::OriginalsOnly,
        memoryh::TaggedContext {
            recent: &[("missing", 1), ("pref", 2), ("task", 1)],
            ..Default::default()
        },
    )?;
    assert_eq!(profile.records.len(), 1);
    let mut ids: Vec<_> = profile
        .records
        .iter()
        .chain(&extra)
        .map(|r| r.memory.id.as_str())
        .collect();
    ids.sort_unstable();
    assert_eq!(
        ids,
        ["both", "old"],
        "the same original must only be read once"
    );
    for (question, k) in [("needle shop", Some(0)), ("   ", Some(1))] {
        let (empty, recent) = engine.retrieve_with_tagged_context(
            question,
            k,
            &ctx,
            memoryh::engine::EvidenceMode::OriginalsOnly,
            memoryh::TaggedContext {
                recent: &[("pref", 2)],
                exclude_tag: Some("task"),
            },
        )?;
        assert!(empty.records.is_empty());
        assert_eq!(
            recent
                .iter()
                .map(|r| r.memory.id.as_str())
                .collect::<Vec<_>>(),
            ["old"]
        );
    }
    Ok(())
}

#[test]
fn excluded_tags_do_not_reach_either_ranked_lane_or_neighbor_evidence() -> Result<()> {
    let dir = tempdir()?;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let engine = MemoryEngine::open(
        dir.path(),
        Options::default().with_vector_storage(VectorStorage::CompactSq8),
        models(dir.path(), calls.clone())?,
    )?;
    let entry = |id: &str, body: &str, ms: i64, private: bool| {
        let mut meta = MemoryMeta {
            namespace: Some("mine".into()),
            timestamp_ms: Some(ms),
            tags: vec!["project:m".into()],
            ..Default::default()
        };
        if private {
            meta.tags.push("preference".into());
            meta.entities.push("Barbara".into());
        }
        Mutation::Put(mem(id, body).with_metadata(meta))
    };
    engine.apply(&[
        entry("chat:1", "needle shop Barbara", 10, true),
        entry("chat:2", "needle shop", 20, false),
        entry("chat:3", "needle shop future", 30, false),
    ])?;
    let ctx = QueryContext {
        filter: memoryh::MemoryFilter {
            namespace: Some("mine".into()),
            tags: Vec::new(),
        },
        as_of_ms: Some(20),
        ..Default::default()
    };
    let mode = memoryh::engine::EvidenceMode::OriginalsOnly;
    let (p, extra) = engine.retrieve_with_tagged_context(
        "needle shop",
        Some(1),
        &ctx,
        mode,
        memoryh::TaggedContext {
            recent: &[("preference", 2), ("project:m", 2)],
            exclude_tag: Some("preference"),
        },
    )?;
    assert_eq!(p.ranked_ids, ["chat:2"]);
    assert!(extra.is_empty());
    for hits in [&p.recall_lanes[0].keyword, &p.recall_lanes[0].vector] {
        assert_eq!(
            hits.iter().map(|hit| hit.id.as_str()).collect::<Vec<_>>(),
            ["chat:2"]
        );
    }
    assert!(!p.delivery_blocks.is_empty());
    for block in p.delivery_blocks {
        assert!(block.source_ids.iter().all(|id| id == "chat:2"));
        assert!(!block.text.contains("Barbara") && !block.text.contains("future"));
    }
    assert!(
        calls
            .lock()
            .unwrap()
            .iter()
            .skip(1)
            .flatten()
            .all(|text| !text.contains("Barbara"))
    );
    let unmasked = engine.retrieve_with_options("needle shop", Some(3), &ctx, mode)?;
    assert!(unmasked.ranked_ids.iter().any(|id| id == "chat:1"));
    Ok(())
}

#[test]
fn hiding_a_predecessor_restores_an_out_of_pool_semantic_hit_in_both_formats() -> Result<()> {
    use memoryh::engine::{EvidenceMode, RecomputeOptions};
    for storage in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        let dir = tempdir()?;
        let calls = Arc::new(Mutex::new(Vec::new()));
        let models = models(dir.path(), calls.clone())?.with_recompute_options(RecomputeOptions {
            // Disabling optional quantization refinement must not disable isolation.
            max_recompute: 0,
            ..Default::default()
        });
        let options = Options {
            segment_bytes: 256,
            vector_storage: storage,
            ..Default::default()
        };
        let open = || MemoryEngine::open(dir.path(), options.clone(), models.clone());
        let engine = open()?;
        engine.apply(&[
            Mutation::Put(mem("D:1", "I met Barbara").with_metadata(MemoryMeta {
                tags: vec!["preference".into()],
                entities: vec!["Barbara".into()],
                timestamp_ms: Some(3000),
                ..Default::default()
            })),
            Mutation::Put(mem("D:2", "she owns a bakery").with_metadata(MemoryMeta {
                tags: vec!["public".into()],
                ..Default::default()
            })),
        ])?;
        let rivals = (0..132)
            .map(|n| {
                Mutation::Put(
                    mem(&format!("Z{n:03}"), &format!("rival document {n}")).with_metadata(
                        MemoryMeta {
                            tags: vec!["public".into()],
                            ..Default::default()
                        },
                    ),
                )
            })
            .collect::<Vec<_>>();
        engine.apply(&rivals)?;
        let check = |engine: &MemoryEngine, before_correction: bool| -> Result<()> {
            let query = |ctx: &QueryContext, exclude_tag| {
                engine
                    .retrieve_with_tagged_context(
                        "Sourdough",
                        Some(1),
                        ctx,
                        EvidenceMode::OriginalsOnly,
                        memoryh::TaggedContext {
                            recent: &[],
                            exclude_tag,
                        },
                    )
                    .map(|(p, _)| p)
            };
            let full = QueryContext::default();
            let check_full = |p: &memoryh::engine::SearchProfile| {
                assert_eq!(p.recall_lanes[0].vector.len(), 128);
                if before_correction {
                    assert_eq!(p.scoped_vectors, 0);
                    assert!(!p.recall_lanes[0].vector.iter().any(|h| h.id == "D:2"));
                } else {
                    assert_eq!(p.scoped_vectors, 1);
                    assert_eq!(p.recall_lanes[0].vector[0].id, "D:2");
                    assert_eq!(p.records[0].memory.id, "D:2");
                }
            };
            check_full(&query(&full, None)?);
            calls.lock().unwrap().clear();
            let mut positive = QueryContext::default();
            positive.filter.tags.push("public".into());
            let earlier = QueryContext {
                as_of_ms: Some(2000),
                ..Default::default()
            };
            for (ctx, exclude) in [
                (&full, Some("preference")),
                (&positive, None),
                (&earlier, None),
                (&earlier, Some("preference")),
            ] {
                let p = query(ctx, exclude)?;
                let lane = &p.recall_lanes[0];
                assert!(lane.keyword.is_empty());
                assert_eq!(lane.vector.len(), 128);
                assert_eq!(lane.vector[0].id, "D:2");
                assert!((lane.vector[0].score - 1.).abs() < 1e-5);
                assert_eq!(p.records[0].memory.id, "D:2");
                assert_eq!((p.recomputed_vectors, p.scoped_vectors), (0, 1));
            }
            {
                let calls = calls.lock().unwrap();
                assert!(calls.iter().flatten().all(|text| !text.contains("Barbara")));
                assert_eq!(
                    calls
                        .iter()
                        .flatten()
                        .filter(|s| s.as_str() == "she owns a bakery")
                        .count(),
                    usize::from(before_correction)
                );
            }
            check_full(&query(&full, None)?);
            Ok(())
        };
        check(&engine, true)?;
        // Separate the new source's score from the target even in SQ8.
        let mut correction = mem("without-name", "past correction");
        correction.key = "D:1".into();
        engine.apply(&[Mutation::Replace {
            expected_id: "D:1".into(),
            memory: correction.with_metadata(MemoryMeta {
                tags: vec!["preference".into()],
                timestamp_ms: Some(3000),
                ..Default::default()
            }),
        }])?;
        // The visible input is unchanged, even though no current turn
        // produces the old anchor. It must still be scored on a cold open.
        check(&engine, false)?;
        drop(engine);
        let engine = open()?;
        check(&engine, false)?;
        engine.apply(&[Mutation::Retract {
            key: "D:1".into(),
            expected_id: "without-name".into(),
        }])?;
        check(&engine, false)?;
        drop(engine);
        check(&open()?, false)?;
    }
    Ok(())
}

#[test]
fn scoped_exact_scores_compete_at_sq8_saturation_and_the_default_cutoff() -> Result<()> {
    use memoryh::engine::{EvidenceMode, RecallOptions};
    for (limit, body, rival, expected) in [
        (1, "she owns a bakery", "rival near saturation", "D:2"),
        (128, "she runs the other bakery", "rival document", "Z000"),
    ] {
        for storage in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
            for prior in [false, true] {
                let dir = tempdir()?;
                let config =
                    models(dir.path(), Default::default())?.with_recall_options(RecallOptions {
                        vector_limit: limit,
                        ..Default::default()
                    });
                let engine = MemoryEngine::open(
                    dir.path(),
                    Options::default().with_vector_storage(storage),
                    config,
                )?;
                let mut rows = Vec::new();
                if prior {
                    rows.push(Mutation::Put(mem("D:1", "I met Barbara").with_metadata(
                        MemoryMeta {
                            tags: vec!["preference".into()],
                            entities: vec!["Barbara".into()],
                            ..Default::default()
                        },
                    )));
                }
                rows.push(Mutation::Put(mem("D:2", body)));
                rows.push(Mutation::Put(mem("Z000", rival)));
                for n in 0..limit - 1 {
                    rows.push(Mutation::Put(mem(
                        &format!("S{n:03}"),
                        &format!("strong match {n}"),
                    )));
                }
                engine.apply(&rows)?;
                let (profile, _) = engine.retrieve_with_tagged_context(
                    "Sourdough",
                    Some(1),
                    &QueryContext::default(),
                    EvidenceMode::OriginalsOnly,
                    memoryh::TaggedContext {
                        recent: &[],
                        exclude_tag: Some("preference"),
                    },
                )?;
                let lane = &profile.recall_lanes[0].vector;
                assert_eq!(lane.len(), limit);
                assert_eq!(
                    lane.last().unwrap().id,
                    expected,
                    "{storage:?} prior={prior}"
                );
                assert_eq!(profile.scoped_vectors, usize::from(prior));
                if storage == VectorStorage::CompactSq8 {
                    assert!((1..=16).contains(&profile.recomputed_vectors));
                }
                if limit == 1 {
                    assert_eq!(profile.records[0].memory.id, expected);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn moving_a_shadowed_late_predecessor_does_not_reencode_unchanged_inputs() -> Result<()> {
    for storage in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        for separate in [false, true] {
            let dir = tempdir()?;
            let seen = Arc::new(Mutex::new(Vec::new()));
            let model = models(dir.path(), seen.clone())?.with_recompute_options(
                memoryh::engine::RecomputeOptions {
                    max_recompute: 0,
                    cache_capacity: 0,
                    ..Default::default()
                },
            );
            let open = || {
                MemoryEngine::open(
                    dir.path(),
                    Options::default().with_vector_storage(storage),
                    model.clone(),
                )
            };
            let mut engine = open()?;
            engine.apply(&[
                Mutation::Put(mem("D:1", "I met Barbara")),
                Mutation::Put(mem("D:2", "she owns a bakery")),
            ])?;
            let mut edit = mem("edit", "ordinary correction").with_metadata(MemoryMeta {
                entities: (0..12).map(|i| format!("Filler{i:02}")).collect(),
                ..Default::default()
            });
            edit.key = "D:1".into();
            engine.apply(&[Mutation::Replace {
                expected_id: "D:1".into(),
                memory: edit,
            }])?;
            let check = |db: &MemoryEngine, changed| -> Result<()> {
                seen.lock().unwrap().clear();
                let p = db.retrieve_profiled("Sourdough", 1)?;
                assert_eq!(
                    (p.scoped_vectors, p.recomputed_vectors),
                    (changed, 0),
                    "{storage:?} separate={separate}"
                );
                assert!(
                    !seen
                        .lock()
                        .unwrap()
                        .iter()
                        .flatten()
                        .any(|t| t.contains("she owns"))
                );
                Ok(())
            };
            check(&engine, 1)?;
            // D:0 did not exist at D:2's write and the corrected D:1 fills
            // the entire entity limit, so D:0 never enters the model input.
            let mut edits = vec![Mutation::Put(mem("D:0", "I met Lorraine"))];
            if separate {
                engine.apply(&edits)?;
                edits.clear();
                engine.compact_vectors()?;
                drop(engine);
                engine = open()?;
                // D:0 also changed D:1 itself, but is shadowed at D:2.
                check(&engine, 2)?;
            }
            let mut moved = mem("away", "I met Lorraine").with_metadata(MemoryMeta {
                namespace: Some("other".into()),
                ..Default::default()
            });
            moved.key = "D:0".into();
            edits.push(Mutation::Replace {
                expected_id: "D:0".into(),
                memory: moved,
            });
            engine.apply(&edits)?;
            check(&engine, 1)?;
            engine.compact_vectors()?;
            drop(engine);
            check(&open()?, 1)?;
        }
    }
    Ok(())
}

#[test]
fn moving_a_shadowed_producer_out_of_unnamed_still_invalidates_stale_successors() -> Result<()> {
    use memoryh::engine::RecomputeOptions;
    for storage in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        for mode in ["limit", "window"] {
            let dir = tempdir()?;
            let model =
                models(dir.path(), Default::default())?.with_recompute_options(RecomputeOptions {
                    max_recompute: 0,
                    cache_capacity: 0,
                    ..Default::default()
                });
            let open = || {
                MemoryEngine::open(
                    dir.path(),
                    Options::default().with_vector_storage(storage),
                    model.clone(),
                )
            };
            let engine = open()?;
            let target_key = if mode == "limit" { "D:3" } else { "D:10" };
            let mut initial = vec![
                Mutation::Put(mem("D:1", "I met Barbara")),
                Mutation::Put(mem(target_key, "she owns a bakery")),
            ];
            initial.extend((0..128).map(|i| Mutation::Put(mem(&format!("R{i:03}"), "rival"))));
            engine.apply(&initial)?;
            // Push D:1 past LIMIT (12 entities) or WINDOW (8 producers) in moves.before
            // while target_key's stored vector still encodes Barbara.
            if mode == "limit" {
                let entities = (0..12).map(|i| format!("Filler{i:02}")).collect();
                engine.apply(
                    &[Mutation::Put(mem("D:2", "temporary bakery").with_metadata(
                        MemoryMeta {
                            entities,
                            ..Default::default()
                        },
                    ))],
                )?;
            } else {
                let fillers: Vec<_> = (2..=9)
                    .map(|i| {
                        Mutation::Put(mem(&format!("D:{i}"), "temporary bakery").with_metadata(
                            MemoryMeta {
                                entities: vec![format!("Filler{i:02}")],
                                ..Default::default()
                            },
                        ))
                    })
                    .collect();
                engine.apply(&fillers)?;
            }
            let mut moved = mem("moved", "I met Barbara").with_metadata(MemoryMeta {
                namespace: Some("private".into()),
                ..Default::default()
            });
            moved.key = "D:1".into();
            engine.apply(&[Mutation::Replace {
                expected_id: "D:1".into(),
                memory: moved,
            }])?;

            let expected_scoped = if mode == "limit" { 2 } else { 9 };
            let check = |db: &MemoryEngine| -> Result<()> {
                let profile = db.retrieve_profiled("Sourdough", 1)?;
                assert_eq!(
                    profile.scoped_vectors, expected_scoped,
                    "{storage:?} mode={mode}: stale shadowed successor must be recomputed"
                );
                assert_eq!(profile.recomputed_vectors, 0);
                assert_eq!(profile.recall_lanes[0].vector[0].id, target_key);
                assert!(!profile.ranked_ids.iter().any(|id| id == "moved"));
                Ok(())
            };
            check(&engine)?;
            engine.compact_vectors()?;
            drop(engine);
            check(&open()?)?;
        }
    }
    Ok(())
}

#[test]
fn mid_batch_temporary_or_duplicate_producer_cannot_mask_displaced_predecessor() -> Result<()> {
    use memoryh::engine::RecomputeOptions;
    for storage in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        // 1. Both intra-batch orderings of [move producer -> private, retract duplicate] invalidate S:2.
        for move_first in [true, false] {
            let dir = tempdir()?;
            let model =
                models(dir.path(), Default::default())?.with_recompute_options(RecomputeOptions {
                    max_recompute: 0,
                    cache_capacity: 0,
                    ..Default::default()
                });
            let open = || {
                MemoryEngine::open(
                    dir.path(),
                    Options::default().with_vector_storage(storage),
                    model.clone(),
                )
            };
            let engine = open()?;
            let mut initial = vec![
                Mutation::Put(mem("S:1", "I met Barbara")),
                Mutation::Put(mem("S:2", "she owns a bakery")),
            ];
            initial.extend((0..128).map(|i| Mutation::Put(mem(&format!("R{i:03}"), "rival"))));
            engine.apply(&initial)?;
            engine.apply(&[Mutation::Put(mem("S:0", "I met Barbara"))])?;
            let mut moved = mem("moved", "I met Barbara").with_metadata(MemoryMeta {
                namespace: Some("private".into()),
                ..Default::default()
            });
            moved.key = "S:1".into();
            let mut batch = [
                Mutation::Replace {
                    expected_id: "S:1".into(),
                    memory: moved,
                },
                Mutation::Retract {
                    key: "S:0".into(),
                    expected_id: "S:0".into(),
                },
            ];
            if !move_first {
                batch.swap(0, 1);
            }
            engine.apply(&batch)?;
            let check = |db: &MemoryEngine| -> Result<()> {
                let profile = db.retrieve_profiled("Sourdough", 1)?;
                assert_eq!(
                    profile.scoped_vectors, 1,
                    "{storage:?} move_first={move_first}"
                );
                assert_eq!(profile.recomputed_vectors, 0);
                assert_eq!(profile.recall_lanes[0].vector[0].id, "S:2");
                Ok(())
            };
            check(&engine)?;
            engine.compact_vectors()?;
            drop(engine);
            check(&open()?)?;
        }

        // 2. Temporary mid-batch restoration with LIMIT shadowing cannot mask displacement at commit.
        let dir = tempdir()?;
        let model =
            models(dir.path(), Default::default())?.with_recompute_options(RecomputeOptions {
                max_recompute: 0,
                cache_capacity: 0,
                ..Default::default()
            });
        let open = || {
            MemoryEngine::open(
                dir.path(),
                Options::default().with_vector_storage(storage),
                model.clone(),
            )
        };
        let engine = open()?;
        let mut initial = vec![
            Mutation::Put(mem("S:1", "I met Barbara")),
            Mutation::Put(mem("S:3", "she owns a bakery")),
        ];
        initial.extend((0..128).map(|i| Mutation::Put(mem(&format!("R{i:03}"), "rival"))));
        engine.apply(&initial)?;
        engine.apply(
            &[Mutation::Put(mem("S:2", "temporary bakery").with_metadata(
                MemoryMeta {
                    entities: (0..12).map(|i| format!("Filler{i:02}")).collect(),
                    ..Default::default()
                },
            ))],
        )?;
        let mut temp_barbara = mem("tmp-barbara", "I met Barbara");
        temp_barbara.key = "S:2".into();
        let mut moved = mem("moved", "I met Barbara").with_metadata(MemoryMeta {
            namespace: Some("private".into()),
            ..Default::default()
        });
        moved.key = "S:1".into();
        engine.apply(&[
            Mutation::Replace {
                expected_id: "S:2".into(),
                memory: temp_barbara,
            },
            Mutation::Replace {
                expected_id: "S:1".into(),
                memory: moved,
            },
            Mutation::Retract {
                key: "S:2".into(),
                expected_id: "tmp-barbara".into(),
            },
        ])?;
        let check = |db: &MemoryEngine| -> Result<()> {
            let profile = db.retrieve_profiled("Sourdough", 1)?;
            assert_eq!(profile.scoped_vectors, 1, "{storage:?} temp-restore");
            assert_eq!(profile.recomputed_vectors, 0);
            assert_eq!(profile.recall_lanes[0].vector[0].id, "S:3");
            Ok(())
        };
        check(&engine)?;
        engine.compact_vectors()?;
        drop(engine);
        check(&open()?)?;
    }
    Ok(())
}

#[path = "engine_visibility/source_changes.rs"]
mod source_changes;

#[test]
fn graph_opt_in_does_not_change_retrieval_or_invoke_models() -> Result<()> {
    let dir = tempdir()?;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let base = models(dir.path(), calls.clone())?;
    let open = |graph| {
        MemoryEngine::open(
            dir.path(),
            Options::default(),
            base.clone().with_graph(graph),
        )
    };
    let ctx = QueryContext::default();
    let engine = open(false)?;
    assert!(!engine.graph_enabled());
    assert!(
        engine
            .graph(None, "", 10, &ctx)
            .unwrap_err()
            .to_string()
            .contains("MEMORYH_GRAPH=1")
    );
    assert!(engine.related("a", 10, &ctx).is_err());
    engine.apply(&[Mutation::Put(mem("a", "needle"))])?;
    let expected = engine.retrieve("needle")?;
    assert_eq!(expected[0].memory.id, "a");
    drop(engine);

    let engine = open(true)?;
    calls.lock().unwrap().clear();
    let page = engine.graph(None, "", 10, &ctx)?;
    assert_eq!(page.nodes.len(), 1);
    assert!(page.edges.is_empty());
    assert!(engine.related("a", 10, &ctx)?.is_empty());
    assert!(calls.lock().unwrap().is_empty());
    assert_eq!(engine.retrieve("needle")?, expected);
    assert!(!dir.path().join(".memoryh-views-v2").exists());
    Ok(())
}

#[test]
fn graph_browses_existing_standalone_records_and_explains_links() -> Result<()> {
    use memoryh::engine::GraphNode;
    let dir = tempdir()?;
    let base = models(dir.path(), Default::default())?.with_graph(true);
    let ctx = QueryContext::default();
    let store = MemoryEngine::open(dir.path(), Options::default(), base.clone())?;
    assert!(store.graph_enabled());
    let record = |id, body, namespace| {
        Mutation::Put(mem(id, body).with_metadata(MemoryMeta {
            standalone: true,
            namespace,
            ..Default::default()
        }))
    };
    store.apply(&[
        record("a", "Atlas checkout defect", None),
        record("b", "composer defect", None),
        record("c", "Atlas checkout fix", None),
        record("private", "private issue", Some("other".into())),
    ])?;
    let page = store.graph(None, "", 2, &ctx)?;
    assert_eq!(page.nodes.len(), 2);
    assert_eq!(page.next_after.as_deref(), Some("memory:b"));
    let last = store.graph(None, "memory:b", 2, &ctx)?;
    assert!(matches!(&last.nodes[..], [GraphNode::Memory {memory_id, ..}] if memory_id == "c"));
    assert!(last.next_after.is_none());
    assert!(
        store
            .graph(Some("memory:private"), "", 2, &ctx)?
            .nodes
            .is_empty()
    );
    assert!(store.graph(None, "", 0, &ctx).is_err());
    assert!(store.related("a", 101, &ctx).is_err());
    drop(store);

    // Enable derived views after ingestion. No application-side backfill or tagging.
    let distill = CallbackAdapter::new(ResourceKind::RemoteApi, |r: StructuredRequest<'_>| {
        let schema = r.schema.native();
        let fields = schema["properties"].as_object().unwrap();
        let mut reply = json!({});
        for k in fields.keys() {
            reply[k] = json!([]);
        }
        if fields.contains_key("memories") {
            let windows: serde_json::Value = serde_json::from_str(r.input).unwrap();
            for row in windows.as_array().unwrap() {
                let line = &row["lines"][0];
                let body = line[1].as_str().unwrap();
                let topics = match body {
                    "Atlas checkout defect" | "Atlas checkout fix" => {
                        vec!["Safe Areas", "Checkout"]
                    }
                    "composer defect" => vec!["safe areas", "Composer"],
                    "private issue" => vec!["safe areas", "Secret"],
                    _ => continue,
                };
                reply["memories"].as_array_mut().unwrap().push(json!([
                    [line[0]],
                    "episodic",
                    "tech",
                    body,
                    topics,
                    null
                ]));
            }
        }
        Ok(reply)
    });
    let configured = base
        .with_llm_router(ModelRouter::new(distill))
        .with_derived_views(true);
    let store = MemoryEngine::open(dir.path(), Options::default(), configured.clone())?;
    let wait_for_graph = |store: &MemoryEngine| -> Result<()> {
        let start = std::time::Instant::now();
        while store.graph(None, "", 10, &ctx)?.distilled_through_revision < 1 {
            assert!(start.elapsed() < Duration::from_secs(8));
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(())
    };
    wait_for_graph(&store)?;
    let page = store.graph(None, "", 10, &ctx)?;
    assert_eq!(page.edges.len(), 4);
    let atlas = store.graph(Some("entity:atlas"), "", 10, &ctx)?;
    assert_eq!(atlas.edges.len(), 2);
    assert_eq!(
        store.graph(None, "", 1, &ctx)?.next_after.as_deref(),
        Some("entity:atlas")
    );
    assert!(!serde_json::to_string(&page).unwrap().contains("secret"));
    assert!(
        store
            .graph(Some("topic:secret"), "", 10, &ctx)?
            .nodes
            .is_empty()
    );
    let mut other = QueryContext::default();
    other.filter.namespace = Some("other".into());
    assert_eq!(
        store
            .graph(Some("topic:secret"), "", 10, &other)?
            .edges
            .len(),
        1
    );
    assert!(store.related("private", 5, &ctx)?.is_empty());
    let group = store.graph(Some("topic:safe areas"), "", 2, &ctx)?;
    assert_eq!(group.edges.len(), 2);
    let tail = store.graph(
        Some("topic:safe areas"),
        group.next_after.as_deref().unwrap(),
        2,
        &ctx,
    )?;
    assert_eq!(tail.edges[0].to, "memory:c");
    let expanded = store.graph(Some("memory:a"), "", 1, &ctx)?;
    assert_eq!(expanded.next_after.as_deref(), Some("entity:atlas"));
    let related = store.related("a", 2, &ctx)?;
    assert_eq!(related[0].id, "c");
    assert_eq!(related[0].reasons.len(), 3);
    assert_eq!(related[0].reasons[0].node_id, "entity:atlas");
    assert_eq!(related[0].reasons[0].source_ids, ["a", "c"]);
    assert_eq!(related[1].id, "b");
    assert_eq!(related[1].reasons.len(), 1);
    // The JSON surface used by Node.js must enforce the same scope on every endpoint.
    let service = memoryh::agent::MemoryService::from_engine(store.clone())?
        .with_namespace(Some("other".into()));
    let query = |v: serde_json::Value| service.related(v.as_object().unwrap()).unwrap();
    assert_eq!(query(json!({"memory_id":"a"})), json!([]));
    assert_eq!(
        query(json!({"memory_id":"a", "namespace":null, "limit":2})),
        json!(related)
    );
    let page = service
        .graph(json!({"node_id":"topic:safe areas"}).as_object().unwrap())
        .unwrap();
    assert_eq!(page["edges"][0]["source_ids"], json!(["private"]));
    assert_eq!(page["edges"].as_array().unwrap().len(), 1);
    drop(service);
    drop(store);

    let store = MemoryEngine::open(dir.path(), Options::default(), configured)?;
    wait_for_graph(&store)?;
    assert_eq!(store.related("a", 1, &ctx)?[0].id, "c");
    let mut replacement = mem("new", "unrelated");
    replacement.key = "c".into();
    store.apply(&[
        Mutation::Replace {
            expected_id: "c".into(),
            memory: replacement,
        },
        Mutation::Retract {
            key: "b".into(),
            expected_id: "b".into(),
        },
    ])?;
    assert!(store.related("a", 10, &ctx)?.is_empty());
    assert!(
        store
            .graph(Some("topic:composer"), "", 10, &ctx)?
            .nodes
            .is_empty()
    );
    assert_eq!(
        store
            .graph(Some("topic:safe areas"), "", 10, &ctx)?
            .edges
            .len(),
        1
    );
    Ok(())
}

#[test]
fn remember_review_uses_live_versions_and_never_overwrites_a_competing_create() -> Result<()> {
    use memoryh::agent::{MemoryService, Operation};
    let dir = tempdir()?;
    let engine = MemoryEngine::open(
        dir.path(),
        Options::default(),
        models(dir.path(), Default::default())?,
    )?;
    let service = MemoryService::from_engine(engine.clone())?;
    let save =
        |args: &serde_json::Value| service.execute(Operation::Remember, args.as_object().unwrap());
    engine.apply(&[Mutation::Put(mem("original", "Minimum iOS 16"))])?;
    let mut args = json!({"key":"new","body":"Minimum iOS 17", "request_id":"one"});
    let review = save(&args).unwrap();
    assert_eq!(review["status"], "similar_found");
    assert_eq!(review["candidates"][0]["id"], "original");
    args["confirm_distinct"] = review["confirmation_token"].clone();
    engine.apply(&[Mutation::Retract {
        key: "original".into(),
        expected_id: "original".into(),
    }])?;
    assert!(save(&args).is_err());
    assert!(engine.get("new")?.is_none());
    engine.apply(&[Mutation::Put(mem("new", "other writer"))])?;
    assert!(save(&args).is_err());
    assert_eq!(engine.get("new")?.unwrap().memory.body, "other writer");
    // The automatic slot can also confirm a reviewed create and then safely retry.
    let mut second = json!({"key":"other", "body":"Minimum iOS 18"});
    second["confirm_distinct"] = save(&second).unwrap()["confirmation_token"].clone();
    let created = save(&second).unwrap();
    assert_eq!(created["status"], "created");
    assert_eq!(save(&second).unwrap()["id"], created["id"]);
    Ok(())
}

#[test]
fn empty_scope_skips_inference_even_with_overlapping_exclusions() -> Result<()> {
    use memoryh::{MemoryFilter, TaggedContext, engine::EvidenceMode};
    let dir = tempdir()?;
    let calls = Arc::default();
    let engine = MemoryEngine::open(
        dir.path(),
        Options::default(),
        models(dir.path(), Arc::clone(&calls))?,
    )?;
    let lookup = |namespace: Option<&str>, tags: &[&str], time, exclude| {
        let context = QueryContext {
            filter: MemoryFilter {
                namespace: namespace.map(str::to_owned),
                tags: tags.iter().map(|t| t.to_string()).collect(),
            },
            as_of_ms: time,
            ..Default::default()
        };
        engine.retrieve_with_tagged_context(
            "missing",
            Some(3),
            &context,
            EvidenceMode::Hybrid,
            TaggedContext {
                recent: &[("preference", 1)],
                exclude_tag: exclude,
            },
        )
    };
    assert!(lookup(None, &[], None, None)?.0.records.is_empty());
    assert!(calls.lock().unwrap().is_empty());
    engine.apply(&[
        Mutation::Put(mem("public", "tea").with_metadata(MemoryMeta {
            tags: vec!["preference".into()],
            timestamp_ms: Some(5),
            ..Default::default()
        })),
        Mutation::Put(mem("other", "coffee").with_metadata(MemoryMeta {
            namespace: Some("team".into()),
            tags: vec!["preference".into(), "work".into()],
            timestamp_ms: Some(8),
            ..Default::default()
        })),
    ])?;
    calls.lock().unwrap().clear();
    for (ns, tags, cutoff, exclude) in [
        (Some("unknown"), vec![], None, None),
        (None, vec!["work"], None, None),
        (None, vec![], None, Some("preference")),
        (Some("team"), vec!["work"], None, Some("preference")),
        (Some("team"), vec![], Some(7), None),
        (None, vec![], Some(4), None),
    ] {
        let (p, extra) = lookup(ns, &tags, cutoff, exclude)?;
        assert!(p.records.is_empty() && extra.is_empty());
        assert_eq!(p.recall_lanes.len(), 1);
        assert!(p.recall_lanes[0].keyword.is_empty() && p.recall_lanes[0].vector.is_empty());
        assert_eq!(p.encode, Duration::ZERO);
        assert_eq!(p.split, Duration::ZERO);
    }
    assert!(calls.lock().unwrap().is_empty());
    let (page, _) = lookup(None, &[], Some(5), None)?;
    assert_eq!(page.records[0].memory.id, "public");
    assert!(!calls.lock().unwrap().is_empty());
    Ok(())
}
