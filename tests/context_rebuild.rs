#![cfg(feature = "engine")]
//! End-to-end oracle: keep the current original rows, filter them literally,
//! then write them in turn order to a new directory. No WAL replay, change
//! flags, source identities or context cache from the tested store are used.
use memoryh::engine::{
    EmbeddingAdapter, EngineModels, EvidenceMode, MemoryEngine, QueryContext, RecomputeOptions,
    RerankAdapter, SearchProfile,
    llm::{CallbackAdapter, ModelRouter, ResourceKind, StructuredRequest},
};
use memoryh::{Error, Memory, MemoryMeta, Mutation, Options, Result, TaggedContext, VectorStorage};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::Duration;
use tempfile::tempdir;

const TARGET: &str = "she owns a bakery";
const QUESTION: &str = "Sourdough";
const ORIGINAL: &str = "[Session context: Barbara]\nshe owns a bakery";

type Gate = (mpsc::Sender<()>, mpsc::Receiver<()>);

#[derive(Default)]
struct Model {
    calls: Mutex<Vec<String>>,
    fail: AtomicBool,
    gates: Mutex<BTreeMap<String, Gate>>,
}

impl Model {
    fn pause(&self, text: &str) -> (mpsc::Receiver<()>, mpsc::Sender<()>) {
        let (entered, wait) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        self.gates
            .lock()
            .unwrap()
            .insert(text.into(), (entered, gate));
        (wait, release)
    }

    fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.calls.lock().unwrap())
    }

    fn target_inputs(&self) -> Vec<String> {
        self.take()
            .into_iter()
            .filter(|t| t.ends_with(TARGET))
            .collect()
    }
}

impl EmbeddingAdapter for Model {
    fn resource_kind(&self) -> ResourceKind {
        ResourceKind::RemoteApi
    }
    fn marker(&self) -> &str {
        "context-rebuild-v1"
    }
    fn dimension(&self) -> usize {
        32
    }
    fn embed(&self, texts: &[&str], _: Duration) -> Result<Vec<Vec<f32>>> {
        self.calls
            .lock()
            .unwrap()
            .extend(texts.iter().map(|t| t.to_string()));
        if texts.contains(&TARGET) && self.fail.load(Ordering::Acquire) {
            return Err(Error::Embedding("refresh unavailable".into()));
        }
        for &text in texts {
            let gate = self.gates.lock().unwrap().remove(text);
            if let Some((entered, release)) = gate {
                entered.send(()).unwrap();
                release.recv_timeout(Duration::from_secs(10)).unwrap();
            }
        }
        Ok(texts
            .iter()
            .map(|&text| {
                let score: f32 = if text == QUESTION {
                    1.
                } else if text.ends_with(TARGET) {
                    if text.contains("Carol, Barbara") {
                        0.61
                    } else if text.contains("Barbara") {
                        0.02
                    } else if text.contains("Carol") {
                        0.91
                    } else {
                        0.98
                    }
                } else if let Some(i) = text.strip_prefix("rival ") {
                    0.8 - i.parse::<f32>().unwrap() * 0.003
                } else {
                    // All parts of the formatted input affect this projection.
                    (crc32fast::hash(text.as_bytes()) as f32 / u32::MAX as f32) * 0.45 + 0.05
                };
                let mut v = vec![0.; 32];
                v[0] = score;
                v[1] = (1. - score * score).sqrt();
                v
            })
            .collect())
    }
}
impl RerankAdapter for Model {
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

fn planner() -> ModelRouter {
    let planner = CallbackAdapter::new(ResourceKind::RemoteApi, |_: StructuredRequest<'_>| {
        Ok(
            serde_json::json!({"intent":"lookup","keywords":["Sourdough"],"subquestions":[],"bridge_needed":false}),
        )
    });
    ModelRouter::new(planner)
}

fn open(
    path: &Path,
    model: &Arc<Model>,
    format: VectorStorage,
    budget: usize,
) -> Result<MemoryEngine> {
    let models = EngineModels::load_with_adapters(
        path,
        path,
        path,
        1,
        None,
        Some(model.clone()),
        Some(model.clone()),
    )?
    .with_llm_router(planner())
    .with_derived_views(false)
    .with_recompute_options(RecomputeOptions {
        max_recompute: budget,
        cache_capacity: 0,
        ..Default::default()
    })
    .with_max_hops(1)?;
    MemoryEngine::open(
        path,
        Options {
            segment_bytes: 4096,
            ..Default::default()
        }
        .with_vector_storage(format),
        models,
    )
}

fn row(key: &str, id: &str, body: &str) -> Memory {
    Memory {
        id: id.into(),
        key: key.into(),
        body: body.into(),
        ..Default::default()
    }
}
fn replace(expected: &str, memory: Memory) -> Mutation {
    Mutation::Replace {
        expected_id: expected.into(),
        memory,
    }
}
fn remove(key: &str, id: &str) -> Mutation {
    Mutation::Retract {
        key: key.into(),
        expected_id: id.into(),
    }
}
fn start(engine: &MemoryEngine) -> Result<Vec<Memory>> {
    let mut rows = vec![row("D:3", "D:3", TARGET)];
    for n in 0..128 {
        let id = format!("R{n:03}");
        rows.push(row(&id, &id, &format!("rival {n}")));
    }
    let mut ops = vec![Mutation::Put(row("D:1", "original", "I met Barbara"))];
    ops.extend(rows.iter().cloned().map(Mutation::Put));
    engine.apply(&ops)?;
    let old = engine.retrieve_profiled(QUESTION, 1)?;
    assert!(!old.recall_lanes[0].vector.iter().any(|h| h.id == "D:3"));
    Ok(rows)
}

fn assert_rebuilt(actual: &SearchProfile, rebuilt: &SearchProfile, tolerance: f64) {
    let scores = |p: &SearchProfile| {
        p.recall_lanes[0]
            .vector
            .iter()
            .map(|hit| (hit.id.clone(), hit.score))
            .collect::<BTreeMap<_, _>>()
    };
    let a = scores(actual);
    let b = scores(rebuilt);
    assert!(a.keys().eq(b.keys()), "different candidates {a:?} vs {b:?}");
    for (id, score) in a {
        assert!(
            (score - b[&id]).abs() < tolerance,
            "{id} {score} vs {}",
            b[&id]
        );
    }
    let words = |p: &SearchProfile| {
        p.recall_lanes[0]
            .keyword
            .iter()
            .map(|hit| (hit.id.clone(), hit.score))
            .collect::<Vec<_>>()
    };
    assert_eq!(words(actual), words(rebuilt));
}

#[test]
fn restored_and_temporary_sources_match_a_clean_build_for_every_order_and_cut() -> Result<()> {
    for format in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        for budget in [0, 16] {
            for restored in [false, true] {
                for move_first in [false, true] {
                    for cuts in 0..4 {
                        let dir = tempdir()?;
                        let model = Arc::new(Model::default());
                        let db = open(dir.path(), &model, format, budget)?;
                        let rows = start(&db)?;
                        assert_eq!(model.target_inputs(), [ORIGINAL]);
                        let back = row("D:1", "back", "I met Barbara");
                        if restored {
                            db.apply(&[remove("D:1", "original")])?;
                            db.apply(&[Mutation::Put(back)])?;
                        } else {
                            db.apply(&[replace("original", back)])?;
                        }
                        model.take();
                        let mut edits = [
                            Mutation::Put(row("D:2", "temp", "I saw Barbara")),
                            remove("D:2", "temp"),
                            replace(
                                "back",
                                row("D:1", "moved", "I met Barbara").with_metadata(MemoryMeta {
                                    namespace: Some("other".into()),
                                    ..Default::default()
                                }),
                            ),
                        ];
                        if move_first {
                            edits.swap(1, 2);
                        }
                        let mut first = 0;
                        for i in 0..3 {
                            if i == 2 || cuts & (1 << i) != 0 {
                                db.apply(&edits[first..=i])?;
                                first = i + 1;
                            }
                        }
                        assert_eq!(model.target_inputs(), [TARGET]);
                        assert!(db.get("D:2")?.is_none());
                        assert_eq!(
                            db.get("D:1")?
                                .unwrap()
                                .memory
                                .meta
                                .unwrap()
                                .namespace
                                .as_deref(),
                            Some("other")
                        );
                        for m in &rows {
                            assert_eq!(db.get(&m.key)?.unwrap().memory, *m);
                        }
                        let dir2 = tempdir()?;
                        let fresh = Arc::new(Model::default());
                        let clean = open(dir2.path(), &fresh, format, budget)?;
                        clean.apply(&rows.into_iter().map(Mutation::Put).collect::<Vec<_>>())?;
                        assert_eq!(fresh.target_inputs(), [TARGET]);
                        let reference = clean.retrieve_profiled(QUESTION, 1)?;
                        assert_eq!(reference.scoped_vectors, 0);
                        assert_eq!(reference.records[0].memory.id, "D:3");
                        let check = |db: &MemoryEngine,
                                     reference: &SearchProfile,
                                     tolerance|
                         -> Result<()> {
                            for cutoff in [None, Some(1000)] {
                                let profile = db.retrieve_profiled_with_context(
                                    QUESTION,
                                    Some(1),
                                    &QueryContext {
                                        as_of_ms: cutoff,
                                        ..Default::default()
                                    },
                                )?;
                                assert_eq!(profile.scoped_vectors, 1);
                                assert!(profile.recomputed_vectors <= budget);
                                assert_eq!(profile.recall_lanes[0].vector[0].id, "D:3");
                                assert_eq!(profile.records[0].memory.id, "D:3");
                                assert_rebuilt(&profile, reference, tolerance);
                            }
                            assert!(model.target_inputs().is_empty());
                            Ok(())
                        };
                        check(
                            &db,
                            &reference,
                            if format == VectorStorage::Fp32 {
                                1e-6
                            } else {
                                0.01
                            },
                        )?;
                        // Compaction itself converts stable FP32 rivals to SQ8.
                        // Compare like formats, including the last candidate.
                        db.compact_vectors()?;
                        clean.compact_vectors()?;
                        drop(db);
                        check(
                            &open(dir.path(), &model, format, budget)?,
                            &clean.retrieve_profiled(QUESTION, 1)?,
                            0.01,
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn a_same_key_rewrite_and_an_atomic_retract_put_match_the_same_rebuild() -> Result<()> {
    for format in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        for replace_directly in [false, true] {
            let dir = tempdir()?;
            let model = Arc::new(Model::default());
            let db = open(dir.path(), &model, format, 0)?;
            let mut visible = start(&db)?;
            db.apply(&[remove("D:1", "original")])?;
            db.apply(&[Mutation::Put(row("D:1", "back", "I met Barbara"))])?;
            model.take();
            let mut ops = vec![Mutation::Put(row("D:2", "temp", "I saw Barbara"))];
            let again = row("D:1", "again", "I met Barbara yesterday");
            if replace_directly {
                ops.push(replace("back", again));
            } else {
                ops.extend([remove("D:1", "back"), Mutation::Put(again)]);
            }
            let carol = row("D:2", "corrected", "I saw Carol");
            ops.push(replace("temp", carol.clone()));
            ops.push(replace(
                "again",
                row("D:1", "moved", "I met Barbara").with_metadata(MemoryMeta {
                    namespace: Some("other".into()),
                    ..Default::default()
                }),
            ));
            db.apply(&ops)?;
            let inputs = model.target_inputs();
            visible.insert(0, carol);
            let dir2 = tempdir()?;
            let fresh = Arc::new(Model::default());
            let clean = open(dir2.path(), &fresh, format, 0)?;
            clean.apply(&visible.into_iter().map(Mutation::Put).collect::<Vec<_>>())?;
            assert_eq!(inputs, fresh.target_inputs());
            assert_eq!(inputs, ["[Session context: Carol]\nshe owns a bakery"]);
            let profile = db.retrieve_profiled(QUESTION, 1)?;
            assert_eq!(profile.scoped_vectors, 2);
            assert_eq!(profile.records[0].memory.id, "D:3");
            assert_rebuilt(&profile, &clean.retrieve_profiled(QUESTION, 1)?, 0.01);
        }
    }
    Ok(())
}

// Restrict the fixture to literal tags and timestamp_ms, so filtering the
// independent truth table needs no helper from MemoryH. Explicit coordinates
// let us rebuild even if two unrelated host keys switch sessions.
fn compare_view(
    db: &MemoryEngine,
    live: &BTreeMap<u64, Memory>,
    format: VectorStorage,
    named: bool,
    tag: bool,
    before: Option<i64>,
    exclude: bool,
) -> Result<()> {
    let namespace = named.then(|| "work".to_owned());
    let mut visible: Vec<_> = live
        .values()
        .filter(|m| {
            let fields = m.meta.as_deref().unwrap();
            fields.namespace == namespace
                && (!tag || fields.tags.iter().any(|t| t == "read"))
                && before.is_none_or(|end| fields.timestamp_ms.unwrap() <= end)
                && (!exclude || !fields.tags.iter().any(|t| t == "hide"))
        })
        .cloned()
        .collect();
    visible.sort_by_key(|m| {
        let fields = m.meta.as_deref().unwrap();
        (fields.session_id.clone(), fields.turn_index)
    });
    let mut scope = QueryContext::default();
    scope.filter.namespace = namespace.clone();
    if tag {
        scope.filter.tags.push("read".to_owned());
    }
    scope.as_of_ms = before;
    let (observed, _) = db.retrieve_with_tagged_context(
        QUESTION,
        Some(3),
        &scope,
        EvidenceMode::OriginalsOnly,
        TaggedContext {
            recent: &[],
            exclude_tag: exclude.then_some("hide"),
        },
    )?;
    if visible.is_empty() {
        assert!(observed.records.is_empty());
        assert!(
            observed
                .recall_lanes
                .iter()
                .all(|l| l.vector.is_empty() && l.keyword.is_empty())
        );
        return Ok(());
    }
    let dir = tempdir()?;
    let fresh = Arc::new(Model::default());
    let clean = open(dir.path(), &fresh, format, 0)?;
    clean.apply(
        &visible
            .iter()
            .cloned()
            .map(Mutation::Put)
            .collect::<Vec<_>>(),
    )?;
    let mut unrestricted = QueryContext::default();
    unrestricted.filter.namespace = namespace;
    let expected = clean.retrieve_profiled_with_context(QUESTION, Some(3), &unrestricted)?;
    assert_eq!(expected.scoped_vectors, 0);
    assert_eq!(expected.recall_lanes[0].vector.len(), visible.len());
    assert_rebuilt(
        &observed,
        &expected,
        if format == VectorStorage::Fp32 {
            1e-6
        } else {
            0.01
        },
    );
    Ok(())
}

#[test]
fn randomized_edits_match_independently_indexed_visible_originals() -> Result<()> {
    for format in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        let mut rng = fastrand::Rng::with_seed(440713);
        let mut live = BTreeMap::<u64, Memory>::new();
        let dir = tempdir()?;
        let model = Arc::new(Model::default());
        let mut db = open(dir.path(), &model, format, 0)?;
        for step in 0..15 {
            let mut edits = vec![];
            for i in 0..if step == 0 { 18 } else { 4 } {
                let slot = if step == 0 { 17 - i } else { rng.u64(0..12) };
                let old = live.remove(&slot);
                if let Some(prior) = &old
                    && rng.u8(0..5) == 0
                {
                    edits.push(remove(&prior.key, &prior.id));
                    continue;
                }
                let mut tags = vec![];
                if rng.bool() {
                    tags.push("read".into());
                }
                if rng.u8(0..4) == 0 {
                    tags.push("hide".into());
                }
                let name = match rng.u8(0..5) {
                    0 => vec![],
                    1 => vec![QUESTION.to_owned()],
                    2 => vec!["Barbara".into()],
                    _ => vec![format!("word{}", rng.u8(0..6))],
                };
                let record = row(
                    &format!("host-{slot}"),
                    &format!("v{step}-{i}"),
                    &format!("quiet note {slot}"),
                )
                .with_metadata(MemoryMeta {
                    namespace: (rng.u8(0..4) == 0).then(|| "work".to_owned()),
                    session_id: Some(if rng.u8(0..4) == 0 { "other" } else { "chat" }.into()),
                    turn_index: Some(slot),
                    timestamp_ms: Some(rng.i64(1..10)),
                    role: Some(if rng.bool() { "user" } else { "assistant" }.into()),
                    entities: name,
                    tags,
                    standalone: rng.u8(0..9) == 0,
                });
                live.insert(slot, record.clone());
                edits.push(match old {
                    Some(m) => replace(&m.id, record),
                    None => Mutation::Put(record),
                });
            }
            db.apply(&edits)?;
            if step % 5 == 4 {
                drop(db);
                db = open(dir.path(), &model, format, 0)?;
            }
            for (named, tag, end, exclude) in [
                (false, false, None, false),
                (true, false, None, false),
                (false, true, None, false),
                (false, false, Some(5), false),
                (false, false, None, true),
                (true, true, Some(8), true),
            ] {
                compare_view(&db, &live, format, named, tag, end, exclude)?;
            }
        }
    }
    Ok(())
}

fn cache_page(dir: &Path) -> std::path::PathBuf {
    dir.join(".memoryh-context/0000000000000000.mhv")
}

#[test]
fn failed_refresh_never_uses_an_old_score_and_pages_can_be_regenerated() -> Result<()> {
    let dir = tempdir()?;
    let model = Arc::new(Model::default());
    let reopen = || open(dir.path(), &model, VectorStorage::CompactSq8, 0);
    let db = reopen()?;
    start(&db)?;
    let history = db.history("D:3")?;
    let rev = db.revision()?;
    model.fail.store(true, Ordering::Release);
    // CAS succeeded even though refreshing a different row failed.
    assert_eq!(db.apply(&[remove("D:1", "original")])?, rev + 1);
    assert!(matches!(
        db.retrieve_profiled(QUESTION, 1),
        Err(Error::Embedding(_))
    ));
    assert_eq!(db.history("D:3")?, history);
    model.fail.store(false, Ordering::Release);
    let check = |db: &MemoryEngine, count| -> Result<()> {
        model.take();
        assert_eq!(
            db.retrieve_profiled(QUESTION, 1)?.records[0].memory.id,
            "D:3"
        );
        assert_eq!(model.target_inputs(), vec![TARGET; count]);
        assert_eq!(db.history("D:3")?, history);
        assert_eq!(db.revision()?, rev + 1);
        Ok(())
    };
    check(&db, 1)?;
    check(&db, 0)?;
    drop(db);
    check(&reopen()?, 0)?;
    let page = cache_page(dir.path());
    let mut bytes = std::fs::read(&page)?;
    let original = bytes.clone();
    bytes[50] ^= 0x40;
    for damage in [&bytes[..], &bytes[..12]] {
        std::fs::write(&page, damage)?;
        check(&reopen()?, 1)?;
        assert_eq!(std::fs::read(&page)?, original);
    }
    std::fs::remove_file(page)?;
    check(&reopen()?, 1)?;
    check(&reopen()?, 0)?;
    Ok(())
}

#[test]
fn a_delayed_old_read_cannot_replace_the_new_input_in_memory_or_on_disk() -> Result<()> {
    let dir = tempdir()?;
    let model = Arc::new(Model::default());
    let reopen = || open(dir.path(), &model, VectorStorage::Fp32, 0);
    let db = reopen()?;
    start(&db)?;
    db.apply(&[remove("D:1", "original")])?;
    drop(db);
    let page = cache_page(dir.path());
    let old = std::fs::read(&page)?;
    std::fs::remove_file(&page)?;
    let db = reopen()?;
    let (wait, release) = model.pause(TARGET);
    let reader = db.clone();
    let blocked = std::thread::spawn(move || reader.retrieve_profiled(QUESTION, 1));
    wait.recv_timeout(Duration::from_secs(10)).unwrap();
    db.apply(&[Mutation::Put(row("D:1", "new", "I saw Carol"))])?;
    let latest = std::fs::read(&page)?;
    assert_ne!(old, latest);
    release.send(()).unwrap();
    let prior = blocked.join().unwrap()?;
    assert!((prior.recall_lanes[0].vector[0].score - 0.98).abs() < 1e-6);
    assert_eq!(std::fs::read(&page)?, latest);
    let check = |db: &MemoryEngine, cold: bool| -> Result<()> {
        model.take();
        let p = db.retrieve_profiled(QUESTION, 1)?;
        assert_eq!(p.recall_lanes[0].vector[0].id, "D:3");
        assert!((p.recall_lanes[0].vector[0].score - 0.91).abs() < 1e-6);
        assert_eq!(
            model.target_inputs(),
            vec!["[Session context: Carol]\nshe owns a bakery"; usize::from(cold)]
        );
        Ok(())
    };
    check(&db, false)?;
    drop(db);
    check(&reopen()?, false)?;
    // A valid but stale file must also miss on the input digest.
    std::fs::write(&page, old)?;
    check(&reopen()?, true)?;
    assert_eq!(std::fs::read(&page)?, latest);
    let db = reopen()?;
    db.apply(&[replace("new", row("D:1", "restored", "I met Barbara"))])?;
    assert_eq!(db.retrieve_profiled(QUESTION, 1)?.scoped_vectors, 0);
    assert!(!page.exists());
    Ok(())
}

#[test]
fn transient_restoration_keeps_the_committed_vector_even_without_a_disk_copy() -> Result<()> {
    for format in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        let dir = tempdir()?;
        let model = Arc::new(Model::default());
        let db = open(dir.path(), &model, format, 0)?;
        start(&db)?;
        db.apply(&[remove("D:1", "original")])?;
        std::fs::remove_file(cache_page(dir.path()))?;
        model.take();
        model.fail.store(true, Ordering::Release);
        db.apply(&[
            Mutation::Put(row("D:1", "temporary", "I met Barbara")),
            remove("D:1", "temporary"),
        ])?;
        let result = db.retrieve_profiled(QUESTION, 1)?;
        assert_eq!(result.records[0].memory.id, "D:3");
        assert_eq!(result.scoped_vectors, 1);
        assert!(model.target_inputs().is_empty());
    }
    Ok(())
}

#[test]
fn identical_final_inputs_share_one_encoding_across_refresh_batches() -> Result<()> {
    for format in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        let dir = tempdir()?;
        let model = Arc::new(Model::default());
        let reopen = || open(dir.path(), &model, format, 0);
        let db = reopen()?;
        let mut records = Vec::new();
        let mut retire = Vec::new();
        for n in 0..160 {
            let first = format!("C{n}:1");
            let second = format!("C{n}:2");
            records.extend([
                Mutation::Put(row(&first, &first, "I met Barbara")),
                Mutation::Put(row(&second, &second, TARGET)),
            ]);
            retire.push(remove(&first, &first));
        }
        db.apply(&records)?;
        assert_eq!(model.target_inputs(), [ORIGINAL]);
        db.apply(&retire)?;
        assert_eq!(model.target_inputs(), [TARGET]);
        let check = |db: &MemoryEngine| -> Result<()> {
            let result = db.retrieve_profiled(QUESTION, 1)?;
            assert_eq!(result.scoped_vectors, 160);
            assert!((result.recall_lanes[0].vector[0].score - 0.98).abs() < 1e-6);
            assert!(model.target_inputs().is_empty());
            Ok(())
        };
        check(&db)?;
        drop(db);
        check(&reopen()?)?;
    }
    Ok(())
}

#[test]
fn partial_ingest_refreshes_the_committed_prefix() -> Result<()> {
    let dir = tempdir()?;
    let model = Arc::new(Model::default());
    let reopen = || open(dir.path(), &model, VectorStorage::CompactSq8, 0);
    let db = reopen()?;
    start(&db)?;
    let before = db.revision()?;
    model.take();
    let mut batch = vec![remove("D:1", "original")];
    for n in 0..127 {
        let id = format!("padding-{n}");
        batch.push(Mutation::Put(row(&id, &id, "plain note")));
    }
    // This ID is active, so session reservation succeeds. Its key is
    // different, causing the second frame to fail at commit.
    batch.push(remove("D:3", "R000"));
    assert!(db.ingest(&batch).is_err());
    assert_eq!(db.revision()?, before + 1);
    assert_eq!(model.target_inputs(), [TARGET]);
    drop(db);
    let result = reopen()?.retrieve_profiled(QUESTION, 1)?;
    assert_eq!(result.records[0].memory.id, "D:3");
    assert!(model.target_inputs().is_empty());
    Ok(())
}

#[test]
fn overlapping_writers_refresh_only_their_own_sessions_and_share_a_cache_page() -> Result<()> {
    for bulk in [false, true] {
        let dir = tempdir()?;
        let model = Arc::new(Model::default());
        let reopen = || open(dir.path(), &model, VectorStorage::CompactSq8, 0);
        let db = reopen()?;
        db.apply(&[
            Mutation::Put(row("A:0", "a", "I met Barbara")),
            Mutation::Put(row("A:1", "first", "small first target")),
            Mutation::Put(row("B:0", "b", "I met Barbara")),
            Mutation::Put(row("B:1", "second", "small second target")),
        ])?;
        model.take();
        // A takes its snapshot. Then B commits, but cannot fill its slot
        // before A has committed and inspected the newer snapshot.
        let (started_a, allow_a) = model.pause("a simple edit");
        let (started_b, allow_b) = model.pause("small second target");
        let first = db.clone();
        let a = std::thread::spawn(move || {
            let changes = [replace("a", row("A:0", "aa", "a simple edit"))];
            if bulk {
                first.ingest(&changes)
            } else {
                first.apply(&changes)
            }
        });
        started_a.recv_timeout(Duration::from_secs(10)).unwrap();
        let second = db.clone();
        let b = std::thread::spawn(move || {
            second.apply(&[replace("b", row("B:0", "bb", "another plain edit"))])
        });
        started_b.recv_timeout(Duration::from_secs(10)).unwrap();
        allow_a.send(()).unwrap();
        a.join().unwrap()?;
        allow_b.send(()).unwrap();
        b.join().unwrap()?;
        let targets = || {
            model
                .take()
                .into_iter()
                .filter(|s| s.ends_with("target"))
                .collect::<Vec<_>>()
        };
        assert_eq!(targets(), ["small second target", "small first target"]);
        drop(db);
        assert_eq!(reopen()?.retrieve_profiled(QUESTION, 1)?.scoped_vectors, 2);
        assert!(targets().is_empty());
    }
    Ok(())
}

#[test]
fn scoped_inputs_never_overwrite_the_default_or_the_original_vector() -> Result<()> {
    for format in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        let dir = tempdir()?;
        let model = Arc::new(Model::default());
        let reopen = || open(dir.path(), &model, format, 0);
        let db = reopen()?;
        let tagged = |key, body, tags: &[&str]| {
            Mutation::Put(row(key, key, body).with_metadata(MemoryMeta {
                tags: tags.iter().map(|s| s.to_string()).collect(),
                ..Default::default()
            }))
        };
        db.apply(&[
            tagged("D:1", "I met Barbara", &["first", "both"]),
            tagged("D:3", TARGET, &["first", "second", "both", "alone"]),
        ])?;
        assert_eq!(model.target_inputs(), [ORIGINAL]);
        db.apply(&[tagged("D:2", "I saw Carol", &["second", "both"])])?;
        assert_eq!(
            model.target_inputs(),
            ["[Session context: Carol, Barbara]\nshe owns a bakery"]
        );
        let page = cache_page(dir.path());
        let before = std::fs::read(&page)?;
        let check = |db: &MemoryEngine| -> Result<()> {
            for (tag, count, score, expected) in [
                ("first", 0, 0.02, None),
                (
                    "second",
                    2,
                    0.91,
                    Some("[Session context: Carol]\nshe owns a bakery"),
                ),
                ("alone", 1, 0.98, Some(TARGET)),
                ("both", 1, 0.61, None),
                ("", 1, 0.61, None),
            ] {
                let mut scope = QueryContext::default();
                if !tag.is_empty() {
                    scope.filter.tags.push(tag.to_owned());
                }
                model.take();
                let p = db.retrieve_profiled_with_context(QUESTION, Some(1), &scope)?;
                let target = p.recall_lanes[0]
                    .vector
                    .iter()
                    .find(|h| h.id == "D:3")
                    .unwrap();
                assert!((target.score - score).abs() < 0.01, "{tag} {target:?}");
                assert_eq!(p.scoped_vectors, count, "{tag}");
                assert_eq!(
                    model.target_inputs(),
                    expected.into_iter().collect::<Vec<_>>(),
                    "{tag}"
                );
                assert_eq!(std::fs::read(&page)?, before, "{tag}");
            }
            Ok(())
        };
        check(&db)?;
        drop(db);
        // Query-only variations go first on a cold instance, before the
        // natural input has been resolved from the shared page even once.
        check(&reopen()?)?;
    }
    Ok(())
}

#[test]
fn unwritable_cache_does_not_change_commit_or_query_semantics() -> Result<()> {
    let dir = tempdir()?;
    let model = Arc::new(Model::default());
    let reopen = || open(dir.path(), &model, VectorStorage::CompactSq8, 0);
    let db = reopen()?;
    start(&db)?;
    let path = dir.path().join(".memoryh-context");
    // A regular file in place of the cache directory fails on all platforms,
    // including tests run as a privileged user.
    std::fs::write(&path, "blocked")?;
    let rev = db.revision()?;
    model.take();
    assert_eq!(db.apply(&[remove("D:1", "original")])?, rev + 1);
    assert_eq!(model.target_inputs(), [TARGET]);
    let read = |db: &MemoryEngine, cold: bool| -> Result<()> {
        model.take();
        assert_eq!(
            db.retrieve_profiled(QUESTION, 1)?.records[0].memory.id,
            "D:3"
        );
        assert_eq!(db.revision()?, rev + 1);
        assert_eq!(model.target_inputs(), vec![TARGET; usize::from(cold)]);
        Ok(())
    };
    read(&db, false)?;
    drop(db);
    read(&reopen()?, true)?;
    assert_eq!(std::fs::read_to_string(&path)?, "blocked");
    std::fs::remove_file(path)?;
    read(&reopen()?, true)?;
    read(&reopen()?, false)?;
    Ok(())
}

#[test]
#[ignore = "requires a local Qwen encoder and tokenizer, with ONNX Runtime or GGML"]
fn qwen_matches_independent_literal_inputs_after_edit_filter_and_retraction() -> Result<()> {
    use std::{env, path::PathBuf};
    assert!(env::var_os("MEMORYH_EMBED_BASE_URL").is_none());
    let encoder = env::var_os("QWEN_ENCODER_DIR").map_or_else(
        || PathBuf::from("target/memoryh-models/qwen"),
        PathBuf::from,
    );
    let runtime = env::var_os("ONNX_RUNTIME_LIB")
        .map(PathBuf::from)
        .unwrap_or_default();
    let dir = tempdir()?;
    let models = EngineModels::load_with_adapters(
        &encoder,
        dir.path(),
        &runtime,
        2,
        None,
        None,
        Some(Arc::new(Model::default())),
    )?
    .with_llm_router(planner())
    .with_derived_views(false)
    .with_max_hops(1)?
    .with_recompute_options(RecomputeOptions {
        max_recompute: 0,
        cache_capacity: 0,
        ..Default::default()
    });
    let score = |db: &MemoryEngine, id: &str, hide: bool| -> Result<f64> {
        let mut scope = QueryContext::default();
        if hide {
            scope.filter.tags.push("answer".into());
        }
        let profile = db.retrieve_profiled_with_context(QUESTION, Some(1), &scope)?;
        assert_eq!(profile.recomputed_vectors, 0);
        Ok(profile.recall_lanes[0]
            .vector
            .iter()
            .find(|h| h.id == id)
            .unwrap()
            .score)
    };
    // These are standalone plain bodies. They never use session or date
    // metadata and cannot consult the production envelope builder for a prefix.
    let reference = MemoryEngine::open(dir.path(), Options::default(), models.clone())?;
    for (id, literal) in [
        (
            "prior",
            "[Date: 1970-01-01 | Session context: Barbara]\nuser: she owns a bakery",
        ),
        (
            "edited",
            "[Date: 1970-01-01 | Session context: Carol]\nuser: she owns a bakery",
        ),
        ("alone", "[Date: 1970-01-01]\nuser: she owns a bakery"),
    ] {
        reference.apply(&[Mutation::Put(row(id, id, literal))])?;
    }
    let prior = score(&reference, "prior", false)?;
    let edited = score(&reference, "edited", false)?;
    let alone = score(&reference, "alone", false)?;
    eprintln!("Qwen literal scores prior={prior} edited={edited} alone={alone}");
    assert!((prior - edited).abs() > 1e-5 && (edited - alone).abs() > 1e-5);
    for format in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        let actual = tempdir()?;
        let reopen = || {
            MemoryEngine::open(
                actual.path(),
                Options::default().with_vector_storage(format),
                models.clone(),
            )
        };
        let db = reopen()?;
        db.apply(&[Mutation::Put(row("D:1", "source", "I met Barbara"))])?;
        db.apply(&[Mutation::Put(row("D:2", "target", TARGET).with_metadata(
            MemoryMeta {
                role: Some("user".into()),
                timestamp_ms: Some(0),
                tags: vec!["answer".into()],
                ..Default::default()
            },
        ))])?;
        if format == VectorStorage::Fp32 {
            assert!((score(&db, "target", false)? - prior).abs() < 1e-5);
        }
        db.apply(&[replace("source", row("D:1", "corrected", "I met Carol"))])?;
        let check = |db: &MemoryEngine| -> Result<()> {
            assert!((score(db, "target", false)? - edited).abs() < 1e-5);
            assert!((score(db, "target", true)? - alone).abs() < 1e-5);
            Ok(())
        };
        check(&db)?;
        db.compact_vectors()?;
        drop(db);
        let db = reopen()?;
        check(&db)?;
        db.apply(&[remove("D:1", "corrected")])?;
        assert!((score(&db, "target", false)? - alone).abs() < 1e-5);
    }
    Ok(())
}
