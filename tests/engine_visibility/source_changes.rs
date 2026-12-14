//! Pin the actual ranking and encoding budget across public Engine entry points.
use super::*;

fn engine(path: &Path, format: VectorStorage) -> Result<MemoryEngine> {
    let model = models(path, Default::default())?.with_recompute_options(
        memoryh::engine::RecomputeOptions {
            max_recompute: 0,
            cache_capacity: 0,
            ..Default::default()
        },
    );
    MemoryEngine::open(path, Options::default().with_vector_storage(format), model)
}

fn replace(key: &str, old: &str, new: &str, body: &str, named: bool) -> Mutation {
    let mut next = mem(new, body);
    next.key = key.to_owned();
    if named {
        next = next.with_metadata(MemoryMeta {
            namespace: Some("away".into()),
            ..Default::default()
        });
    }
    Mutation::Replace {
        expected_id: old.to_owned(),
        memory: next,
    }
}

fn source(old: &str, new: &str, named: bool) -> Mutation {
    let mut next = mem(new, "I met Barbara").with_metadata(MemoryMeta {
        namespace: named.then(|| "elsewhere".to_owned()),
        entities: vec!["Barbara".into()],
        ..Default::default()
    });
    next.key = "D:1".to_owned();
    Mutation::Replace {
        expected_id: old.into(),
        memory: next,
    }
}

fn rivals(n: usize) -> impl Iterator<Item = Mutation> {
    (0..n).map(|i| Mutation::Put(mem(&format!("R{i:03}"), &format!("rival {i}"))))
}

#[test]
fn restored_source_still_matters_after_it_is_shadowed() -> Result<()> {
    for format in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        for (named, split) in [(false, false), (true, false), (true, true)] {
            let dir = tempdir()?;
            let db = engine(dir.path(), format)?;
            let mut first = vec![
                Mutation::Put(mem("D:1", "I met Barbara")),
                Mutation::Put(mem("D:3", "she owns a bakery")),
            ];
            first.extend(rivals(128));
            db.apply(&first)?;
            let restore = [
                source("D:1", "tmp", named),
                source("tmp", "restored", false),
            ];
            for batch in restore.chunks(if split { 1 } else { 2 }) {
                db.apply(batch)?;
            }
            db.apply(
                &[Mutation::Put(mem("D:2", "temporary bakery").with_metadata(
                    MemoryMeta {
                        entities: (0..12).map(|i| format!("Filler{i:02}")).collect(),
                        ..Default::default()
                    },
                ))],
            )?;
            // Seal while the source is shadowed, before the final departure.
            db.compact_vectors()?;
            drop(db);
            let db = engine(dir.path(), format)?;
            db.apply(&[source("restored", "final", true)])?;
            let check = |db: &MemoryEngine| -> Result<()> {
                let profile = db.retrieve_profiled("Sourdough", 1)?;
                assert_eq!(
                    (profile.scoped_vectors, profile.recomputed_vectors),
                    (2, 0),
                    "{format:?} named={named} split={split}"
                );
                assert_eq!(profile.recall_lanes[0].vector[0].id, "D:3");
                Ok(())
            };
            check(&db)?;
            db.compact_vectors()?;
            drop(db);
            check(&engine(dir.path(), format)?)?;
        }
    }
    Ok(())
}

#[test]
fn duplicate_at_encoding_behaves_identically_across_ingest_boundaries() -> Result<()> {
    let mut ops = vec![
        Mutation::Put(mem("D:1", "I met Barbara")),
        Mutation::Put(mem("D:0", "I met Barbara")),
        Mutation::Put(mem("D:2", "she owns a bakery")),
    ];
    ops.extend(rivals(125));
    assert_eq!(ops.len(), 128);
    ops.push(Mutation::Retract {
        key: "D:0".into(),
        expected_id: "D:0".into(),
    });
    ops.push(source("D:1", "away", true));
    for format in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        for mode in ["apply", "split", "ingest"] {
            let dir = tempdir()?;
            let db = engine(dir.path(), format)?;
            match mode {
                "apply" => {
                    db.apply(&ops)?;
                }
                "split" => {
                    db.apply(&ops[..128])?;
                    db.apply(&ops[128..])?;
                }
                "ingest" => {
                    assert_eq!(db.ingest(&ops)?, 2);
                }
                _ => unreachable!(),
            }
            let check = |db: &MemoryEngine| -> Result<()> {
                let profile = db.retrieve_profiled("Sourdough", 1)?;
                assert_eq!(
                    (profile.scoped_vectors, profile.recomputed_vectors),
                    (1, 0),
                    "{format:?} {mode}"
                );
                assert_eq!(profile.recall_lanes[0].vector[0].id, "D:2");
                let scoped = db.retrieve_profiled_with_context(
                    "Sourdough",
                    Some(1),
                    &QueryContext {
                        as_of_ms: Some(1000),
                        ..Default::default()
                    },
                )?;
                assert_eq!(scoped.scoped_vectors, 1);
                assert_eq!(scoped.recall_lanes[0].vector[0].id, "D:2");
                Ok(())
            };
            check(&db)?;
            db.compact_vectors()?;
            drop(db);
            check(&engine(dir.path(), format)?)?;
        }
    }
    Ok(())
}

#[test]
fn unrelated_queries_do_not_encode_a_backlog_of_duplicate_successors() -> Result<()> {
    check_backlog(false)?;
    check_backlog(true)
}

fn check_backlog(round_trip: bool) -> Result<()> {
    let mut writes = Vec::new();
    let mut leave = Vec::new();
    let mut restore = Vec::new();
    let mut edits = Vec::new();
    for session in 0..64 {
        let key = |n| format!("D{session}:{n}");
        for n in [1, 0] {
            writes.push(Mutation::Put(mem(&key(n), "I met Barbara")));
        }
        for n in 2..=16 {
            writes.push(Mutation::Put(mem(
                &key(n),
                &format!("old bakery {session} {n}"),
            )));
        }
        let mut other = key(0);
        if round_trip {
            let tmp = format!("tmp-{session}");
            other = format!("back-{session}");
            leave.push(replace(&key(0), &key(0), &tmp, "I met Barbara", true));
            restore.push(replace(&key(0), &tmp, &other, "I met Barbara", false));
        }
        edits.push(replace(
            &key(1),
            &key(1),
            &format!("away-{session}"),
            "I met Barbara",
            true,
        ));
        edits.push(Mutation::Retract {
            key: key(0),
            expected_id: other,
        });
    }
    // Keep the 128 edits in a single ingest frame, after all 960 successors.
    writes.extend(rivals(192));
    assert_eq!(writes.len() % 128, 0);
    if round_trip {
        // A commit separates departure from return. D:1 covers the entire
        // interval so none of the 960 target inputs changes at either cut.
        writes.extend(leave);
        writes.extend((0..64).map(|i| Mutation::Put(mem(&format!("pad{i}"), "past note"))));
        writes.extend(restore);
        writes.extend((64..128).map(|i| Mutation::Put(mem(&format!("pad{i}"), "past note"))));
        assert_eq!(writes.len() % 128, 0);
    }
    writes.extend(edits);
    for format in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        let dir = tempdir()?;
        let seen = Arc::new(Mutex::new(Vec::new()));
        let open = || {
            MemoryEngine::open(
                dir.path(),
                Options::default().with_vector_storage(format),
                models(dir.path(), seen.clone())?.with_recompute_options(
                    memoryh::engine::RecomputeOptions {
                        max_recompute: 0,
                        cache_capacity: 0,
                        ..Default::default()
                    },
                ),
            )
        };
        let db = open()?;
        db.ingest(&writes)?;
        let bakery_count = || {
            seen.lock()
                .unwrap()
                .iter()
                .flatten()
                .filter(|text| text.contains("old bakery"))
                .count()
        };
        // Each successor is written with Barbara, then refreshed once
        // without her. Count actual texts, not a profiling counter.
        {
            let calls = seen.lock().unwrap();
            let mut rows = std::collections::BTreeMap::new();
            for text in calls.iter().flatten().filter(|t| t.contains("old bakery")) {
                *rows.entry(text.as_str()).or_insert(0) += 1;
            }
            assert_eq!(rows.len(), 1920);
            assert!(rows.values().all(|&count| count == 1));
            assert_eq!(
                rows.keys().filter(|s| s.starts_with("old bakery")).count(),
                960
            );
            assert_eq!(
                rows.keys()
                    .filter(|s| s.starts_with("[Session context: Barbara]"))
                    .count(),
                960
            );
        }
        let check = |db: &MemoryEngine| -> Result<()> {
            seen.lock().unwrap().clear();
            let profile = db.retrieve_profiled("Sourdough", 1)?;
            assert_eq!(profile.scoped_vectors, 960, "{format:?}");
            assert_eq!(profile.recomputed_vectors, 0);
            assert!(
                profile.recall_lanes[0]
                    .vector
                    .iter()
                    .all(|h| h.id.starts_with('D'))
            );
            assert_eq!(bakery_count(), 0, "{format:?}");
            Ok(())
        };
        check(&db)?;
        check(&db)?;
        db.compact_vectors()?;
        drop(db);
        check(&open()?)?;
    }
    Ok(())
}

#[path = "transaction_cuts.rs"]
mod transaction_cuts;
