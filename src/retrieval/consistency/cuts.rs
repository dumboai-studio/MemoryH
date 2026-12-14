//! Metamorphic checks on the real Store. No reference-model state, window
//! reconstruction, or production exclusion code determines the expectation.
use crate::{Memory, MemoryMeta, Mutation, Options, Result, Store, VectorStorage};
use std::collections::BTreeSet;

fn edits(session: &str, late: bool, flip: bool, move_first: bool, via: &str) -> Vec<Mutation> {
    let source = usize::from(!flip);
    let other = 1 - source;
    let pivot = if late { source } else { other };
    let id = |suffix: &str| format!("{session}/{suffix}");
    let memory = |slot: usize, suffix: &str, kind: &str| {
        Memory {
            key: format!("{session}:{slot}"),
            id: id(suffix),
            body: "note".into(),
            ..Default::default()
        }
        .with_metadata(MemoryMeta {
            entities: if kind == "edit" {
                vec![]
            } else {
                vec!["Ada".into(), "Barbara".into()]
            },
            namespace: (kind == "named").then(|| "away".to_owned()),
            standalone: kind == "standalone",
            session_id: (kind == "session").then(|| format!("other-{session}")),
            turn_index: (kind == "session").then_some(slot as u64),
            ..Default::default()
        })
    };
    let change = |slot, old: &str, new, kind| Mutation::Replace {
        expected_id: id(old),
        memory: memory(slot, new, kind),
    };
    let mut ops = vec![
        Mutation::Put(memory(source, "source", "same")),
        Mutation::Put(memory(other, "other", "same")),
        Mutation::Put(memory(3, "target", "edit")),
        change(pivot, if late { "source" } else { "other" }, "tmp", via),
        change(pivot, "tmp", "back", "same"),
        change(other, if late { "other" } else { "back" }, "edit", "edit"),
        change(
            source,
            if late { "back" } else { "source" },
            "final",
            "named",
        ),
    ];
    if late {
        ops.swap(1, 2);
    }
    if move_first {
        ops.swap(5, 6);
    }
    ops
}

#[test]
fn every_neutral_cut_preserves_the_exact_set_of_stale_vectors() -> Result<()> {
    // At every possible cut after the first three writes the target's
    // literal header is still [Barbara, Ada]. Only the last edit removes
    // the last visible copy. Vary position and departure order separately.
    let mut writes: [Vec<Mutation>; 7] = Default::default();
    let mut expected = BTreeSet::new();
    for via in ["same", "edit", "named", "standalone", "session"] {
        for late in [true, false] {
            for flip in [true, false] {
                for move_first in [true, false] {
                    let session = format!("{via}-{late}-{flip}-{move_first}");
                    let ops = edits(&session, late, flip, move_first, via);
                    for (step, edit) in writes.iter_mut().zip(ops) {
                        step.push(edit);
                    }
                    // The last visible copy is gone in either history.
                    expected.insert(format!("{session}/target"));
                }
            }
        }
    }
    assert_eq!(expected.len(), 40);
    for format in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        let options = Options::default().with_vector_storage(format);
        for cuts in 0..16 {
            let dir = tempfile::tempdir()?;
            let open = || Store::open(dir.path(), options.clone());
            let mut store = open()?;
            let mut pending = Vec::new();
            for (step, part) in writes.iter().enumerate() {
                pending.extend_from_slice(part);
                if step != 6 && (step < 2 || cuts & (1 << (step - 2)) == 0) {
                    continue;
                }
                let vectors: Vec<_> = pending
                    .iter()
                    .map(|op| match op {
                        Mutation::Put(m) if m.id.ends_with("/target") => Some(&[1., 0.][..]),
                        _ => None,
                    })
                    .collect();
                store.apply_with_embeddings(&pending, &vectors)?;
                pending.clear();
                if step != 6 {
                    assert!(store.index.retrieval.changes.is_empty());
                    if cuts == 15 {
                        store.compact_vectors()?;
                        drop(store);
                        store = open()?;
                    }
                }
            }
            let check = |db: &Store| {
                let index = &db.index.retrieval;
                let actual = index
                    .changes
                    .keys()
                    .map(|n| index.names[n].to_owned())
                    .collect::<BTreeSet<_>>();
                assert_eq!(actual, expected, "{format:?} cuts={cuts:04b}");
            };
            check(&store);
            store.compact_vectors()?;
            drop(store);
            check(&open()?);
        }
    }
    Ok(())
}

#[test]
fn a_shadowed_input_stays_stale_regardless_of_which_producer_moves() -> Result<()> {
    for format in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        for (restore, move_original) in [(false, false), (true, false), (true, true)] {
            let dir = tempfile::tempdir()?;
            let open = || {
                Store::open(
                    dir.path(),
                    Options {
                        segment_bytes: 32,
                        ..Default::default()
                    }
                    .with_vector_storage(format),
                )
            };
            let mut store = open()?;
            let ops = edits("D", true, false, false, "edit");
            // Only D:1 was present at encoding. D:0 has since taken over.
            let v = Some(&[1., 0.][..]);
            store.apply_with_embeddings(&ops[..4], &[None, v, None, None])?;
            let check = |db: &Store, mandatory: bool| {
                let index = &db.index.retrieval;
                let target = index.document("D/target").unwrap();
                assert_eq!(
                    index.changes.get(&target.number).map(|c| c.row),
                    mandatory.then(|| target.vector.unwrap()),
                    "{format:?} restore={restore} move_original={move_original}"
                );
            };
            check(&store, false);
            // A merged prefix must preserve the WAL input even when a
            // different row provides the same literal header.
            for i in 0..35 {
                let id = format!("tail-{i}");
                store.apply(&[Mutation::Put(Memory {
                    key: id.clone(),
                    id,
                    body: "note".into(),
                    ..Default::default()
                })])?;
            }
            drop(store);
            let mut store = open()?;
            if restore {
                store.apply(&ops[4..5])?;
            }
            store.apply(&[Mutation::Put(
                Memory {
                    key: "D:2".into(),
                    id: "shadow".into(),
                    body: "note".into(),
                    ..Default::default()
                }
                .with_metadata(MemoryMeta {
                    entities: (0..12).map(|i| format!("name{i}")).collect(),
                    ..Default::default()
                }),
            )])?;
            store.compact_vectors()?;
            drop(store);
            let mut store = open()?;
            check(&store, true);
            if move_original {
                store.apply(&[Mutation::Retract {
                    key: "D:0".into(),
                    expected_id: "D/other".into(),
                }])?;
                store.apply(&ops[6..])?;
            } else {
                let mut other = store.get("D:0")?.unwrap().memory;
                other.id = "moved".to_owned();
                other.meta.as_mut().unwrap().namespace = Some("away".into());
                store.apply(&[Mutation::Replace {
                    expected_id: "D/other".into(),
                    memory: other,
                }])?;
            }
            // The twelve newer names still hide every old producer.
            check(&store, true);
            store.compact_vectors()?;
            drop(store);
            check(&open()?, true);
        }
    }
    Ok(())
}
