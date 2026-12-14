//! A slow, independent oracle. It stores literal strings for every write,
//! scans every live record at commit and never uses the production window,
//! dependency tracking, signature or checkpoint to decide what is expected.
#[cfg(feature = "engine")]
mod cuts;
use crate::{Memory, MemoryMeta, Mutation, Options, Result, Store, VectorStorage};
use std::collections::BTreeMap;
#[cfg(feature = "engine")]
use std::collections::BTreeSet;

type Window = Vec<(u64, Vec<String>)>;

fn render<'a>(rows: impl Iterator<Item = &'a (u64, Vec<String>)>) -> Vec<String> {
    let mut names = Vec::new();
    for (_, values) in rows.filter(|(_, v)| !v.is_empty()).take(8) {
        for name in values {
            if !names.contains(name) {
                names.push(name.clone());
            }
        }
    }
    names.truncate(12);
    names
}

fn verify_subsets(rows: &Window) -> usize {
    let mut session = super::context::SessionAnchors::default();
    for (i, (doc, names)) in rows.iter().enumerate() {
        session.set(&format!("D:{}", 15 - i), *doc, Some(names.clone()));
    }
    let cases = 1 << rows.len();
    for mask in 0..cases {
        let keep = |id: u64| mask & (1usize << id) == 0;
        let expected = render(rows.iter().filter(|(id, _)| keep(*id)));
        assert_eq!(
            session.context_excluding("D:16", |id| !keep(id)),
            expected,
            "mask={mask:x} rows={rows:?}"
        );
    }
    cases
}

#[test]
fn exclusion_is_equivalent_to_rebuilding_the_literal_header() {
    // All four-turn histories over this alphabet, against every subset of
    // departures, including replacements that change only entity order.
    let alphabet = ["", "A", "B", "AB", "BA", "C"];
    let mut cases = 0;
    for mut ordinal in 0..alphabet.len().pow(4) {
        let rows = (0..4)
            .map(|id| {
                let value = alphabet[ordinal % alphabet.len()];
                ordinal /= alphabet.len();
                (id, value.chars().map(|c| c.to_string()).collect())
            })
            .collect();
        cases += verify_subsets(&rows);
    }
    // Exercise both cutoffs with rows beyond the cutoffs. The ninth
    // producer and the thirteenth name can matter after an exclusion.
    for width in [1, 3] {
        let rows = (0..16)
            .map(|id| {
                (
                    id,
                    (0..width)
                        .map(|j| format!("name{}", (id * width + j) % 17))
                        .collect(),
                )
            })
            .collect();
        cases += verify_subsets(&rows);
    }
    assert_eq!(cases, 151_808);
}

#[cfg(feature = "engine")]
#[test]
fn changes_follow_the_live_sixteen_turn_window() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let open = || Store::open(dir.path(), Options::default());
    let mut store = open()?;
    let producer = |revision, name: &str| Memory {
        id: format!("source-{revision}"),
        key: "D:0".into(),
        body: name.into(),
        ..Default::default()
    };
    let mut writes = vec![Mutation::Put(producer(0, "Barbara"))];
    writes.extend((1..=32).map(|i| {
        Mutation::Put(Memory {
            id: format!("turn-{i}"),
            key: format!("D:{i}"),
            body: "she has a bakery".into(),
            ..Default::default()
        })
    }));
    store.apply_with_embeddings(&writes, &vec![Some(&[1., 0.][..]); writes.len()])?;
    let check = |store: &Store, count| {
        let index = &store.index.retrieval;
        assert_eq!(index.changes.len(), count);
        assert_eq!(index.changed_docs.count, count);
    };
    check(&store, 0);
    let replace = |i, name| Mutation::Replace {
        expected_id: format!("source-{}", i - 1),
        memory: producer(i, name),
    };
    for i in 1..=8 {
        store.apply(&[replace(i, if i % 2 == 0 { "Carol" } else { "Alice" })])?;
        check(&store, 16);
    }
    store.compact_vectors()?;
    drop(store);
    let mut store = open()?;
    check(&store, 16);
    store.apply(&[Mutation::Retract {
        key: "D:16".into(),
        expected_id: "turn-16".into(),
    }])?;
    check(&store, 15);
    store.apply(&[replace(9, "Barbara")])?;
    check(&store, 0);
    store.compact_vectors()?;
    drop(store);
    check(&open()?, 0);
    Ok(())
}

#[derive(Clone, Debug, Default)]
struct Turn {
    id: String,
    ordinal: u64,
    session: u8,
    named: bool,
    standalone: bool,
    tagged: bool,
    time: i64,
    vector: bool,
    anchors: Vec<String>,
    encoded: Vec<String>,
}

type Live = BTreeMap<u64, Turn>;

fn window(live: &Live, target: &Turn, visible: impl Fn(&Turn) -> bool) -> Window {
    if target.standalone {
        return Vec::new();
    }
    let mut rows: Vec<_> = live
        .values()
        .filter(|row| {
            !row.standalone
                && row.named == target.named
                && row.session == target.session
                && row.ordinal < target.ordinal
                && target.ordinal - row.ordinal <= 16
                && !row.anchors.is_empty()
                && visible(row)
        })
        .collect();
    rows.sort_by_key(|row| std::cmp::Reverse(row.ordinal));
    rows.into_iter()
        .map(|r| (r.ordinal, r.anchors.clone()))
        .collect()
}

fn batch(
    live: &mut Live,
    rng: &mut fastrand::Rng,
    serial: &mut u64,
    step: usize,
) -> (Vec<Mutation>, Vec<bool>) {
    let mut mutations = Vec::new();
    let mut vectors = Vec::new();
    let len = if step == 0 { 20 } else { rng.usize(1..=6) };
    for i in 0..len {
        *serial += 1;
        // A small hot set encourages repeat edits, retractions followed by
        // puts in the same frame and several versions of a moving source.
        let slot = if step == 0 {
            i as u64
        } else if rng.bool() {
            rng.u64(0..5)
        } else {
            rng.u64(0..23)
        };
        let key = format!("host-{slot}");
        let prior = live.remove(&slot);
        if let Some(old) = &prior
            && rng.u8(0..6) == 0
        {
            mutations.push(Mutation::Retract {
                key,
                expected_id: old.id.clone(),
            });
            vectors.push(false);
            continue;
        }
        let anchors = match rng.u8(0..10) {
            0 | 1 => vec![],
            2..=4 => vec!["Ada".to_owned()],
            5 => vec!["Ada".into(), "Bert".into()],
            6 => vec!["Bert".into(), "Ada".into()],
            7 => (0..12).map(|k| format!("term{k}")).collect(),
            _ => vec![format!("entity{}", rng.u8(0..6))],
        };
        let mut t = Turn {
            id: format!("v{serial}"),
            // Same logical key can move within a session too. Use the far
            // end of u64 to cover the saturating forward window.
            ordinal: if step != 0 && rng.u8(0..8) == 0 {
                u64::MAX - slot
            } else {
                slot
            },
            session: u8::from(step != 0 && rng.u8(0..5) == 0),
            named: step != 0 && rng.u8(0..5) == 0,
            standalone: step != 0 && rng.u8(0..8) == 0,
            tagged: rng.bool(),
            time: rng.i64(0..10),
            vector: rng.u8(0..5) != 0,
            anchors,
            encoded: vec![],
        };
        // The entire reference model for validity. Remember only the text
        // encoded at insertion; no provider identity or transition history.
        t.encoded = render(window(live, &t, |_| true).iter());
        let next = Memory {
            id: t.id.clone(),
            key,
            body: "note".into(),
            ..Default::default()
        }
        .with_metadata(MemoryMeta {
            session_id: Some(format!("S{}", t.session)),
            turn_index: Some(t.ordinal),
            standalone: t.standalone,
            namespace: t.named.then(|| "away".into()),
            tags: if t.tagged {
                vec!["live".into()]
            } else {
                vec![]
            },
            timestamp_ms: Some(t.time),
            // Host entities are prepended in the order received.
            entities: t.anchors.iter().rev().cloned().collect(),
            ..Default::default()
        });
        mutations.push(match prior {
            Some(old) => Mutation::Replace {
                expected_id: old.id,
                memory: next,
            },
            None => Mutation::Put(next),
        });
        vectors.push(t.vector);
        live.insert(slot, t);
    }
    (mutations, vectors)
}

fn check(store: &Store, live: &Live, label: &str) {
    let index = &store.index.retrieval;
    assert_eq!(index.count, live.len(), "{label}");
    for target in live.values() {
        let doc = index.document(&target.id).unwrap();
        let now = render(window(live, target, |_| true).iter());
        assert_eq!(
            index.context.sessions.context(doc.key),
            now,
            "header {label} {target:?}"
        );
        if target.vector {
            assert_eq!(
                doc.context_signature,
                super::context::signature(&target.encoded),
                "write {label} {target:?}"
            );
        }
        #[cfg(feature = "engine")]
        {
            let stale = target.vector && now != target.encoded;
            assert_eq!(
                index.changed_docs.has(doc.number),
                stale,
                "stale {label} {target:?}"
            );
            let change = index.changes.get(&doc.number);
            assert_eq!(change.is_some(), stale, "changed {label} {target:?}");
            if let Some(c) = change {
                assert_eq!(index.vector_ids.try_get(&c.row), Some(doc.number));
                assert_eq!(c.signature, super::context::signature(&now));
            }
        }
    }
    #[cfg(feature = "engine")]
    {
        let expected = live
            .values()
            .filter(|t| t.vector && t.encoded != render(window(live, t, |_| true).iter()))
            .count();
        assert_eq!(index.changes.len(), expected, "retired changes {label}");
        assert_eq!(index.changed_docs.count, expected, "retired bitmap {label}");
    }
    #[cfg(feature = "engine")]
    for (named, tag, cutoff) in [
        (false, false, None),
        (false, true, None),
        (true, false, None),
        (false, false, Some(4)),
        (true, true, Some(7)),
    ] {
        let context = crate::engine::QueryContext {
            filter: crate::MemoryFilter {
                namespace: named.then(|| "away".to_owned()),
                tags: if tag { vec!["live".to_owned()] } else { vec![] },
            },
            as_of_ms: cutoff,
            ..Default::default()
        };
        let visible =
            |r: &Turn| r.named == named && (!tag || r.tagged) && cutoff.is_none_or(|t| r.time <= t);
        let mut expected = BTreeSet::new();
        let view = index.for_query(&context, None);
        for target in live.values().filter(|t| visible(t)) {
            let now = render(window(live, target, visible).iter());
            let key = view.document_key(&target.id).unwrap();
            assert_eq!(
                view.context.sessions.context(key),
                now,
                "visible header {label} {target:?}"
            );
            if target.vector && now != target.encoded {
                expected.insert(target.id.as_str());
            }
        }
        let routed: BTreeSet<_> = view
            .scoped_rows
            .iter()
            .map(|(n, row)| {
                assert_eq!(index.vector_ids.try_get(row), Some(*n));
                &view.names[n]
            })
            .collect();
        assert_eq!(view.scoped_rows.len(), routed.len());
        assert_eq!(
            routed, expected,
            "routed {label} named={named} tag={tag} cutoff={cutoff:?}"
        );
    }
}

fn sequence(seed: u64, format: VectorStorage, steps: usize) -> Result<()> {
    let mut rng = fastrand::Rng::with_seed(seed);
    let mut live = Live::new();
    let mut serial = 0;
    let dir = tempfile::tempdir()?;
    let options = Options {
        // Exercise both a merged prefix (one frame per segment) and
        // ordinary multi-frame tails across the same compact/reopen cycle.
        segment_bytes: if seed == 0 { 32 } else { 64 * 1024 },
        ..Default::default()
    }
    .with_vector_storage(format);
    let open = || Store::open(dir.path(), options.clone());
    let mut store = open()?;
    for step in 0..steps {
        let (ops, mask) = batch(&mut live, &mut rng, &mut serial, step);
        let vectors: Vec<_> = mask
            .iter()
            .map(|&yes| yes.then_some(&[1., 0.][..]))
            .collect();
        store.apply_with_embeddings(&ops, &vectors)?;
        let label = format!("seed={seed} step={step} storage={format:?}");
        check(&store, &live, &label);
        if step % 13 == 9 {
            store.compact_vectors()?;
            check(&store, &live, &format!("compact {label}"));
        }
        if step % 11 == 8 || step + 1 == steps {
            drop(store);
            store = open()?;
            check(&store, &live, &format!("reopened {label}"));
        }
    }
    // Force independent replay without any sidecars or merged prefix.
    drop(store);
    let wal = tempfile::tempdir()?;
    for f in std::fs::read_dir(dir.path())? {
        let file = f?;
        if file.path().extension().is_some_and(|ext| ext == "mhl") {
            std::fs::copy(file.path(), wal.path().join(file.file_name()))?;
        }
    }
    let fresh = Store::open(wal.path(), options)?;
    assert_eq!(fresh.revision(), steps as u64);
    check(&fresh, &live, &format!("WAL seed={seed} format={format:?}"));
    Ok(())
}

#[test]
fn randomized_writes_match_a_full_rebuild_after_every_commit() -> Result<()> {
    // Set both variables to replay a reported seed in isolation.
    let var = |name| {
        std::env::var(name)
            .ok()
            .map(|s| s.parse::<u64>().expect("numeric test parameter"))
    };
    let first = var("MEMORYH_TEST_CONTEXT_SEED").unwrap_or(0);
    let cases = var("MEMORYH_TEST_CONTEXT_CASES").unwrap_or(4);
    assert!(cases > 0);
    for offset in 0..cases {
        let seed = first.wrapping_add(offset);
        for format in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
            sequence(seed, format, 48)?;
        }
    }
    Ok(())
}
