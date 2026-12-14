//! A black-box comparison of identical writes, independent of the window
//! oracle. The only variable is where commits fall in a 129-element stream.
use super::*;

#[derive(Clone, Copy, Debug)]
enum Cut {
    One,
    Manual,
    Reopen,
    Ingest,
}

#[derive(Debug, PartialEq)]
struct Observation {
    texts: Vec<String>,
    heads: Vec<(Memory, Option<String>)>,
    scoped: usize,
    winner: String,
}

fn run(format: VectorStorage, late: bool, cut: Cut) -> Result<Observation> {
    let dir = tempdir()?;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let model = models(dir.path(), seen.clone())?.with_recompute_options(
        memoryh::engine::RecomputeOptions {
            max_recompute: 0,
            cache_capacity: 0,
            ..Default::default()
        },
    );
    let open = |path: &Path| {
        MemoryEngine::open(
            path,
            Options::default().with_vector_storage(format),
            model.clone(),
        )
    };
    let mut db = open(dir.path())?;
    let mut first = [
        Mutation::Put(mem("D:1", "I met Barbara")),
        Mutation::Put(mem("D:0", "I saw Barbara")),
        Mutation::Put(mem("D:3", "she owns a bakery")),
        Mutation::Put(mem("R127", "rival 127")),
    ];
    if late {
        first.swap(1, 2);
    }
    db.apply(&first)?;

    // D:3 sees Barbara throughout the round trip, and still sees Barbara
    // after D:0 is corrected. Both possible cuts preserve the exact header.
    let cycle = if late {
        [
            replace("D:1", "D:1", "tmp", "okay", false),
            replace("D:1", "tmp", "back", "I met Barbara", false),
        ]
    } else {
        [
            replace("D:0", "D:0", "tmp", "I saw Barbara yesterday", true),
            replace("D:0", "tmp", "back", "I saw Barbara", false),
        ]
    };
    let last = [
        replace(
            "D:0",
            if late { "D:0" } else { "back" },
            "edit",
            "past update",
            false,
        ),
        source(if late { "back" } else { "D:1" }, "final", true),
    ];
    if late {
        for edit in &cycle {
            db.apply(std::slice::from_ref(edit))?;
        }
    }
    let mut stream: Vec<_> = rivals(127).collect();
    stream.extend_from_slice(if late { &last } else { &cycle });
    assert_eq!(stream.len(), 129);
    match cut {
        Cut::One => {
            db.apply(&stream)?;
        }
        Cut::Manual | Cut::Reopen => {
            db.apply(&stream[..128])?;
            if matches!(cut, Cut::Reopen) {
                db.compact_vectors()?;
                drop(db);
                db = open(dir.path())?;
            }
            db.apply(&stream[128..])?;
        }
        Cut::Ingest => {
            let rev = db.revision()?;
            assert_eq!(db.ingest(&stream)?, rev + 2);
        }
    }
    if !late {
        db.apply(&last)?;
    }
    let texts: Vec<_> = seen.lock().unwrap().drain(..).flatten().collect();
    // A separately committed intermediate version may itself need a
    // refresh. Compare every rival and the target, whose inputs are stable.
    let texts: Vec<_> = texts
        .into_iter()
        .filter(|t| t.contains("she owns") || t.starts_with("rival"))
        .collect();
    assert_eq!(texts.len(), 130);
    assert_eq!(
        texts
            .iter()
            .filter(|s| s.contains("she owns"))
            .collect::<Vec<_>>(),
        [
            "[Session context: Barbara]\nshe owns a bakery",
            "she owns a bakery"
        ]
    );
    // Revision numbers necessarily differ. Compare every live record and
    // supersession link, including the 128 competitors.
    let mut heads = Vec::new();
    for key in ["D:0", "D:1", "D:3"]
        .map(String::from)
        .into_iter()
        .chain((0..128).map(|i| format!("R{i:03}")))
    {
        let row = db.get(&key)?.unwrap();
        heads.push((row.memory, row.supersedes));
    }
    let read = |db: &MemoryEngine, missing_page: bool| -> Result<_> {
        seen.lock().unwrap().clear();
        let p = db.retrieve_profiled("Sourdough", 1)?;
        assert_eq!(p.recomputed_vectors, 0);
        let calls = seen.lock().unwrap();
        let rows: Vec<_> = calls
            .iter()
            .flatten()
            .filter(|s| s.contains("she owns"))
            .collect();
        assert_eq!(rows.len(), usize::from(missing_page));
        assert!(rows.iter().all(|s| !s.contains("Barbara")));
        Ok((p.scoped_vectors, p.recall_lanes[0].vector[0].id.clone()))
    };
    let (scoped, winner) = read(&db, false)?;
    let control = db.retrieve_profiled_with_context(
        "Sourdough",
        Some(1),
        &QueryContext {
            as_of_ms: Some(1000),
            ..Default::default()
        },
    )?;
    assert_eq!(control.scoped_vectors, 1);
    assert_eq!(control.recall_lanes[0].vector[0].id, "D:3");

    db.compact_vectors()?;
    drop(db);
    let wal = tempdir()?;
    // Create the same model binding, then import only the original WAL.
    drop(open(wal.path())?);
    for entry in std::fs::read_dir(dir.path())? {
        let entry = entry?;
        if entry.path().extension().is_some_and(|ext| ext == "mhl") {
            std::fs::copy(entry.path(), wal.path().join(entry.file_name()))?;
        }
    }
    for path in [dir.path(), wal.path()] {
        assert_eq!(
            read(&open(path)?, path == wal.path())?,
            (scoped, winner.clone()),
            "{format:?} late={late} {cut:?}"
        );
    }
    Ok(Observation {
        texts,
        heads,
        scoped,
        winner,
    })
}

#[test]
fn unchanged_input_across_a_cut_preserves_ranking_and_encoding_work() -> Result<()> {
    for format in [VectorStorage::Fp32, VectorStorage::CompactSq8] {
        for late in [true, false] {
            let one = run(format, late, Cut::One)?;
            assert_eq!(one.scoped, 1);
            assert_eq!(one.winner, "D:3");
            for cut in [Cut::Manual, Cut::Reopen, Cut::Ingest] {
                let other = run(format, late, cut)?;
                assert_eq!(other, one, "{format:?} late={late} {cut:?}");
            }
        }
    }
    Ok(())
}
