use memoryh::engine::{EngineModels, MemoryEngine};
use memoryh::migration::{REQUESTS, ReservedKeyMap};
use memoryh::{Error, Mutation, Options, Store};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

fn existing_store(path: &Path) -> memoryh::Result<Store> {
    let first = "0000000000000001.mhl";
    if !path.join(first).is_file() && !path.join(".memoryh-archive").join(first).is_file() {
        return Err(Error::Corrupt(format!(
            "expected an existing store at {}",
            path.display()
        )));
    }
    Store::open(path, Options::default())
}

fn replay(
    source: &Store,
    mut apply: impl FnMut(&[Mutation]) -> memoryh::Result<u64>,
) -> memoryh::Result<()> {
    source.visit_mutations(|revision, mutations| {
        if apply(mutations)? != revision {
            return Err(Error::Corrupt("imported revision diverged".into()));
        }
        Ok(())
    })
}

// MCP reservations reference immutable IDs preserved by the primary replay.
// Validate the auxiliary WAL independently in preflight and leave its rows unembedded.
fn open_requests(source: &Path) -> memoryh::Result<Option<Store>> {
    let path = source.join(REQUESTS);
    if !path.try_exists()? {
        return Ok(None);
    }
    let requests = existing_store(&path)?;
    requests.visit_mutations(|_, _| Ok(()))?;
    Ok(Some(requests))
}

fn copy_requests(requests: Option<&Store>, destination: &Path) -> memoryh::Result<()> {
    if let Some(requests) = requests {
        let mut copy = Store::open(destination.join(REQUESTS), Options::default())?;
        replay(requests, |batch| copy.apply(batch))?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<PathBuf> = env::args_os().skip(1).map(PathBuf::from).collect();
    const USAGE: &str = "usage: reindex SOURCE_STORE OUTPUT_PARENT MODEL_DIR RERANKER_DIR ONNXRUNTIME_LIBRARY [--rename-reserved PREFIX]";
    let [source, parent, model, reranker, runtime, extra @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let prefix = match extra {
        [] => None,
        [flag, prefix] if flag.as_os_str() == "--rename-reserved" => Some(
            prefix
                .to_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or(USAGE)?,
        ),
        _ => return Err(USAGE.into()),
    };
    let originals = existing_store(source)?;
    let requests = open_requests(source)?;
    let keys = ReservedKeyMap::plan(&originals, prefix)?;
    let directory = tempfile::Builder::new()
        .prefix("memoryh-reindex-")
        .tempdir_in(parent)?;
    let models = EngineModels::load(model, reranker, runtime, 2)?;
    let destination = MemoryEngine::open(directory.path(), Options::default(), models)?;
    replay(&originals, |batch| destination.apply(&keys.remap(batch)))?;
    drop(destination);
    copy_requests(requests.as_ref(), directory.path())?;
    keys.save(directory.path())?;
    fs::File::open(parent)?.sync_all()?;
    println!("{}", directory.keep().display());
    Ok(())
}

#[test]
fn archived_originals_and_request_history_survive_reindex() -> memoryh::Result<()> {
    let from = tempfile::tempdir()?;
    let to = tempfile::tempdir()?;
    let mut store = Store::open(
        from.path(),
        Options {
            segment_bytes: 64,
            ..Default::default()
        },
    )?;
    let record = |id: &str| memoryh::Memory {
        key: "fact".into(),
        id: id.into(),
        body: id.into(),
        ..Default::default()
    };
    store.apply(&[Mutation::Put(record("v1"))])?;
    store.apply(&[Mutation::Replace {
        expected_id: "v1".into(),
        memory: record("v2"),
    }])?;
    assert_eq!(store.archive_retired_segments(0)?, 1);
    drop(store);
    let source = existing_store(from.path())?;
    let mut target = Store::open(to.path(), Options::default())?;
    replay(&source, |batch| target.apply(batch))?;
    assert_eq!(source.history("fact")?, target.history("fact")?);
    let absent = open_requests(from.path())?;
    assert!(absent.is_none());
    copy_requests(absent.as_ref(), to.path())?;
    assert!(!to.path().join(REQUESTS).exists());
    // A stray or incomplete request directory fails during preflight.
    fs::create_dir(from.path().join(REQUESTS))?;
    assert!(matches!(open_requests(from.path()), Err(Error::Corrupt(_))));
    fs::remove_dir(from.path().join(REQUESTS))?;
    let mut requests = Store::open(from.path().join(REQUESTS), Options::default())?;
    requests.apply(&[Mutation::Put(memoryh::Memory {
        id: "request".into(),
        key: "request".into(),
        source: "v1".into(),
        ..Default::default()
    })])?;
    drop(requests);
    let opened = open_requests(from.path())?;
    copy_requests(opened.as_ref(), to.path())?;
    let mut new_requests = existing_store(&to.path().join(REQUESTS))?;
    assert_eq!(new_requests.get("request")?.unwrap().memory.source, "v1");
    assert_eq!(target.revision(), 2);
    Ok(())
}
