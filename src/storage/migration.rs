//! Compatibility for primary stores that once accepted derived-view keys.
//! Renames apply only during export. A normal writer never follows an alias.
use crate::{
    DERIVED_KEY_PREFIX, Error, MemoryMeta, Mutation, Result, Store, validate_original_key,
};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::File,
    path::Path,
    sync::Arc,
};

/// Auxiliary WAL copied separately from original memories during reindexing.
pub const REQUESTS: &str = ".memoryh-mcp-requests-v1";
const KEY_MAP: &str = ".memoryh-key-map-v1.json";

/// Old-to-new keys retained so MCP can authenticate a receipt after reindexing.
#[derive(Debug, Default)]
pub struct ReservedKeyMap(BTreeMap<String, String>);

// Legacy reserved keys ignored explicit turns as well as turn-like spelling.
// Keep the coordinates for audit without enrolling them in a live session.
fn preserve_independence(meta: Option<&mut MemoryMeta>) {
    if let Some(fields) = meta
        && fields.turn_index.is_some()
    {
        fields.standalone = true;
    }
}

#[derive(Default)]
struct LiveTurns {
    by_key: HashMap<Arc<str>, Arc<str>>,
    by_turn: HashMap<Arc<str>, Arc<str>>,
}

impl LiveTurns {
    fn update(&mut self, revision: u64, key: &str, coordinate: Option<&str>) -> Result<()> {
        if let Some(previous) = self.by_key.remove(key) {
            self.by_turn.remove(&previous);
        }
        if let Some(view) = coordinate
            && crate::retrieval::context::turn(view).is_some()
        {
            if let Some(owner) = self.by_turn.get(view) {
                return Err(Error::Conflict(format!(
                    "duplicate session/turn coordinate at revision {revision} for keys {owner:?} and {key:?}"
                )));
            }
            let key: Arc<str> = key.into();
            let view: Arc<str> = view.into();
            self.by_key.insert(key.clone(), view.clone());
            self.by_turn.insert(view, key);
        }
        Ok(())
    }
}

impl ReservedKeyMap {
    pub fn load(directory: &Path) -> Result<Self> {
        let file = match File::open(directory.join(KEY_MAP)) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::default());
            }
            Err(error) => return Err(error.into()),
        };
        let keys: BTreeMap<String, String> = serde_json::from_reader(std::io::BufReader::new(file))
            .map_err(|e| Error::Corrupt(format!("invalid {KEY_MAP}: {e}")))?;
        let mut targets = BTreeSet::new();
        for (old, new) in &keys {
            if !old.starts_with(DERIVED_KEY_PREFIX)
                || validate_original_key(new).is_err()
                || !targets.insert(new)
            {
                return Err(Error::Corrupt(format!("invalid key mapping for {old:?}")));
            }
        }
        Ok(Self(keys))
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).map(String::as_str)
    }

    /// Validate the complete source history before loading models or creating
    /// a target. A retracted key still owns its name and its version history.
    pub fn plan(source: &Store, prefix: Option<&str>) -> Result<Self> {
        let mut map = Self::load(source.log.directory())?;
        let reserved = source.historical_keys(DERIVED_KEY_PREFIX)?;
        for (old, new) in &map.0 {
            if reserved.contains(old.as_str()) || source.history(new)?.is_empty() {
                return Err(Error::Corrupt(format!(
                    "ambiguous or missing migration for {old:?}"
                )));
            }
        }
        if reserved.is_empty() {
            // Earlier stores could contain two different spellings of the
            // same turn. Reindexing still replays those writes as new ones.
            map.check_coordinates(source)?;
            return Ok(map);
        }
        let Some(prefix) = prefix.filter(|p| !p.trim().is_empty()) else {
            let mut details = Vec::new();
            for key in reserved.iter().take(8) {
                if let Some(first) = source.history(key)?.first() {
                    details.push(format!("{key:?} at revision {}", first.revision));
                }
            }
            return Err(Error::Conflict(format!(
                "{} reserved derived-view key(s): {}. Reindex with --rename-reserved PREFIX using an unused prefix",
                reserved.len(),
                details.join(", ")
            )));
        };
        validate_original_key(prefix)?;
        for old in reserved {
            let mut target = format!("{prefix}{}", &old[DERIVED_KEY_PREFIX.len()..]);
            // Reserved keys never inferred a turn from their spelling. Preserve
            // that property so D:01, D:1 and D_c1 remain independent. Escape
            // an existing terminal '~' too, keeping the mapping one-to-one.
            if target.ends_with('~') || crate::retrieval::context::parse_turn(&target).is_some() {
                target.push('~');
            }
            validate_original_key(&target)?;
            if let Some(first) = source.history(&target)?.first() {
                return Err(Error::Conflict(format!(
                    "cannot rename {old:?} to {target:?}, already used at revision {}",
                    first.revision
                )));
            }
            map.0.insert(old.to_owned(), target);
        }
        map.check_coordinates(source)?;
        Ok(map)
    }

    // Validate the same sequence of active turns as replay. Do not retain
    // bodies, embeddings or historical versions while scanning the source.
    fn check_coordinates(&self, source: &Store) -> Result<()> {
        use super::format::{Operation, decode_batch};
        let mut live = LiveTurns::default();
        source.log.visit_committed(|payload| {
            let (revision, entries) = decode_batch(payload)?;
            for entry in entries {
                let key = entry.operation.key();
                let coordinate = match entry.operation {
                    Operation::Write { mut meta, .. } => {
                        let target = self.get(key);
                        if target.is_some() {
                            preserve_independence(meta.as_deref_mut());
                        }
                        Some(crate::metadata::index_key(
                            target.unwrap_or(key),
                            meta.as_deref(),
                        ))
                    }
                    Operation::Retract { .. } => None,
                };
                live.update(revision, key, coordinate.as_deref())?;
            }
            Ok(())
        })
    }

    /// Keep revisions, immutable IDs, CAS guards, metadata and batch boundaries.
    pub fn remap<'a>(&self, batch: &'a [Mutation]) -> Cow<'a, [Mutation]> {
        let mut result = Cow::Borrowed(batch);
        if !self.0.is_empty() {
            for (index, op) in batch.iter().enumerate() {
                if let Some(target) = self.0.get(op.key()) {
                    let key = match &mut result.to_mut()[index] {
                        Mutation::Put(m) | Mutation::Replace { memory: m, .. } => {
                            preserve_independence(m.meta.as_deref_mut());
                            &mut m.key
                        }
                        Mutation::Retract { key, .. } => key,
                    };
                    key.clone_from(target);
                }
            }
        }
        result
    }

    /// Write only into a new destination, never overwrite a previous mapping.
    pub fn save(&self, directory: &Path) -> Result<()> {
        if !self.0.is_empty() {
            let mut tmp = tempfile::Builder::new()
                .prefix(".memoryh-key-map-")
                .tempfile_in(directory)?;
            serde_json::to_writer_pretty(tmp.as_file_mut(), &self.0)
                .map_err(std::io::Error::other)?;
            tmp.as_file().sync_all()?;
            tmp.persist_noclobber(directory.join(KEY_MAP))
                .map_err(|e| e.error)?;
            File::open(directory)?.sync_all()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Memory, Options, VectorStorage, storage::format};

    fn memory(key: &str, id: &str) -> Memory {
        Memory {
            key: key.into(),
            id: id.into(),
            body: format!("body-{id}"),
            ..Default::default()
        }
    }

    #[test]
    fn preflight_includes_retired_keys_and_preserves_every_version() -> Result<()> {
        let from = tempfile::tempdir()?;
        let to = tempfile::tempdir()?;
        let old = "__derived__/saved";
        let mut source = Store::open(
            from.path(),
            Options {
                segment_bytes: 64,
                ..Default::default()
            },
        )?;
        // Encode actual legacy WAL records without the new public write guard.
        for batch in [
            vec![
                Mutation::Put(memory(old, "v1")),
                Mutation::Put(memory("taken/saved", "t1")),
            ],
            vec![Mutation::Replace {
                expected_id: "v1".into(),
                memory: memory(old, "v2"),
            }],
            vec![
                Mutation::Retract {
                    key: old.into(),
                    expected_id: "v2".into(),
                },
                Mutation::Retract {
                    key: "taken/saved".into(),
                    expected_id: "t1".into(),
                },
            ],
            vec![Mutation::Put(memory("__derived__/live", "live"))],
        ] {
            let mut payload = format::encode_entries(&batch, None, VectorStorage::Fp32)?;
            source.append_batch(&mut payload, true)?;
        }
        assert!(source.archive_retired_segments(0)? >= 1);
        drop(source);
        let source = Store::open(from.path(), Options::default())?;
        let error = ReservedKeyMap::plan(&source, None).unwrap_err().to_string();
        assert!(
            error.contains(r#""__derived__/saved" at revision 1"#),
            "{error}"
        );
        assert!(
            error.contains(r#""__derived__/live" at revision 4"#),
            "{error}"
        );
        for prefix in ["__derived__/", "taken/", " "] {
            assert!(ReservedKeyMap::plan(&source, Some(prefix)).is_err());
        }
        let keys = ReservedKeyMap::plan(&source, Some("legacy/"))?;
        let mut target = Store::open(to.path(), Options::default())?;
        source.visit_mutations(|revision, batch| {
            assert_eq!(target.apply(&keys.remap(batch))?, revision);
            Ok(())
        })?;
        keys.save(to.path())?;
        drop(target);
        let mut target = Store::open(to.path(), Options::default())?;
        let again = ReservedKeyMap::plan(&target, None)?;
        assert_eq!(again.get(old), Some("legacy/saved"));
        assert!(target.history(old)?.is_empty());
        assert_eq!(target.history("legacy/saved")?, source.history(old)?);
        assert_eq!(
            target.history("taken/saved")?,
            source.history("taken/saved")?
        );
        assert!(target.get("legacy/saved")?.is_none());
        assert_eq!(target.get("legacy/live")?.unwrap().memory.id, "live");
        let v2 = target.get_by_id("v2")?.unwrap();
        assert_eq!(v2.supersedes.as_deref(), Some("v1"));
        assert_eq!(v2.memory, memory("legacy/saved", "v2"));
        assert_eq!(target.revision(), 4);
        Ok(())
    }

    #[test]
    fn migration_keeps_turn_like_legacy_keys_independent() -> Result<()> {
        let from = tempfile::tempdir()?;
        let to = tempfile::tempdir()?;
        let mut source = Store::open(from.path(), Options::default())?;
        let mut target = Store::open(to.path(), Options::default())?;
        let originals: Vec<_> = ["D:1", "D:01", "D_c1", "D:1~", "D:1~~", "plain"]
            .into_iter()
            .map(|name| Mutation::Put(memory(&format!("{DERIVED_KEY_PREFIX}{name}"), name)))
            .collect();
        let mut frame = format::encode_entries(&originals, None, VectorStorage::Fp32)?;
        source.append_batch(&mut frame, true)?;
        let map = ReservedKeyMap::plan(&source, Some("legacy/"))?;
        let migrated = map.remap(&originals);
        assert_eq!(target.apply(&migrated)?, 1);
        for op in migrated.iter() {
            assert!(crate::retrieval::context::parse_turn(op.key()).is_none());
            assert!(target.get(op.key())?.is_some());
        }
        assert_eq!(map.get("__derived__/plain"), Some("legacy/plain"));
        Ok(())
    }

    #[test]
    fn named_migration_does_not_invent_coordinates_for_empty_sessions() -> Result<()> {
        let from = tempfile::tempdir()?;
        let mut source = Store::open(from.path(), Options::default())?;
        let originals: Vec<_> = ["1", "2", "01", "1~"]
            .into_iter()
            .map(|name| {
                Mutation::Put(
                    memory(&format!("{DERIVED_KEY_PREFIX}{name}"), name).with_metadata(
                        MemoryMeta {
                            namespace: Some("team".into()),
                            ..Default::default()
                        },
                    ),
                )
            })
            .collect();
        let mut frame = format::encode_entries(&originals, None, VectorStorage::Fp32)?;
        source.append_batch(&mut frame, true)?;
        for prefix in [":", "_c"] {
            let to = tempfile::tempdir()?;
            let map = ReservedKeyMap::plan(&source, Some(prefix))?;
            let mut target = Store::open(to.path(), Options::default())?;
            let batch = map.remap(&originals);
            target.apply_with_embeddings(&batch, &vec![Some(&[1., 0.][..]); batch.len()])?;
            target.compact_vectors()?;
            drop(target);
            let mut target = Store::open(to.path(), Options::default())?;
            for (name, suffix) in [("1", "1"), ("2", "2"), ("01", "01"), ("1~", "1~~")] {
                let key = format!("{prefix}{suffix}");
                assert_eq!(
                    map.get(&format!("{DERIVED_KEY_PREFIX}{name}")),
                    Some(key.as_str())
                );
                assert_eq!(target.get(&key)?.unwrap().memory.id, name);
                let view = target.index.retrieval.document_key(name).unwrap();
                assert!(crate::retrieval::context::parse_turn(view).is_none());
            }
        }
        Ok(())
    }

    #[test]
    fn explicitly_annotated_legacy_keys_preserve_coordinates_without_joining_a_session()
    -> Result<()> {
        let from = tempfile::tempdir()?;
        let to = tempfile::tempdir()?;
        let mut source = Store::open(from.path(), Options::default())?;
        let old = "__derived__/old";
        let make = |key: &str, id: &str, n, body: &str| {
            let mut item = memory(key, id).with_metadata(MemoryMeta {
                session_id: Some("meeting".into()),
                turn_index: Some(n),
                tags: vec!["public".into()],
                ..Default::default()
            });
            item.body = body.into();
            item
        };
        for ops in [
            vec![
                Mutation::Put(make("ordinary", "a", 7, "agenda")),
                Mutation::Put(make(old, "b", 7, "I visited Barbara")),
            ],
            vec![
                Mutation::Put(make("__derived__/other", "c", 7, "I visited Cynthia")),
                Mutation::Put(make("next", "d", 8, "she owns a bakery")),
            ],
            vec![Mutation::Replace {
                expected_id: "b".into(),
                memory: make(old, "e", 7, "I visited Alice"),
            }],
            vec![Mutation::Retract {
                key: old.into(),
                expected_id: "e".into(),
            }],
        ] {
            let mut payload = format::encode_entries(&ops, None, VectorStorage::Fp32)?;
            source.append_batch(&mut payload, true)?;
        }
        let map = ReservedKeyMap::plan(&source, Some("legacy/"))?;
        let mut target = Store::open(to.path(), Options::default())?;
        source.visit_mutations(|revision, batch| {
            let vectors = batch
                .iter()
                .map(|op| (!matches!(op, Mutation::Retract { .. })).then_some([1., 0.].as_slice()))
                .collect::<Vec<_>>();
            assert_eq!(
                target.apply_with_embeddings(&map.remap(batch), &vectors)?,
                revision
            );
            Ok(())
        })?;
        map.save(to.path())?;
        assert_eq!(target.compact_vectors()?.compacted_vectors, 5);
        drop(target);
        let mut target = Store::open(to.path(), Options::default())?;
        for id in ["b", "c", "e"] {
            let row = target.get_by_id(id)?.unwrap();
            let meta = row.memory.meta.unwrap();
            assert_eq!(
                (meta.session_id.as_deref(), meta.turn_index),
                (Some("meeting"), Some(7))
            );
            assert_eq!(meta.tags, ["public"]);
            assert!(meta.standalone);
        }
        assert_eq!(target.index.retrieval.lexical("Cynthia", 10)?, ["c"]);
        assert_eq!(target.history("legacy/old")?, source.history(old)?);
        assert_eq!(
            ReservedKeyMap::plan(&target, None)?.get(old),
            Some("legacy/old")
        );
        Ok(())
    }

    #[test]
    fn preflight_counts_only_overlapping_turn_lifetimes() -> Result<()> {
        let mut live = LiveTurns::default();
        live.update(1, "a", Some("D:7"))?;
        live.update(2, "a", Some("D:8"))?;
        live.update(2, "b", Some("D:7"))?;
        live.update(3, "a", None)?;
        live.update(4, "c", Some("D:8"))?;
        let error = live.update(5, "next", Some("D:7")).unwrap_err().to_string();
        assert!(error.contains("revision 5") && error.contains(r#""b" and "next""#));
        Ok(())
    }

    #[test]
    fn invalid_or_ambiguous_mappings_fail_closed() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for raw in [
            "{}?",
            r#"{"ordinary":"new"}"#,
            r#"{"__derived__/old":"__derived__/new"}"#,
            r#"{"__derived__/a":"same","__derived__/b":"same"}"#,
        ] {
            std::fs::write(dir.path().join(KEY_MAP), raw)?;
            assert!(matches!(
                ReservedKeyMap::load(dir.path()),
                Err(Error::Corrupt(_))
            ));
        }
        Ok(())
    }

    #[test]
    fn save_publishes_atomically_without_overwriting_or_leaking_tempfiles() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut first = ReservedKeyMap::default();
        first.0.insert("__derived__/a".into(), "legacy/a".into());
        first.save(dir.path())?;

        let mut second = ReservedKeyMap::default();
        second.0.insert("__derived__/b".into(), "legacy/b".into());
        let err = second.save(dir.path()).unwrap_err();
        assert!(matches!(
            err,
            Error::Io(ref io) if io.kind() == std::io::ErrorKind::AlreadyExists
        ));

        let loaded = ReservedKeyMap::load(dir.path())?;
        assert_eq!(loaded.get("__derived__/a"), Some("legacy/a"));
        assert_eq!(loaded.get("__derived__/b"), None);

        let entries: Vec<_> = std::fs::read_dir(dir.path())?
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec![KEY_MAP.to_owned()]);
        Ok(())
    }
}
