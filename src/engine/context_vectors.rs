//! Exact replacements for WAL vectors whose session input has changed.
//!
//! The index owns an immutable slot per (version, rendered input). The
//! durable copy is a disposable cache, never a new version or a WAL edit.
//! Only natural session inputs have slots. Additional tag/time variations
//! use the query LRU and never replace the unfiltered result.
use super::{DenseEncoder, MemoryEngine, WritingSessions};
use crate::{Result, SharedStore, retrieval::RetrievalIndex};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

const PAGE: u64 = 128;
const MAGIC: &[u8; 8] = b"MHCTX001";
type Key = [u8; 32];
type Page = BTreeMap<u64, (Key, Arc<Vec<f32>>)>;

pub(super) struct ContextVectors {
    directory: PathBuf,
    dimension: usize,
    // Serializes page merges only. Never hold a storage lock or this mutex
    // while calling an embedder, including host and remote callbacks.
    publish: Mutex<()>,
}

impl ContextVectors {
    pub fn new(path: &std::path::Path, dimension: usize) -> Self {
        Self {
            directory: path.join(".memoryh-context"),
            dimension,
            publish: Mutex::new(()),
        }
    }

    fn path(&self, page: u64) -> PathBuf {
        self.directory.join(format!("{page:016x}.mhv"))
    }

    // Fixed-width records bound allocations even for a truncated or damaged
    // file. The digest includes the full input, not a row number or revision.
    fn read(&self, page: u64) -> Option<Page> {
        let row = 1 + 32 + 4 * self.dimension;
        let mut bytes = Vec::new();
        std::fs::File::open(self.path(page))
            .ok()?
            .take((MAGIC.len() + 8 + row * PAGE as usize + 4 + 1) as u64)
            .read_to_end(&mut bytes)
            .ok()?;
        let (body, crc) = bytes.split_at_checked(bytes.len().checked_sub(4)?)?;
        if crc32fast::hash(body).to_le_bytes() != crc {
            return None;
        }
        let (dim, data) = body.strip_prefix(MAGIC)?.split_at_checked(8)?;
        if dim != (self.dimension as u64).to_le_bytes() || data.len() % row != 0 {
            return None;
        }
        let mut values = Page::new();
        for entry in data.chunks_exact(row) {
            let at = u64::from(entry[0]);
            let key = entry[1..33].try_into().ok()?;
            let vector: Vec<_> = crate::embedding_values(&entry[33..]).collect();
            let norm = vector.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
            if at >= PAGE
                || !(0.999..=1.001).contains(&norm)
                || values
                    .insert(page * PAGE + at, (key, Arc::new(vector)))
                    .is_some()
            {
                return None;
            }
        }
        Some(values)
    }

    fn write(&self, page: u64, values: &Page) -> std::io::Result<()> {
        let path = self.path(page);
        if values.is_empty() {
            return match std::fs::remove_file(path) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                result => result,
            };
        }
        std::fs::create_dir_all(&self.directory)?;
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(&(self.dimension as u64).to_le_bytes());
        for (&n, (key, vector)) in values {
            bytes.push((n % PAGE) as u8);
            bytes.extend_from_slice(key);
            for v in vector.iter() {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        bytes.extend_from_slice(&crc32fast::hash(&bytes).to_le_bytes());
        let mut file = tempfile::NamedTempFile::new_in(&self.directory)?;
        file.write_all(&bytes)?;
        file.as_file().sync_data()?;
        file.persist(path).map_err(|e| e.error)?;
        Ok(())
    }

    fn merge(&self, source: &SharedStore, raw: &RetrievalIndex, page: u64, updates: Page) {
        let _guard = self.publish.lock().unwrap();
        let Ok(current) = source.retrieval_snapshot() else {
            return;
        };
        let mut values = self.read(page).unwrap_or_default();
        let count = values.len();
        values.retain(|n, _| current.changes.contains_key(n));
        let mut dirty = count != values.len();
        for (n, item) in updates {
            if current.changes.get(&n) == raw.changes.get(&n) {
                dirty = true;
                values.insert(n, item);
            }
        }
        // An unwritable cache must not invalidate an already committed write
        // or a correct in-memory result. A cold read can always regenerate it.
        if dirty && self.write(page, &values).is_err() {
            eprintln!(
                "MemoryH could not persist a context vector page; it will be rebuilt on demand"
            );
        }
    }

    pub fn fill(
        &self,
        source: &SharedStore,
        raw: &RetrievalIndex,
        encoder: &DenseEncoder,
        numbers: &[u64],
    ) -> Result<()> {
        // A commit can span multiple inference batches. Keep just a digest
        // and a shared reference per distinct input across those batches.
        let mut previous = (numbers.len() > PAGE as usize).then(HashMap::new);
        for batch in numbers.chunks(PAGE as usize) {
            self.fill_batch(source, raw, encoder, batch, previous.as_mut())?;
        }
        Ok(())
    }

    fn fill_batch(
        &self,
        source: &SharedStore,
        raw: &RetrievalIndex,
        encoder: &DenseEncoder,
        numbers: &[u64],
        mut previous: Option<&mut HashMap<Key, Arc<Vec<f32>>>>,
    ) -> Result<()> {
        let mut missing: Vec<_> = numbers
            .iter()
            .copied()
            .filter(|n| raw.changes[n].vector.get().is_none())
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        missing.sort_unstable();
        let ids = missing
            .iter()
            .map(|&n| raw.changed_id(n).to_owned())
            .collect::<Vec<_>>();
        let records = source.recalled_records(&ids)?;
        let mut texts = Vec::new();
        let mut requests = Vec::new();
        let mut updates = BTreeMap::<u64, Page>::new();
        let mut page = Page::new();
        let mut page_number = None;
        for (&n, record) in missing.iter().zip(&records) {
            let text = raw
                .context
                .sessions
                .format_envelope(&record.memory, |body| encoder.index_body(body))?;
            let mut hash = Sha256::new();
            for part in [encoder.marker(), text.as_ref()] {
                hash.update((part.len() as u64).to_le_bytes());
                hash.update(part.as_bytes());
            }
            let input: Key = hash.finalize().into();
            let key: Key = Sha256::new()
                .chain_update(input)
                .chain_update(record.memory.id.as_bytes())
                .finalize()
                .into();
            if page_number != Some(n / PAGE) {
                page = self.read(n / PAGE).unwrap_or_default();
                page_number = Some(n / PAGE);
            }
            if let Some((stored, value)) = page.get(&n)
                && *stored == key
            {
                raw.changes[&n].vector.get_or_init(|| value.clone());
            } else if let Some(value) = previous.as_ref().and_then(|seen| seen.get(&input)) {
                let value = raw.changes[&n].vector.get_or_init(|| value.clone());
                updates
                    .entry(n / PAGE)
                    .or_default()
                    .insert(n, (key, value.clone()));
            } else {
                texts.push(text);
                requests.push((n, key, input));
            }
        }
        if !texts.is_empty() {
            let vectors = crate::inference::normalized_inputs(texts.into_iter(), |inputs| {
                encoder.embed(inputs)
            })?;
            for ((n, key, input), vector) in requests.into_iter().zip(vectors) {
                let value = raw.changes[&n].vector.get_or_init(|| vector);
                if let Some(seen) = previous.as_mut() {
                    seen.insert(input, value.clone());
                }
                updates
                    .entry(n / PAGE)
                    .or_default()
                    .insert(n, (key, value.clone()));
            }
        }
        for (page, values) in updates {
            self.merge(source, raw, page, values);
        }
        Ok(())
    }
}

impl MemoryEngine {
    // Drop intermediate windows. Only changes visible in the committed
    // snapshot are materialized. An ingest that committed a prefix on error
    // still benefits from the same refresh.
    pub(super) fn refresh_changes(
        &self,
        before: &RetrievalIndex,
        reservation: &WritingSessions<'_>,
    ) {
        use im::ordmap::DiffItem;
        let Ok(after) = self.store.retrieval_snapshot() else {
            return;
        };
        if after.changes.is_empty() && before.changes.is_empty() {
            return;
        }
        // Snapshots bracket the write, but can include concurrent commits
        // in other sessions. Their owners handle those refreshes, even if
        // the group commit published all of us at the same time.
        let owns = |index: &RetrievalIndex, n: u64| {
            let key = index.document_key(index.changed_id(n)).expect("live input");
            // Pre-upgrade independent rows have no session. They can be
            // retired here but never acquire a new contextual input.
            crate::retrieval::context::turn(key)
                .is_none_or(|(prefix, _, _)| reservation.prefixes.contains(prefix))
        };
        let mut dirty = Vec::new();
        let mut removed = BTreeSet::new();
        for change in before.changes.diff(&after.changes) {
            match change {
                DiffItem::Add(n, _) | DiffItem::Update { new: (n, _), .. } if owns(&after, *n) => {
                    dirty.push(*n)
                }
                DiffItem::Remove(n, _) if owns(before, *n) => {
                    removed.insert(n / PAGE);
                }
                _ => {}
            }
        }
        for page in removed {
            self.context_vectors
                .merge(&self.store, &after, page, Page::new());
        }
        if self
            .context_vectors
            .fill(&self.store, &after, &self.models.encoder, &dirty)
            .is_err()
        {
            // Publication already succeeded. Returning an ambiguous write
            // failure could prompt a duplicate. Strict reads retry and
            // propagate the model error instead of using a stale score.
            eprintln!("MemoryH deferred a context refresh until retrieval");
        }
    }
}
