//! Opportunistic group commit. The first waiting caller writes on behalf of
//! its peers. A lone caller never waits for a timer or a background thread.
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, RwLock, mpsc};

use super::format::encode_batch_with_storage;
use super::{CompactionOptions, CompactionStats, Locations, RecordReader, Store};
use crate::{Error, Mutation, Query, Record, Result, SearchMethod, SearchOptions, VectorStorage};

const MAX_REQUESTS: usize = 64;
const TARGET_GROUP_BYTES: usize = 1024 * 1024;

/// Cloneable handle to a single open directory. Concurrent requests retain independent
/// revisions and acknowledge only after synchronization and publication.
#[derive(Clone)]
pub struct SharedStore {
    inner: Arc<Shared>,
}

struct Shared {
    store: Mutex<Store>,
    queue: Mutex<Queue>,
    // Lock order: writer (when needed), layout, committed. Ordinary commits
    // never take the layout lock, so record I/O cannot stall group publication.
    layout: RwLock<()>,
    committed: RwLock<Option<Committed>>,
    reader: Arc<RecordReader>,
    vector_storage: VectorStorage,
}

struct Committed {
    revision: u64,
    #[cfg(feature = "engine")]
    journal: super::journal::Journal,
    heads: super::Heads,
    #[cfg(feature = "engine")]
    query_heads: super::Heads,
    retrieval: Arc<crate::retrieval::RetrievalIndex>,
    locations: Locations,
}

impl Committed {
    fn from_store(store: &Store) -> Option<Self> {
        (!store.recovery_required).then(|| Self {
            revision: store.revision(),
            #[cfg(feature = "engine")]
            journal: store.journal(),
            heads: store.index.heads.clone(),
            #[cfg(feature = "engine")]
            query_heads: store
                .index
                .query_heads
                .as_ref()
                .unwrap_or(&store.index.heads)
                .clone(),
            retrieval: store.index.retrieval.clone(),
            locations: store.index.by_id.clone(),
        })
    }
}

#[derive(Default)]
struct Queue {
    writing: bool,
    pending: VecDeque<Request>,
}

/// A normal CAS watches only target keys. A new remember also depends on
/// cross-key results and must recheck them if the snapshot changed in flight.
#[derive(Default, Clone, Copy)]
pub(crate) struct WriteGuard {
    pub since: Option<u64>,
    pub checked_revision: Option<u64>,
}

struct Request {
    prepared: Vec<Option<crate::retrieval::PreparedText>>,
    payload: Vec<u8>,
    guard: WriteGuard,
    reply: mpsc::Sender<Reply>,
}

enum Reply {
    Lead,
    Done(Result<u64>),
}

impl SharedStore {
    pub(crate) fn new(store: Store) -> Self {
        let vector_storage = store.vector_storage;
        Self {
            inner: Arc::new(Shared {
                layout: RwLock::new(()),
                committed: RwLock::new(Committed::from_store(&store)),
                reader: store.reader.clone(),
                store: Mutex::new(store),
                queue: Mutex::default(),
                vector_storage,
            }),
        }
    }

    pub fn vector_storage(&self) -> VectorStorage {
        self.inner.vector_storage
    }

    pub fn compact_sealed_vectors(&self, keep_recent_fp32: usize) -> Result<CompactionStats> {
        self.compact_vectors_with(CompactionOptions::sealed(keep_recent_fp32))
    }

    pub fn compact_vectors(&self) -> Result<CompactionStats> {
        self.compact_vectors_with(CompactionOptions::ALL)
    }

    pub fn compact_vectors_with(&self, options: CompactionOptions) -> Result<CompactionStats> {
        let mut store = self.inner.store.lock().unwrap();
        self.publish_pending(&mut store)?;
        // Rotation and staging leave every published offset valid. Drain
        // in-flight reads only if and when a segment is about to be replaced.
        let mut layout = None;
        let result = store.compact(options, || {
            layout = Some(self.inner.layout.write().unwrap());
        });
        // Rotation can move the journal end even when no FP32 row changed.
        // On an interrupted rewrite, withdraw the old locations before unlocking.
        *self.inner.committed.write().unwrap() = Committed::from_store(&store);
        drop(layout);
        result
    }

    pub(crate) fn pin_layout(&self) -> Layout<'_> {
        Layout {
            _guard: self.inner.layout.read().unwrap(),
            shared: &self.inner,
        }
    }

    pub fn apply(&self, mutations: &[Mutation]) -> Result<u64> {
        self.submit(mutations, None)
    }

    /// In addition to ordinary version checks, reject a batch if any of
    /// its keys changed after the supplied snapshot, including retractions.
    pub fn apply_if_unchanged(&self, mutations: &[Mutation], since: u64) -> Result<u64> {
        self.submit_prepared(
            mutations,
            None,
            Vec::new(),
            WriteGuard {
                since: Some(since),
                ..Default::default()
            },
        )
    }

    pub fn apply_with_embeddings(
        &self,
        mutations: &[Mutation],
        embeddings: &[Option<&[f32]>],
    ) -> Result<u64> {
        self.submit(mutations, Some(embeddings))
    }

    fn submit(&self, mutations: &[Mutation], embeddings: Option<&[Option<&[f32]>]>) -> Result<u64> {
        self.submit_prepared(mutations, embeddings, Vec::new(), WriteGuard::default())
    }

    pub(crate) fn submit_prepared(
        &self,
        mutations: &[Mutation],
        embeddings: Option<&[Option<&[f32]>]>,
        prepared: Vec<Option<crate::retrieval::PreparedText>>,
        guard: WriteGuard,
    ) -> Result<u64> {
        // The commit leader assigns the revision in FIFO order.
        let payload = encode_batch_with_storage(mutations, embeddings, self.inner.vector_storage)?;
        if mutations.is_empty() {
            return self.read(|store| {
                if let Some(since) = guard.since
                    && since > store.revision()
                {
                    return Err(Error::Conflict(
                        "write snapshot is ahead of this store".into(),
                    ));
                }
                Ok(store.revision())
            });
        }
        let prepared = if prepared.is_empty() {
            crate::retrieval::PreparedText::batch(mutations)
        } else {
            prepared
        };
        let (reply, receiver) = mpsc::channel();
        let lead = {
            let mut queue = self.inner.queue.lock().unwrap();
            queue.pending.push_back(Request {
                payload,
                guard,
                reply,
                prepared,
            });
            let lead = !queue.writing;
            queue.writing = true;
            lead
        };
        if lead {
            self.write_group();
        }
        loop {
            match receiver.recv().map_err(|_| Error::RecoveryRequired)? {
                Reply::Lead => self.write_group(),
                Reply::Done(result) => return result,
            }
        }
    }

    #[cfg(feature = "engine")]
    pub(crate) fn import_frames(
        &self,
        mut frames: impl Iterator<Item = Result<(Vec<u8>, Vec<Option<crate::retrieval::PreparedText>>)>>,
        notify: impl FnOnce(),
    ) -> Result<u64> {
        // Appends overlap the next encode. Another writer may sync and publish this
        // prefix while the encoder is busy. Only committed snapshots serve reads.
        let mut last = None;
        let result = frames.try_for_each(|frame| {
            let (mut bytes, mut text) = frame?;
            let mut store = self.inner.store.lock().unwrap();
            let result = store.append_prepared(&mut bytes, false, &mut text.iter_mut(), None);
            if store.recovery_required {
                *self.inner.committed.write().unwrap() = None;
            }
            last = Some(result?);
            Ok(())
        });
        let mut store = self.inner.store.lock().unwrap();
        self.publish_pending(&mut store)?;
        let revision = last.unwrap_or_else(|| store.revision());
        drop(store);
        if last.is_some() {
            notify();
        }
        result.map(|()| revision)
    }

    fn publish_pending(&self, store: &mut Store) -> Result<()> {
        store.ensure_available()?;
        let published = self
            .inner
            .committed
            .read()
            .unwrap()
            .as_ref()
            .map(|c| c.revision);
        if published != Some(store.revision()) {
            if let Err(e) = store.log.sync_pending() {
                store.recovery_required = true;
                *self.inner.committed.write().unwrap() = None;
                return Err(e);
            }
            *self.inner.committed.write().unwrap() = Committed::from_store(store);
        }
        Ok(())
    }

    fn write_group(&self) {
        let group = {
            let mut queue = self.inner.queue.lock().unwrap();
            let mut group = Vec::new();
            let mut bytes = 0;
            while let Some(request) = queue.pending.front() {
                if !group.is_empty()
                    && (group.len() == MAX_REQUESTS
                        || bytes + request.payload.len() > TARGET_GROUP_BYTES)
                {
                    break;
                }
                bytes += request.payload.len();
                group.push(queue.pending.pop_front().unwrap());
            }
            group
        };
        let mut store = self.inner.store.lock().unwrap();
        commit_group(&mut store, group, |store| {
            *self.inner.committed.write().unwrap() = Committed::from_store(store);
        });
        drop(store);

        let mut queue = self.inner.queue.lock().unwrap();
        if let Some(next) = queue.pending.front() {
            next.reply.send(Reply::Lead).expect("waiting commit leader");
        } else {
            queue.writing = false;
        }
    }

    fn read<T>(&self, read: impl FnOnce(&mut Store) -> Result<T>) -> Result<T> {
        let mut store = self.inner.store.lock().unwrap();
        self.publish_pending(&mut store)?;
        read(&mut store)
    }

    pub fn get(&self, key: &str) -> Result<Option<Record>> {
        self.get_with_revision(key).map(|(_, record)| record)
    }

    /// Return the snapshot revision and the head at that revision together.
    /// An absent head can be guarded with `apply_if_unchanged` as well.
    pub fn get_with_revision(&self, key: &str) -> Result<(u64, Option<Record>)> {
        self.pin_layout().get_with_revision(key)
    }

    pub fn get_by_id(&self, id: &str) -> Result<Option<Record>> {
        self.pin_layout().get_by_id(id)
    }

    /// Active records ordered by logical key, strictly after `after`, and whether
    /// more matched. Each page uses one snapshot.
    pub fn list(
        &self,
        filter: &crate::MemoryFilter,
        after: &str,
        limit: usize,
    ) -> Result<(Vec<Record>, bool)> {
        if limit == 0 {
            return Err(Error::InvalidQuery("page size must be positive".into()));
        }
        let (heads, retrieval) = {
            let guard = self.inner.committed.read().unwrap();
            let snapshot = guard.as_ref().ok_or(Error::RecoveryRequired)?;
            (snapshot.heads.clone(), snapshot.retrieval.clone())
        };
        // Retrieval keys encode namespace and session coordinates. Use the
        // original keys for paging and the live index for visibility and scope.
        if after.is_empty()
            && let Some(ids) = retrieval.small_listing(filter, limit)
        {
            let mut rows = self.recalled_records(&ids)?;
            rows.sort_unstable_by(|a, b| a.memory.key.cmp(&b.memory.key));
            return Ok((rows, false));
        }
        if !retrieval.has_matches(filter) {
            return Ok((Vec::new(), false));
        }
        let mut visible = heads
            .candidates_after(after)
            .filter_map(|(_, id)| retrieval.matches_filter(id, filter).then_some(id));
        let ids: Vec<_> = visible.by_ref().take(limit).map(str::to_owned).collect();
        let more = visible.next().is_some();
        Ok((self.recalled_records(&ids)?, more))
    }

    pub fn retrieve(
        &self,
        queries: &[Query<'_>],
        options: &SearchOptions,
        method: SearchMethod,
    ) -> Result<Vec<Record>> {
        self.retrieve_filtered(queries, options, method, &Default::default())
    }

    pub fn retrieve_filtered(
        &self,
        queries: &[Query<'_>],
        options: &SearchOptions,
        method: SearchMethod,
        filter: &crate::MemoryFilter,
    ) -> Result<Vec<Record>> {
        self.retrieve_with_tagged_context(queries, options, method, filter, Default::default())
            .map(|(records, _)| records)
    }

    /// Return ranked matches and the newest active records for each (tag, limit)
    /// from the same committed index. Both sets obey the full filter. The
    /// second set omits IDs already ranked or selected for an earlier tag.
    pub fn retrieve_with_tagged_context(
        &self,
        queries: &[Query<'_>],
        options: &SearchOptions,
        method: SearchMethod,
        filter: &crate::MemoryFilter,
        context: crate::TaggedContext<'_>,
    ) -> Result<(Vec<Record>, Vec<Record>)> {
        let mut snapshot = self.retrieval_snapshot()?;
        if let Some(tag) = context.exclude_tag {
            crate::retrieval::RetrievalIndex::exclude_tag(&mut snapshot, tag);
        }
        let mut ids = snapshot.retrieve_ids(queries, options, method, filter)?;
        let ranked = ids.len();
        let extra = snapshot.recent_tagged(filter, context.recent, ids.iter().map(String::as_str));
        drop(snapshot);
        if extra.is_empty() {
            return Ok((self.recalled_records(&ids)?, Vec::new()));
        }
        ids.extend(extra);
        let mut records = self.recalled_records(&ids)?;
        let context = records.split_off(ranked);
        Ok((records, context))
    }

    pub(crate) fn retrieval_snapshot(&self) -> Result<Arc<crate::retrieval::RetrievalIndex>> {
        self.inner
            .committed
            .read()
            .unwrap()
            .as_ref()
            .map(|snap| snap.retrieval.clone())
            .ok_or(Error::RecoveryRequired)
    }

    #[cfg(all(feature = "engine", test))]
    pub(crate) fn retrieval_with_heads(
        &self,
    ) -> Result<(
        Arc<crate::retrieval::RetrievalIndex>,
        super::Heads,
        crate::RevisionCursor,
    )> {
        let (index, query, _, cursor) = self.retrieval_directories()?;
        Ok((index, query, cursor))
    }

    #[cfg(feature = "engine")]
    pub(crate) fn retrieval_directories(
        &self,
    ) -> Result<(
        Arc<crate::retrieval::RetrievalIndex>,
        super::Heads,
        super::Heads,
        crate::RevisionCursor,
    )> {
        let guard = self.inner.committed.read().unwrap();
        let snapshot = guard.as_ref().ok_or(Error::RecoveryRequired)?;
        Ok((
            snapshot.retrieval.clone(),
            snapshot.query_heads.clone(),
            snapshot.heads.clone(),
            snapshot.journal.end,
        ))
    }

    #[cfg(feature = "engine")]
    pub(crate) fn journal_snapshot(
        &self,
    ) -> Result<(
        Arc<crate::retrieval::RetrievalIndex>,
        super::Heads,
        super::journal::Journal,
    )> {
        let guard = self.inner.committed.read().unwrap();
        let snapshot = guard.as_ref().ok_or(Error::RecoveryRequired)?;
        Ok((
            snapshot.retrieval.clone(),
            snapshot.query_heads.clone(),
            snapshot.journal.clone(),
        ))
    }

    #[cfg(feature = "engine")]
    pub(crate) fn journal_end(&self) -> Result<crate::RevisionCursor> {
        self.inner
            .committed
            .read()
            .unwrap()
            .as_ref()
            .map(|s| s.journal.end)
            .ok_or(Error::RecoveryRequired)
    }

    pub(crate) fn recalled_records(&self, ids: &[String]) -> Result<Vec<Record>> {
        self.pin_layout().recalled_records(ids)
    }

    #[cfg(feature = "engine")]
    pub(crate) fn directory(&self) -> Result<std::path::PathBuf> {
        self.read(|store| Ok(store.log.directory().to_owned()))
    }

    pub fn revision(&self) -> Result<u64> {
        self.read(|store| Ok(store.revision()))
    }

    pub fn archive_retired_segments(&self, keep_recent: u64) -> Result<u64> {
        let mut store = self.inner.store.lock().unwrap();
        self.publish_pending(&mut store)?;
        store.archive_retired_segments(keep_recent)
    }

    pub fn get_at(&self, key: &str, revision: u64) -> Result<Option<Record>> {
        self.read(|store| store.get_at(key, revision))
    }
    pub fn history(&self, key: &str) -> Result<Vec<crate::Version>> {
        self.history_with_revision(key)
            .map(|(_, versions)| versions)
    }

    /// Read the directory revision and key history at one commit boundary.
    pub fn history_with_revision(&self, key: &str) -> Result<(u64, Vec<crate::Version>)> {
        self.read(|store| Ok((store.revision(), store.history(key)?.to_vec())))
    }

    pub fn data_syncs(&self) -> Result<u64> {
        self.read(|store| Ok(store.data_syncs()))
    }
}

/// Keep the physical segment layout fixed from location lookup through I/O.
/// Do not take the writer lock or recursively pin the layout under this guard.
pub(crate) struct Layout<'a> {
    _guard: std::sync::RwLockReadGuard<'a, ()>,
    shared: &'a Shared,
}

impl Layout<'_> {
    fn get_with_revision(&self, key: &str) -> Result<(u64, Option<Record>)> {
        let (revision, heads, locations) = {
            let committed = self.shared.committed.read().unwrap();
            let snapshot = committed.as_ref().ok_or(Error::RecoveryRequired)?;
            (
                snapshot.revision,
                snapshot.heads.clone(),
                snapshot.locations.clone(),
            )
        };
        let record = heads
            .get(key)
            .map(|id| self.shared.reader.load_known(id, &locations))
            .transpose()?;
        Ok((revision, record))
    }

    pub(crate) fn get_by_id(&self, id: &str) -> Result<Option<Record>> {
        let locations = self
            .shared
            .committed
            .read()
            .unwrap()
            .as_ref()
            .ok_or(Error::RecoveryRequired)?
            .locations
            .clone();
        locations
            .get(id)
            .map(|at| self.shared.reader.load(id, at))
            .transpose()
    }

    fn recalled_records(&self, ids: &[String]) -> Result<Vec<Record>> {
        let locations = self
            .shared
            .committed
            .read()
            .unwrap()
            .as_ref()
            .ok_or(Error::RecoveryRequired)?
            .locations
            .clone();
        let reader = &self.shared.reader;
        let mut records = vec![None; ids.len()];
        let mut misses = Vec::new();
        for (i, id) in ids.iter().enumerate() {
            let cached = reader.cache.shard(id).lock().unwrap().get(id);
            if let Some(record) = cached {
                records[i] = Some(record);
            } else {
                let at = locations
                    .get(id)
                    .ok_or_else(|| Error::Corrupt(format!("missing recalled record {id}")))?;
                misses.push((i, at));
            }
        }
        misses.sort_unstable_by_key(|(_, at)| at.location);
        for (i, at) in misses {
            records[i] = Some(reader.load_miss(&ids[i], at)?);
        }
        Ok(records.into_iter().map(Option::unwrap).collect())
    }
}

fn commit_group(store: &mut Store, group: Vec<Request>, publish: impl FnOnce(&Store)) {
    let mut replies = Vec::with_capacity(group.len());
    for mut request in group {
        // This includes earlier, not yet published requests in the same group.
        if request
            .guard
            .checked_revision
            .is_some_and(|r| r != store.revision())
        {
            replies.push((
                request.reply,
                Err(Error::Conflict("duplicate check snapshot changed".into())),
            ));
            continue;
        }
        let result = store.append_prepared(
            &mut request.payload,
            false,
            &mut request.prepared.iter_mut(),
            request.guard.since,
        );
        replies.push((request.reply, result));
    }
    // An append or rotation error makes the entire unpublished prefix uncertain.
    // Latch failures before releasing the mutex: no reader may observe that index.
    let mut sync_error = None;
    if !store.recovery_required
        && let Err(error) = store.log.sync_pending()
    {
        store.recovery_required = true;
        sync_error = Some(error);
    }
    publish(store);
    for (reply, result) in replies {
        let result = if store.recovery_required && result.is_ok() {
            Err(sync_error.take().unwrap_or(Error::RecoveryRequired))
        } else {
            result
        };
        let _ = reply.send(Reply::Done(result));
    }
}

#[cfg(test)]
mod tests {
    use super::super::format::encode_batch;
    use super::*;
    use crate::{Memory, Options};
    use tempfile::tempdir;

    fn put(id: &str, key: &str) -> Mutation {
        Mutation::Put(Memory {
            meta: None,
            id: id.into(),
            key: key.into(),
            source: "test".into(),
            body: id.into(),
        })
    }

    #[cfg(feature = "engine")]
    #[test]
    fn another_writer_can_publish_while_bulk_waits_for_encoding() {
        let dir = tempdir().unwrap();
        let db = Store::open(dir.path(), Options::default())
            .unwrap()
            .into_shared();
        let (sent, pending) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        std::thread::scope(|scope| {
            let import =
                scope.spawn(|| {
                    let frames = [put("a", "a"), put("b", "b")].into_iter().enumerate().map(
                        move |(i, m)| {
                            if i == 1 {
                                sent.send(()).unwrap();
                                gate.recv().unwrap();
                            }
                            Ok((encode_batch(&[m], None)?, Vec::new()))
                        },
                    );
                    db.import_frames(frames, || {})
                });
            pending.recv().unwrap();
            assert!(db.get("a").unwrap().is_none());
            assert_eq!(db.apply(&[put("c", "c")]).unwrap(), 2);
            assert!(db.get("a").unwrap().is_some());
            release.send(()).unwrap();
            assert_eq!(import.join().unwrap().unwrap(), 3);
        });
        assert_eq!(db.data_syncs().unwrap(), 2);
    }

    fn run_group(store: &mut Store, batches: &[&[Mutation]]) -> Vec<Result<u64>> {
        run_guarded_group(store, batches, &[])
    }

    fn run_guarded_group(
        store: &mut Store,
        batches: &[&[Mutation]],
        guards: &[Option<u64>],
    ) -> Vec<Result<u64>> {
        let mut group = Vec::new();
        let mut receivers = Vec::new();
        for (i, batch) in batches.iter().enumerate() {
            let (reply, receiver) = mpsc::channel();
            group.push(Request {
                payload: encode_batch(batch, None).unwrap(),
                prepared: Vec::new(),
                guard: WriteGuard {
                    since: guards.get(i).copied().flatten(),
                    ..Default::default()
                },
                reply,
            });
            receivers.push(receiver);
        }
        commit_group(store, group, |_| {});
        receivers
            .into_iter()
            .map(|receiver| match receiver.recv().unwrap() {
                Reply::Done(result) => result,
                Reply::Lead => unreachable!(),
            })
            .collect()
    }

    #[test]
    fn guarded_group_observes_unpublished_retractions_and_sealed_tombstones() -> Result<()> {
        let dir = tempdir()?;
        let options = Options {
            segment_bytes: 64,
            ..Default::default()
        };
        let mut store = Store::open(dir.path(), options.clone())?;
        let changes = run_guarded_group(
            &mut store,
            &[
                &[put("v1", "k")],
                &[Mutation::Retract {
                    key: "k".into(),
                    expected_id: "v1".into(),
                }],
                &[put("side", "side"), put("v2", "k")],
                &[put("other", "other")],
            ],
            &[None, None, Some(0), Some(0)],
        );
        assert!(matches!(
            changes.as_slice(),
            [Ok(1), Ok(2), Err(Error::Conflict(_)), Ok(3)]
        ));
        assert!(store.get("side")?.is_none());
        drop(store);
        let db = Store::open(dir.path(), options)?.into_shared();
        let (revision, record) = db.get_with_revision("k")?;
        assert!(record.is_none());
        assert_eq!(revision, 3);
        assert!(matches!(
            db.apply_if_unchanged(&[put("v2", "k")], 1),
            Err(Error::Conflict(_))
        ));
        assert!(matches!(
            db.apply_if_unchanged(&[put("v2", "k")], 4),
            Err(Error::Conflict(_))
        ));
        assert!(matches!(
            db.apply_if_unchanged(&[], 4),
            Err(Error::Conflict(_))
        ));
        assert_eq!(db.apply_if_unchanged(&[], 3)?, 3);
        assert_eq!(db.apply_if_unchanged(&[put("v2", "k")], 2)?, 4);
        Ok(())
    }

    #[cfg(feature = "engine")]
    #[test]
    fn committed_snapshot_and_original_do_not_take_the_append_lock() {
        let dir = tempdir().unwrap();
        let shared = Store::open(dir.path(), Options::default())
            .unwrap()
            .into_shared();
        shared.apply(&[put("a", "a")]).unwrap();
        let guard = shared.inner.store.lock().unwrap();
        let peer = shared.clone();
        let (tx, rx) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            assert_eq!(peer.get("a").unwrap().unwrap().memory.id, "a");
            let snapshot = peer.retrieval_snapshot().unwrap();
            let ids = snapshot.lexical("a", 1).unwrap();
            tx.send(peer.recalled_records(&ids).unwrap()).unwrap();
        });
        let originals = rx.recv_timeout(std::time::Duration::from_secs(3));
        drop(guard);
        reader.join().unwrap();
        assert_eq!(originals.unwrap()[0].memory.id, "a");
    }

    #[test]
    fn already_compact_segments_can_be_scanned_while_readers_pin_the_layout() -> Result<()> {
        let dir = tempdir()?;
        let db = Store::open(
            dir.path(),
            Options::default().with_vector_storage(VectorStorage::CompactSq8),
        )?
        .into_shared();
        db.apply_with_embeddings(&[put("a", "a")], &[Some(&[1.; 256])])?;
        let pinned = db.pin_layout();
        let peer = db.clone();
        let (send, receive) = mpsc::channel();
        let writer = std::thread::spawn(move || {
            let result = peer.compact_vectors();
            send.send(()).unwrap();
            result
        });
        let done = receive.recv_timeout(std::time::Duration::from_secs(5));
        assert_eq!(pinned.get_by_id("a")?.unwrap().memory.id, "a");
        drop(pinned);
        assert_eq!(writer.join().unwrap()?, CompactionStats::default());
        done.expect("a compaction without a file replacement must not wait for readers");
        Ok(())
    }

    #[test]
    fn in_flight_record_read_pins_offsets_until_compaction_can_publish() -> Result<()> {
        let dir = tempdir()?;
        let shared = Store::open_with_block_cache(
            dir.path(),
            Options {
                cache_bytes: 8192,
                ..Default::default()
            },
            8192,
        )?
        .into_shared();
        for id in ["a", "b"] {
            shared.apply_with_embeddings(&[put(id, id)], &[Some(&[1.; 2048])])?;
        }
        let pinned = shared.pin_layout();
        // Pin before taking locations, then allow the compactor to take the
        // append lock. The old layout must remain readable without that lock.
        let peer = shared.clone();
        let writer = std::thread::spawn(move || peer.compact_vectors());
        let start = std::time::Instant::now();
        while shared.inner.store.try_lock().is_ok() && !writer.is_finished() {
            assert!(start.elapsed() < std::time::Duration::from_secs(5));
            std::thread::yield_now();
        }
        assert!(!writer.is_finished());
        assert_eq!(pinned.get_by_id("b")?.unwrap().memory.id, "b");
        drop(pinned);
        assert_eq!(writer.join().unwrap()?.compacted_vectors, 2);
        assert_eq!(shared.get("b")?.unwrap().memory.id, "b");
        let ids = ["b".to_owned(), "a".to_owned()];
        let rows = shared.recalled_records(&ids)?;
        assert_eq!(
            rows.into_iter().map(|r| r.memory.id).collect::<Vec<_>>(),
            ids
        );
        Ok(())
    }

    #[test]
    fn interrupted_compaction_withdraws_all_shared_read_paths_until_reopen() -> Result<()> {
        let dir = tempdir()?;
        let db = Store::open(dir.path(), Options::default())?.into_shared();
        for id in ["a", "b"] {
            db.apply_with_embeddings(&[put(id, id)], &[Some(&[1.; 256])])?;
        }
        assert!(db.get("b")?.is_some()); // prime the decoded cache
        let bad = super::super::checkpoint::path_for(dir.path(), 1);
        std::fs::create_dir(&bad)?;
        assert!(db.compact_vectors().is_err());
        assert!(matches!(db.get("b"), Err(Error::RecoveryRequired)));
        assert!(matches!(db.get_by_id("a"), Err(Error::RecoveryRequired)));
        assert!(matches!(
            db.recalled_records(&["b".into()]),
            Err(Error::RecoveryRequired)
        ));
        assert!(matches!(
            db.retrieval_snapshot(),
            Err(Error::RecoveryRequired)
        ));
        assert!(matches!(
            db.apply(&[put("c", "c")]),
            Err(Error::RecoveryRequired)
        ));
        drop(db);
        std::fs::remove_dir(&bad)?;
        let mut db = Store::open(dir.path(), Options::default())?;
        assert_eq!(db.get("b")?.unwrap().memory.id, "b");
        assert_eq!(db.apply(&[put("c", "c")])?, 3);
        Ok(())
    }

    #[test]
    fn shared_heads_follow_commits_retractions_and_replay() {
        let dir = tempdir().unwrap();
        let open = || {
            Store::open(dir.path(), Options::default())
                .unwrap()
                .into_shared()
        };
        let shared = open();
        assert!(shared.get("k").unwrap().is_none());
        shared.apply(&[put("v1", "k")]).unwrap();
        let Mutation::Put(memory) = put("v2", "k") else {
            unreachable!()
        };
        shared
            .apply(&[
                Mutation::Replace {
                    expected_id: "v1".into(),
                    memory,
                },
                put("other", "x"),
            ])
            .unwrap();
        assert!(shared.apply(&[put("conflict", "k")]).is_err());
        assert_eq!(shared.get("k").unwrap().unwrap().memory.id, "v2");
        assert_eq!(shared.get_by_id("v1").unwrap().unwrap().memory.id, "v1");
        drop(shared);
        let shared = open();
        assert_eq!(shared.get("k").unwrap().unwrap().memory.id, "v2");
        shared
            .apply(&[Mutation::Retract {
                key: "k".into(),
                expected_id: "v2".into(),
            }])
            .unwrap();
        assert!(shared.get("k").unwrap().is_none());
        drop(shared);
        let shared = open();
        assert!(shared.get("k").unwrap().is_none());
        assert_eq!(shared.get("x").unwrap().unwrap().memory.id, "other");
    }

    #[test]
    fn cold_recalls_restore_rank_order_across_handle_evictions_and_repeated_ids() {
        let dir = tempdir().unwrap();
        let shared = Store::open(
            dir.path(),
            Options {
                cache_bytes: 1024,
                segment_bytes: 20,
                ..Options::default()
            },
        )
        .unwrap()
        .into_shared();
        for i in 0..22 {
            let id = format!("r{i}");
            shared.apply(&[put(&id, &id)]).unwrap();
        }
        shared.get("r10").unwrap();
        let mut ids: Vec<_> = (0..22).rev().map(|i| format!("r{i}")).collect();
        ids.push("r1".into());
        let result = shared.recalled_records(&ids).unwrap();
        assert_eq!(
            result.iter().map(|r| &r.memory.id).collect::<Vec<_>>(),
            ids.iter().collect::<Vec<_>>()
        );
        assert_eq!(shared.get("r21").unwrap().unwrap().memory.id, "r21");
    }

    #[test]
    fn bulk_import_acknowledges_one_sync_per_request_and_reopens() {
        let dir = tempdir().unwrap();
        let shared = Store::open(dir.path(), Options::default())
            .unwrap()
            .into_shared();
        let memories: Vec<_> = (0..480)
            .map(|n| {
                let id = n.to_string();
                put(&id, &id)
            })
            .collect();
        for batch in memories.chunks(128) {
            shared.apply(batch).unwrap();
        }
        assert_eq!(shared.data_syncs().unwrap(), 4);
        drop(shared);
        let mut store = Store::open(dir.path(), Options::default()).unwrap();
        for n in 0..480 {
            assert_eq!(
                store.get(&n.to_string()).unwrap().unwrap().memory.body,
                n.to_string()
            );
        }
    }

    #[test]
    fn one_sync_preserves_revisions_and_rejects_only_the_conflicting_request() {
        let dir = tempdir().unwrap();
        let mut store = Store::open(dir.path(), Options::default()).unwrap();
        let replace = Mutation::Replace {
            expected_id: "v1".into(),
            memory: Memory {
                meta: None,
                id: "v2".into(),
                key: "k".into(),
                source: "corrected".into(),
                body: "新原文".into(),
            },
        };
        let results = run_group(
            &mut store,
            &[
                &[put("v1", "k")],
                &[put("other", "other"), put("duplicate", "k")],
                &[replace],
                &[put("other", "other")],
            ],
        );
        assert!(matches!(
            results.as_slice(),
            [Ok(1), Err(Error::Conflict(_)), Ok(2), Ok(3)]
        ));
        assert_eq!(store.data_syncs(), 1);
        assert_eq!(store.get("k").unwrap().unwrap().memory.body, "新原文");
        assert_eq!(store.get_at("k", 1).unwrap().unwrap().memory.id, "v1");
        drop(store);
        let mut reopened = Store::open(dir.path(), Options::default()).unwrap();
        assert_eq!(reopened.revision(), 3);
        assert_eq!(reopened.get("k").unwrap().unwrap().memory.id, "v2");
    }

    #[test]
    fn a_group_syncs_each_segment_before_rotation() {
        let dir = tempdir().unwrap();
        let options = Options {
            segment_bytes: 1,
            ..Options::default()
        };
        let mut store = Store::open(dir.path(), options.clone()).unwrap();
        let results = run_group(
            &mut store,
            &[&[put("a", "a")], &[put("b", "b")], &[put("c", "c")]],
        );
        assert!(matches!(results.as_slice(), [Ok(1), Ok(2), Ok(3)]));
        assert_eq!(store.data_syncs(), 3);
        drop(store);
        let mut reopened = Store::open(dir.path(), options).unwrap();
        for id in ["a", "b", "c"] {
            assert_eq!(reopened.get(id).unwrap().unwrap().memory.id, id);
        }
    }

    #[test]
    fn sync_error_withholds_entire_group_and_requires_recovery() {
        for segment_bytes in [1, 65536] {
            let dir = tempdir().unwrap();
            let mut store = Store::open(
                dir.path(),
                Options {
                    segment_bytes,
                    ..Options::default()
                },
            )
            .unwrap();
            store.log.fail_next_sync = true;
            let results = run_group(&mut store, &[&[put("a", "a")], &[put("b", "b")]]);
            assert!(results.iter().all(Result::is_err));
            let shared = store.into_shared();
            assert!(matches!(shared.get("a"), Err(Error::RecoveryRequired)));
            assert!(matches!(
                shared.apply(&[put("c", "c")]),
                Err(Error::RecoveryRequired)
            ));
        }
    }
}
