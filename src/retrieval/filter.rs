//! Sparse 128-document bitmap pages. Index updates copy only the affected pages
//! when an older generation is pinned by a reader.
use serde::{Deserialize, Serialize};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex, OnceLock},
};

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryFilter {
    pub namespace: Option<String>,
    /// A record must carry every requested tag.
    pub tags: Vec<String>,
}
impl MemoryFilter {
    #[cfg(feature = "engine")]
    pub(crate) fn matches(&self, meta: Option<&crate::MemoryMeta>) -> bool {
        self.namespace.as_deref() == meta.and_then(|m| m.namespace.as_deref())
            && self
                .tags
                .iter()
                .all(|tag| meta.is_some_and(|m| m.tags.contains(tag)))
    }
}
#[derive(Clone, Default)]
pub(super) struct Bitmap {
    pages: im::OrdMap<u64, u128>,
    pub(super) count: usize,
}
impl Bitmap {
    pub(super) fn set(&mut self, n: u64, add: bool) {
        let page = n / 128;
        let bit = 1u128 << (n % 128);
        if add {
            let mask = self.pages.entry(page).or_default();
            self.count += usize::from(*mask & bit == 0);
            *mask |= bit;
        } else if let Some(mask) = self.pages.get_mut(&page) {
            self.count -= usize::from(*mask & bit != 0);
            *mask &= !bit;
            if *mask == 0 {
                self.pages.remove(&page);
            }
        }
    }
    pub(super) fn has(&self, n: u64) -> bool {
        self.pages
            .get(&(n / 128))
            .is_some_and(|bits| bits & (1u128 << (n % 128)) != 0)
    }

    fn include(&mut self, other: &Self) {
        // Share the larger persistent posting and only copy pages touched by
        // the smaller one, e.g. a handful of future rows plus a common tag.
        if self.pages.len() < other.pages.len() {
            let smaller = std::mem::replace(self, other.clone());
            self.include(&smaller);
            return;
        }
        for (&page, &bits) in &other.pages {
            let added = bits & !self.page(page);
            if added != 0 {
                *self.pages.entry(page).or_default() |= added;
                self.count += added.count_ones() as usize;
            }
        }
    }

    fn page_counts(&self, mask: impl Fn(u64) -> u128) -> impl Iterator<Item = usize> {
        self.pages
            .iter()
            .map(move |(&page, &bits)| (bits & mask(page)).count_ones() as usize)
    }

    fn matching(&self, mask: impl Fn(u64) -> u128) -> impl Iterator<Item = u64> {
        self.pages.iter().flat_map(move |(&page, &bits)| {
            let mut left = bits & mask(page);
            std::iter::from_fn(move || {
                if left == 0 {
                    return None;
                }
                let doc = page * 128 + u64::from(left.trailing_zeros());
                left &= left - 1;
                Some(doc)
            })
        })
    }

    fn page(&self, page: u64) -> u128 {
        self.pages.get(&page).copied().unwrap_or(0)
    }

    // The driving posting visits pages in increasing order. Merge similar
    // sized bitmaps in one pass, and probe by key for sparse intersections.
    fn scan(&self, visits: usize) -> impl FnMut(u64) -> u128 + '_ {
        let mut pages = self.pages.iter().peekable();
        let probe = self.pages.len() > visits.saturating_mul(2);
        move |page| {
            if probe {
                return self.page(page);
            }
            while pages.next_if(|&(&p, _)| p < page).is_some() {}
            pages
                .next_if(|&(&p, _)| p == page)
                .map_or(0, |(_, bits)| *bits)
        }
    }
}

/// Sparse for the common undated case. Row zero means there is no vector.
/// Only persisted timestamps are needed to rebuild the ordered range index.
#[derive(Clone, Default)]
pub(super) struct Times {
    pub by_doc: im::HashMap<u64, crate::metadata::RecordTime>,
    #[cfg(feature = "engine")]
    chronological: im::OrdMap<(i64, u64), u64>,
    #[cfg(feature = "engine")]
    dated: Bitmap,
    #[cfg(feature = "engine")]
    dated_vectors: Bitmap,
}

impl Times {
    pub fn insert(&mut self, n: u64, _row: Option<u64>, time: crate::metadata::RecordTime) {
        self.by_doc.insert(n, time);
        #[cfg(feature = "engine")]
        if let Some(ms) = time.instant() {
            self.chronological.insert((ms, n), _row.unwrap_or(0));
            self.dated.set(n, true);
            if let Some(row) = _row {
                self.dated_vectors.set(row - 1, true);
            }
        }
    }

    pub fn remove(&mut self, n: u64) {
        let _time = self.by_doc.remove(&n);
        #[cfg(feature = "engine")]
        if let Some(ms) = _time.and_then(|t| t.instant()) {
            self.dated.set(n, false);
            if let Some(row) = self.chronological.remove(&(ms, n)).filter(|&r| r != 0) {
                self.dated_vectors.set(row - 1, false);
            }
        }
    }
}

/// Summary tags are an intersection for positive filters. For exclusions,
/// also index tags carried by just some of a summary's immutable sources.
/// These bitmaps share the summary index's numbering and snapshot lifetime.
#[cfg(feature = "engine")]
#[derive(Clone, Default)]
pub(crate) struct SourceExclusions {
    tags: im::HashMap<String, (Bitmap, Bitmap)>,
    by_doc: im::HashMap<u64, Vec<String>>,
}

#[cfg(feature = "engine")]
impl SourceExclusions {
    pub fn insert(
        &mut self,
        index: &super::RetrievalIndex,
        id: &str,
        raw: &super::RetrievalIndex,
        sources: &[(String, String)],
    ) -> crate::Result<()> {
        if sources.len() < 2 {
            return Ok(());
        }
        let doc = index
            .document(id)
            .ok_or_else(|| crate::Error::Corrupt(format!("missing indexed summary {id}")))?;
        let shared = index.facets.metadata.get(&doc.number);
        let mut extra = BTreeSet::new();
        for (_, source) in sources {
            if let Some(fields) = raw
                .document(source)
                .and_then(|d| raw.facets.metadata.get(&d.number))
            {
                for tag in &fields.tags {
                    if !shared.is_some_and(|fields| fields.tags.contains(tag)) {
                        extra.insert(tag);
                    }
                }
            }
        }
        if extra.is_empty() {
            return Ok(());
        }
        for tag in &extra {
            let (docs, vectors) = self.tags.entry((*tag).clone()).or_default();
            docs.set(doc.number, true);
            if let Some(row) = doc.vector {
                vectors.set(row - 1, true);
            }
        }
        self.by_doc
            .insert(doc.number, extra.into_iter().cloned().collect());
        Ok(())
    }

    pub fn remove(&mut self, index: &super::RetrievalIndex, id: &str) {
        if self.by_doc.is_empty() {
            return;
        }
        let Some(doc) = index.document(id) else {
            return;
        };
        let Some(tags) = self.by_doc.remove(&doc.number) else {
            return;
        };
        for tag in tags {
            let (docs, vectors) = self.tags.get_mut(&tag).expect("registered source tag");
            docs.set(doc.number, false);
            if let Some(row) = doc.vector {
                vectors.set(row - 1, false);
            }
            if docs.count == 0 {
                self.tags.remove(&tag);
            }
        }
    }

    pub fn exclude(&self, index: &mut std::sync::Arc<super::RetrievalIndex>, tag: &str) {
        super::RetrievalIndex::exclude_tag(index, tag);
        if let Some((docs, vectors)) = self.tags.get(tag) {
            let view = std::sync::Arc::make_mut(index);
            view.facets.docs.hidden.include(docs);
            view.facets.vectors.hidden.include(vectors);
            view.tree = Default::default();
        }
    }
}

impl super::RetrievalIndex {
    /// A small namespace or tag intersection may fit entirely on the
    /// first page. In that case the caller can sort just those originals.
    pub(crate) fn small_listing(&self, filter: &MemoryFilter, limit: usize) -> Option<Vec<String>> {
        let docs = self.facets.sparse_docs(filter, self.count)?;
        (docs.len() <= limit).then(|| docs.iter().map(|n| self.names[n].to_owned()).collect())
    }

    /// Test the same live intersection used for retrieval without collecting
    /// IDs or scoring. Hidden and named sets can overlap.
    pub(crate) fn has_matches(&self, filter: &MemoryFilter) -> bool {
        let groups = &self.facets.docs;
        if filter.namespace.is_none() && filter.tags.is_empty() {
            let unnamed = self.count - groups.named.count;
            return unnamed != 0
                && (unnamed > groups.hidden.count
                    || groups
                        .hidden
                        .page_counts(|p| !groups.named.page(p))
                        .sum::<usize>()
                        < unnamed);
        }
        let Some(posting) = groups.smallest_posting(filter) else {
            return false;
        };
        (filter.tags.is_empty() && posting.count > groups.hidden.count)
            || posting.pages.keys().any(|&p| groups.mask(p, filter) != 0)
    }

    #[cfg(all(feature = "engine", test))]
    pub(super) fn user_corpus(&self) -> LexicalScope {
        let terms = self
            .user_turns
            .pages
            .iter()
            .map(|(&page, &bits)| self.names.terms(page, bits))
            .sum();
        LexicalScope::only(self.user_turns.clone(), terms, self.count)
    }

    /// Start a private view from a committed (unmasked) generation. Reuse
    /// the two persistent postings without scanning every matching record.
    /// Time restrictions and session inheritance are applied afterwards.
    pub(crate) fn exclude_tag(index: &mut std::sync::Arc<Self>, tag: &str) {
        if index.facets.docs.tags.contains_key(tag) {
            std::sync::Arc::make_mut(index).hide_tag(tag);
        }
    }

    fn hide_tag(&mut self, tag: &str) {
        for groups in [&mut self.facets.docs, &mut self.facets.vectors] {
            if let Some(posting) = groups.tags.get(tag) {
                groups.hidden.include(posting);
            }
        }
        // The global tree cache is keyed by positive filters only.
        self.tree = Default::default();
    }

    /// Walk live tag postings in reverse insertion order, stopping at each
    /// quota. The caller pins the same index (including time exclusions) for
    /// both ranked retrieval and the unranked context. No record scan or
    /// second scoring pass is needed.
    pub(crate) fn recent_tagged<'a>(
        &'a self,
        filter: &MemoryFilter,
        limits: &[(&str, usize)],
        ranked: impl Iterator<Item = &'a str>,
    ) -> Vec<String> {
        if limits.is_empty() {
            return Vec::new();
        }
        let groups = &self.facets.docs;
        let mut ids = Vec::new();
        let mut seen: BTreeSet<_> = ranked.collect();
        for &(tag, mut left) in limits {
            if left == 0 {
                continue;
            }
            let mut scope = filter.clone();
            scope.tags.push(tag.to_owned());
            let Some(posting) = groups.smallest_posting(&scope) else {
                continue;
            };
            'pages: for &page in posting.pages.keys().rev() {
                let mut bits = groups.mask(page, &scope);
                while bits != 0 {
                    let bit = 127 - bits.leading_zeros();
                    bits ^= 1u128 << bit;
                    let id = &self.names[&(page * 128 + u64::from(bit))];
                    // A ranked hit consumes a recency slot, but its body
                    // must not be loaded from the WAL a second time.
                    if seen.insert(id) {
                        ids.push(id.to_owned());
                    }
                    left -= 1;
                    if left == 0 {
                        break 'pages;
                    }
                }
            }
        }
        ids
    }

    /// Apply a query-local bitmap before *either* channel chooses its top K.
    /// The pinned index and concurrent queries never see the exclusions.
    #[cfg(feature = "engine")]
    pub(crate) fn for_query(
        &self,
        context: &crate::engine::QueryContext,
        exclude_tag: Option<&str>,
    ) -> Cow<'_, Self> {
        let mut view = self.for_time(context);
        if let Some(tag) = exclude_tag
            && view.facets.docs.tags.contains_key(tag)
        {
            view.to_mut().hide_tag(tag);
        }
        let filter = &context.filter;
        let mut view = Self::visible_context(view, filter);
        // Filtered and default queries share one validity rule. Rows with
        // a distinct query-only input are already in scoped_rows. Intersect
        // the remaining live changes with visible documents before scoring.
        if view.changed_docs.count != 0 {
            let docs = &view.facets.docs;
            let edits = &view.changed_docs;
            let posting = if filter.tags.is_empty() && filter.namespace.is_none() {
                edits
            } else {
                let Some(group) = docs.smallest_posting(filter) else {
                    return view;
                };
                if group.pages.len() < edits.pages.len() {
                    group
                } else {
                    edits
                }
            };
            let mut rows: Vec<_> = posting
                .matching(|p| edits.page(p) & docs.mask(p, filter))
                .map(|n| (n, view.changes[&n].row))
                .collect();
            if !rows.is_empty() {
                let local = view.to_mut();
                local.scoped_rows.append(&mut rows);
                local.scoped_rows.sort_unstable();
            }
        }
        view
    }

    #[cfg(feature = "engine")]
    fn for_time(&self, context: &crate::engine::QueryContext) -> Cow<'_, Self> {
        use std::ops::Bound::{Excluded, Unbounded};
        let mut view = Cow::Borrowed(self);
        if let Some(end) = context.cutoff_ms() {
            // A narrow tag/namespace intersection already bounds both
            // channels. Check its dates directly, including host overrides,
            // even when the cutoff is in the middle of a large timeline.
            if let Some(candidates) = self.facets.sparse_docs(&context.filter, self.count) {
                for doc in candidates {
                    let id = &self.names[&doc];
                    if !context.visible_time(id, self.times.by_doc.get(&doc).copied()) {
                        view.to_mut().hide(id);
                    }
                }
                return view;
            }
            // Walk from both ends only until the shorter range runs out.
            // Early cutoffs can start with all dated rows hidden, then
            // restore a short prefix. Undated rows stay visible either way.
            let times = &self.times.chronological;
            let past = ..=(end, u64::MAX);
            let future = (Excluded((end, u64::MAX)), Unbounded);
            let mut prefix = times.range(past);
            let early = times.range(future).any(|_| prefix.next().is_none());
            if early {
                let masks = &mut view.to_mut().facets;
                masks.docs.hidden = self.times.dated.clone();
                masks.vectors.hidden = self.times.dated_vectors.clone();
                for (&(_, n), &row) in times.range(past) {
                    masks.set_hidden(n, row, false);
                }
                // Preserve query exclusions (including undated rows) without
                // visiting the entire future suffix when a tag is hidden.
                masks.docs.hidden.include(&self.facets.docs.hidden);
                masks.vectors.hidden.include(&self.facets.vectors.hidden);
            } else {
                for (&(_, n), &row) in times.range(future) {
                    view.to_mut().facets.hide(n, row);
                }
            }
            // Overrides can move a record in either direction, including undated rows.
            for id in context.session_dates.keys() {
                if let Some(doc) = self.document(id)
                    && !self.facets.docs.hidden.has(doc.number)
                {
                    let hidden =
                        !context.visible_time(id, self.times.by_doc.get(&doc.number).copied());
                    if hidden != view.facets.docs.hidden.has(doc.number) {
                        view.to_mut().facets.set_hidden(
                            doc.number,
                            doc.vector.unwrap_or(0),
                            hidden,
                        );
                    }
                }
            }
        }
        view
    }

    /// A visible turn may otherwise inherit hidden names in BM25, a
    /// recomputation request, or the document sent to the hop reranker.
    pub(super) fn visible_context<'a>(
        mut view: Cow<'a, Self>,
        filter: &MemoryFilter,
    ) -> Cow<'a, Self> {
        let docs = &view.facets.docs;
        let producers = &view.context.producers;
        if producers.count == 0 || (filter.tags.is_empty() && docs.hidden.count == 0) {
            return view;
        }
        let turns = &view.context.turns;
        let visible = if filter.tags.is_empty() && filter.namespace.is_none() {
            turns
        } else {
            let Some(group) = docs.smallest_posting(filter) else {
                return view;
            };
            if group.pages.len() <= turns.pages.len() {
                group
            } else {
                turns
            }
        };
        // A small upper bound can be cheaper than counting the opposite
        // bitmap's pages. Otherwise count the actual intersections: two
        // common tags can share just a handful of turns.
        let excluded = filter.tags.iter().fold(docs.hidden.count, |n, tag| {
            n.saturating_add(view.count - docs.tags[tag].count)
        });
        let survivors = visible.count.min(view.count - docs.hidden.count);
        if excluded == 0 || survivors == 0 {
            return view;
        }
        let hidden = if filter.tags.is_empty() && docs.hidden.pages.len() < producers.pages.len() {
            &docs.hidden
        } else {
            producers
        };
        let visible_mask = |p| turns.page(p) & docs.mask(p, filter);
        let hidden_mask =
            |p| producers.page(p) & docs.namespace_mask(p, filter) & !docs.mask(p, filter);
        let from_visible = if survivors <= hidden.pages.len() {
            true
        } else if producers.count.min(excluded) <= visible.pages.len() {
            false
        } else {
            let count = visible.page_counts(visible_mask).sum::<usize>();
            if count == 0 {
                return view;
            }
            count <= hidden.page_counts(hidden_mask).sum::<usize>()
        };
        let mut sessions = view.context.sessions.clone();
        let affected = if from_visible {
            view.look_back_from_visible(filter, visible.matching(visible_mask), &mut sessions)
        } else {
            view.look_ahead_from_hidden(filter, hidden.matching(hidden_mask), &mut sessions)
        };
        if affected.is_empty() {
            return view;
        }
        view.to_mut().context.sessions = sessions;
        // A visible row can follow many hidden turns. Update its inherited
        // terms and vector validity once, after all exclusions are in place.
        for doc in affected {
            view.to_mut()
                .refresh_context(doc, super::ContextView::Filtered);
        }
        view
    }

    fn look_back_from_visible(
        &self,
        filter: &MemoryFilter,
        visible: impl Iterator<Item = u64>,
        sessions: &mut super::context::SessionAnchors,
    ) -> BTreeSet<u64> {
        use super::context::{MAX_DISTANCE, turn};
        let mut affected = BTreeSet::new();
        for doc in visible {
            let key = self
                .document_key(&self.names[&doc])
                .expect("live session turn");
            let Some((session, n, _)) = turn(key) else {
                continue;
            };
            let start = n.saturating_sub(MAX_DISTANCE);
            for (seq, prev) in self.context.sessions.docs_in_window(session, start, n) {
                if seq < n
                    && self.context.producers.has(prev)
                    && !self.facets.contains(prev, filter)
                {
                    sessions.remove(session, seq, prev);
                    affected.insert(doc);
                }
            }
        }
        affected
    }

    fn look_ahead_from_hidden(
        &self,
        filter: &MemoryFilter,
        hidden: impl Iterator<Item = u64>,
        sessions: &mut super::context::SessionAnchors,
    ) -> BTreeSet<u64> {
        use super::context::{MAX_DISTANCE, turn};
        let mut affected = BTreeSet::new();
        for doc in hidden {
            let key = self
                .document_key(&self.names[&doc])
                .expect("live session turn");
            let Some((session, n, _)) = turn(key) else {
                continue;
            };
            let end = n.saturating_add(MAX_DISTANCE);
            let mut needed = false;
            for (seq, id) in self.context.sessions.docs_in_window(session, n, end) {
                if seq > n && self.facets.contains(id, filter) {
                    needed = true;
                    affected.insert(id);
                }
            }
            if needed {
                sessions.remove(session, n, doc);
            }
        }
        affected
    }

    #[cfg(feature = "engine")]
    pub(crate) fn record_time(&self, id: &str) -> Option<crate::metadata::RecordTime> {
        self.times.by_doc.get(&self.document(id)?.number).copied()
    }

    #[cfg(feature = "engine")]
    pub(crate) fn hide(&mut self, id: &str) {
        if let Some(doc) = self.document(id) {
            self.facets.hide(doc.number, doc.vector.unwrap_or(0));
        }
    }
}

#[derive(Clone, Default)]
struct Groups {
    spaces: im::HashMap<String, Bitmap>,
    tags: im::HashMap<String, Bitmap>,
    named: Bitmap,
    hidden: Bitmap,
}
impl Groups {
    fn update(map: &mut im::HashMap<String, Bitmap>, key: &str, n: u64, add: bool) {
        if add {
            map.entry(key.to_owned()).or_default().set(n, true);
        } else if let Some(bits) = map.get_mut(key) {
            bits.set(n, false);
            if bits.pages.is_empty() {
                map.remove(key);
            }
        }
    }

    fn update_fields(&mut self, n: u64, fields: &MemoryFilter, add: bool) {
        if let Some(ns) = &fields.namespace {
            Self::update(&mut self.spaces, ns, n, add);
            self.named.set(n, add);
        }
        for tag in &fields.tags {
            Self::update(&mut self.tags, tag, n, add);
        }
    }

    // Called with at least one positive predicate. A missing posting makes
    // the whole intersection empty, even when other tags are common.
    fn smallest_posting(&self, filter: &MemoryFilter) -> Option<&Bitmap> {
        let mut groups = filter
            .namespace
            .iter()
            .map(|n| self.spaces.get(n))
            .chain(filter.tags.iter().map(|t| self.tags.get(t)));
        let first = groups.next()??;
        groups.try_fold(first, |smallest, group| {
            let group = group?;
            Some(
                if (group.pages.len(), group.count) < (smallest.pages.len(), smallest.count) {
                    group
                } else {
                    smallest
                },
            )
        })
    }

    fn namespace_mask(&self, page: u64, filter: &MemoryFilter) -> u128 {
        match &filter.namespace {
            Some(ns) => self.spaces.get(ns).map_or(0, |bits| bits.page(page)),
            None => !self.named.page(page),
        }
    }

    fn mask(&self, page: u64, filter: &MemoryFilter) -> u128 {
        let mask = self.namespace_mask(page, filter);
        filter
            .tags
            .iter()
            .fold(mask & !self.hidden.page(page), |m, tag| {
                m & self.tags.get(tag).map_or(0, |bits| bits.page(page))
            })
    }
}

#[derive(Clone, Default)]
pub(super) struct Facets {
    pub metadata: im::HashMap<u64, MemoryFilter>,
    docs: Groups,
    vectors: Groups,
    // Namespace-only queries can get both BM25 corpus statistics in O(1).
    namespace_terms: im::HashMap<String, usize>,
    named_terms: usize,
    windows: OnceLock<Arc<Mutex<Windows>>>,
}

// Cache only positive intersections. A time cutoff, private exclusion or
// hidden source must never reuse the unmasked statistics or document set.
type Windows = lru::LruCache<MemoryFilter, Arc<Window>>;

enum Documents {
    All,
    Only(Bitmap),
    Except(Bitmap),
    Window(Arc<Window>),
}

/// A query-local intersection over nearby pages. Only positive postings
/// enter this representation, so every set bit is live. Each page carries
/// the number of matches before it for a compact, gap-free score array.
pub(super) struct Window {
    first: u64,
    pages: Vec<(u128, usize)>,
    count: usize,
    terms: usize,
}

impl Window {
    fn new(posting: &Bitmap) -> Option<Self> {
        let first = posting.pages.get_min()?.0;
        let last = posting.pages.get_max()?.0;
        let size = usize::try_from(last - first + 1).ok()?;
        // Never allocate in proportion to the lifetime document counter.
        (size <= posting.pages.len().saturating_mul(2) && size <= 65_536).then(|| Self {
            first,
            pages: vec![(0, 0); size],
            count: 0,
            terms: 0,
        })
    }

    pub fn page(&self, page: u64) -> (u128, usize) {
        page.checked_sub(self.first)
            .and_then(|i| self.pages.get(usize::try_from(i).ok()?))
            .copied()
            .unwrap_or_default()
    }

    pub fn matching(&self) -> impl Iterator<Item = u64> + '_ {
        self.pages
            .iter()
            .enumerate()
            .flat_map(move |(offset, &(mut bits, _))| {
                let start = (self.first + offset as u64) * 128;
                std::iter::from_fn(move || {
                    if bits == 0 {
                        return None;
                    }
                    let doc = start + u64::from(bits.trailing_zeros());
                    bits &= bits - 1;
                    Some(doc)
                })
            })
    }
}

/// One corpus per pinned query, shared by every lexical variant. Positive
/// filters and negative exclusions must affect BM25 weights as well as hits.
pub(super) struct LexicalScope {
    documents: Documents,
    pub count: usize,
    pub terms: usize,
    pub selected: Option<Vec<u64>>,
}

impl LexicalScope {
    fn from_window(window: Arc<Window>, total: usize) -> Self {
        if window.count == total {
            return Self::all(total, window.terms);
        }
        let selected = (window.count <= (total / 64).min(256)).then(|| window.matching().collect());
        Self {
            count: window.count,
            terms: window.terms,
            selected,
            documents: Documents::Window(window),
        }
    }

    pub fn all(count: usize, terms: usize) -> Self {
        Self {
            documents: Documents::All,
            count,
            terms,
            selected: None,
        }
    }

    fn only(docs: Bitmap, terms: usize, total: usize) -> Self {
        if docs.count == total {
            return Self::all(total, terms);
        }
        let selected =
            (docs.count <= (total / 64).min(256)).then(|| docs.matching(|_| u128::MAX).collect());
        Self {
            count: docs.count,
            terms,
            selected,
            documents: Documents::Only(docs),
        }
    }

    pub fn window(&self) -> Option<&Window> {
        match &self.documents {
            Documents::Window(w) => Some(w),
            _ => None,
        }
    }

    pub fn restricted(&self) -> bool {
        !matches!(self.documents, Documents::All)
    }
    pub fn mask(&self, page: u64) -> u128 {
        match &self.documents {
            Documents::All => u128::MAX,
            Documents::Only(bits) => bits.page(page),
            Documents::Window(w) => w.page(page).0,
            Documents::Except(bits) => !bits.page(page),
        }
    }
    pub fn contains(&self, n: u64) -> bool {
        self.mask(n / 128) & (1 << (n % 128)) != 0
    }
}

impl super::RetrievalIndex {
    pub(super) fn lexical_scope(&self, filter: &MemoryFilter) -> LexicalScope {
        let facets = &self.facets;
        if !facets.restricts(filter) {
            return LexicalScope::all(self.count, self.total_terms);
        }
        let groups = &facets.docs;
        if filter.namespace.is_none() && filter.tags.is_empty() {
            // Avoid enumerating the unnamed namespace when only a handful
            // of dated records are excluded. Do not double-count named rows.
            let mut excluded = groups.named.clone();
            excluded.include(&groups.hidden);
            let mut terms = self.total_terms - facets.named_terms;
            for (&page, &hidden) in &groups.hidden.pages {
                let bits = hidden & !groups.named.page(page);
                if bits != 0 {
                    terms -= self.names.terms(page, bits);
                }
            }
            return LexicalScope {
                count: self.count - excluded.count,
                terms,
                selected: None,
                documents: Documents::Except(excluded),
            };
        }
        let Some(posting) = groups.smallest_posting(filter) else {
            return LexicalScope::only(Bitmap::default(), 0, self.count);
        };
        if let Some(ns) = &filter.namespace
            && filter.tags.is_empty()
        {
            let mut terms = facets.namespace_terms[ns];
            let mut docs = posting.clone();
            let smaller = if posting.pages.len() < groups.hidden.pages.len() {
                posting
            } else {
                &groups.hidden
            };
            for &page in smaller.pages.keys() {
                let current = posting.page(page);
                let removed = current & groups.hidden.page(page);
                if removed == 0 {
                    continue;
                }
                terms -= self.names.terms(page, removed);
                docs.count -= removed.count_ones() as usize;
                if current == removed {
                    docs.pages.remove(&page);
                } else {
                    docs.pages.insert(page, current & !removed);
                }
            }
            return LexicalScope::only(docs, terms, self.count);
        }
        // Intersect once from the smallest posting. A rare tag only reads
        // the lengths on its own pages, even with many hidden predecessors.
        let cacheable = !facets.has_hidden()
            && posting.pages.len() >= 32
            && filter.tags.len() <= 16
            && filter
                .tags
                .iter()
                .chain(&filter.namespace)
                .map(String::len)
                .sum::<usize>()
                <= 1024;
        if cacheable
            && let Some(cache) = facets.windows.get()
            && let Some(window) = cache.lock().unwrap().get(filter).cloned()
        {
            return LexicalScope::from_window(window, self.count);
        }
        let visits = posting.pages.len();
        self.names.prepare_scan(self.next_doc, visits);
        let mut positive: Vec<_> = filter
            .namespace
            .iter()
            .map(|ns| &groups.spaces[ns])
            .chain(filter.tags.iter().map(|tag| &groups.tags[tag]))
            .filter(|&p| !std::ptr::eq(p, posting))
            .map(|p| p.scan(visits))
            .collect();
        let mut hidden = groups.hidden.scan(visits);
        let mut named = groups.named.scan(visits);
        let mut window = Window::new(posting);
        let mut docs = Bitmap::default();
        let mut terms = 0;
        for (&page, &initial) in &posting.pages {
            let mut bits = initial;
            if groups.hidden.count > 0 {
                bits &= !hidden(page);
            }
            if filter.namespace.is_none() {
                bits &= !named(page);
            }
            for other in &mut positive {
                bits &= other(page);
            }
            if bits != 0 {
                if let Some(w) = &mut window {
                    w.pages[(page - w.first) as usize] = (bits, docs.count);
                } else {
                    docs.pages.insert(page, bits);
                }
                docs.count += bits.count_ones() as usize;
                terms += self.names.terms(page, bits);
            }
        }
        if let Some(mut window) = window {
            window.count = docs.count;
            window.terms = terms;
            let window = Arc::new(window);
            // At most 2 MiB of bitmap pages per pinned generation.
            if cacheable && window.pages.len() <= 2048 {
                let cache = facets
                    .windows
                    .get_or_init(|| Arc::new(Mutex::new(Windows::new(32.try_into().unwrap()))));
                cache.lock().unwrap().put(filter.clone(), window.clone());
            }
            return LexicalScope::from_window(window, self.count);
        }
        LexicalScope::only(docs, terms, self.count)
    }
}

impl Facets {
    pub(super) fn has_hidden(&self) -> bool {
        self.docs.hidden.count != 0
    }
    #[cfg(feature = "engine")]
    pub(super) fn hide(&mut self, n: u64, row: u64) {
        self.set_hidden(n, row, true);
    }
    #[cfg(feature = "engine")]
    fn set_hidden(&mut self, n: u64, row: u64, hidden: bool) {
        self.docs.hidden.set(n, hidden);
        if row != 0 {
            self.vectors.hidden.set(row - 1, hidden);
        }
    }

    pub fn insert(&mut self, n: u64, row: Option<u64>, len: usize, fields: MemoryFilter) {
        if fields.namespace.is_none() && fields.tags.is_empty() {
            return;
        }
        self.windows.take();
        self.docs.update_fields(n, &fields, true);
        if let Some(ns) = &fields.namespace {
            self.named_terms += len;
            *self.namespace_terms.entry(ns.clone()).or_default() += len;
        }
        if let Some(g) = row {
            self.vectors.update_fields(g - 1, &fields, true);
        }
        self.metadata.insert(n, fields);
    }
    pub fn remove(&mut self, n: u64, row: Option<u64>, len: usize) {
        if let Some(fields) = self.metadata.remove(&n) {
            self.windows.take();
            self.docs.update_fields(n, &fields, false);
            if let Some(ns) = &fields.namespace {
                self.named_terms -= len;
                if self.docs.spaces.contains_key(ns) {
                    *self.namespace_terms.get_mut(ns).expect("live namespace") -= len;
                } else {
                    self.namespace_terms.remove(ns);
                }
            }
            if let Some(g) = row {
                self.vectors.update_fields(g - 1, &fields, false);
            }
        }
    }
    pub fn restricts(&self, filter: &MemoryFilter) -> bool {
        filter.namespace.is_some()
            || !filter.tags.is_empty()
            || !self.docs.spaces.is_empty()
            || self.docs.hidden.count != 0
    }
    pub fn contains(&self, n: u64, filter: &MemoryFilter) -> bool {
        self.docs.mask(n / 128, filter) & (1u128 << (n % 128)) != 0
    }

    /// Reuse a sparse intersection for point lookups on very common terms.
    /// Stop counting as soon as the intersection would be too large.
    pub(super) fn sparse_docs(&self, filter: &MemoryFilter, total: usize) -> Option<Vec<u64>> {
        if filter.namespace.is_none() && filter.tags.is_empty() {
            return None;
        }
        let Some(group) = self.docs.smallest_posting(filter) else {
            return Some(Vec::new());
        };
        let limit = (total / 64).min(256);
        let mask = |page| self.docs.mask(page, filter);
        if group.count > limit {
            group
                .page_counts(mask)
                .try_fold(limit, usize::checked_sub)?;
        }
        Some(group.matching(mask).collect())
    }
    #[cfg(feature = "engine")]
    pub fn matching_vectors(&self, index: &super::RetrievalIndex, filter: &MemoryFilter) -> usize {
        if filter.tags.is_empty() {
            let count = match &filter.namespace {
                None => index.vector_ids.len() - self.vectors.named.count,
                Some(ns) => self.vectors.spaces.get(ns).map_or(0, |b| b.count),
            };
            let hidden = self
                .vectors
                .hidden
                .page_counts(|page| self.vectors.namespace_mask(page, filter))
                .sum::<usize>();
            return count - hidden;
        }
        // Every bit of a positive tag posting belongs to a live vector.
        self.vectors.smallest_posting(filter).map_or(0, |group| {
            group
                .page_counts(|page| self.vectors.mask(page, filter))
                .sum()
        })
    }
    pub fn vector_pages(
        &self,
        index: &super::RetrievalIndex,
        filter: &MemoryFilter,
    ) -> BTreeMap<u64, u128> {
        let mask = |page: u64| {
            let bits = self.vectors.mask(page, filter);
            (bits != 0).then_some((page, bits))
        };
        // Start from the smallest requested posting bitmap. For a default-namespace
        // query with no tags, subtract the named rows from each existing vector block.
        if filter.namespace.is_none() && filter.tags.is_empty() {
            return index.vectors.pages().filter_map(mask).collect();
        }
        let Some(group) = self.vectors.smallest_posting(filter) else {
            return BTreeMap::new();
        };
        group.pages.keys().copied().filter_map(mask).collect()
    }
}
