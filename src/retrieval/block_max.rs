//! Upper bounds over aligned document-number ranges let sealed BM25 queries skip
//! whole posting slices. Strict cutoff comparisons preserve lexical tie breaking.
use super::{Posting, PostingList, RetrievalIndex, filter::LexicalScope};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::sync::{Arc, Mutex, OnceLock};

pub(super) struct Term<'a> {
    pub idf: f64,
    pub body: Option<&'a PostingList>,
    pub inherited: Option<&'a im::OrdMap<u64, usize>>,
}

const DOCS: u64 = 128;

pub(super) struct Bounds {
    page: u64,
    documents: u128,
    start: usize,
    end: usize,
    frequency: u32,
    min_length: u32,
}

pub(super) fn bounds(hits: &[Posting]) -> Vec<Bounds> {
    blocks(hits).collect()
}

fn blocks(hits: &[Posting]) -> impl Iterator<Item = Bounds> {
    let mut start = 0;
    hits.chunk_by(|a, b| a.doc / DOCS == b.doc / DOCS)
        .map(move |slice| {
            let block = Bounds {
                page: slice[0].doc / DOCS,
                documents: slice
                    .iter()
                    .fold(0, |bits, hit| bits | 1 << (hit.doc % DOCS)),
                start,
                end: start + slice.len(),
                frequency: slice.iter().map(|p| p.frequency).max().unwrap(),
                min_length: slice.iter().map(|p| p.length).min().unwrap(),
            };
            start += slice.len();
            block
        })
}

pub(super) fn bm25(idf: f64, tf: u32, length: u32, average: f64) -> f64 {
    let frequency = f64::from(tf);
    idf * (frequency * 2.2) / (frequency + 1.2 * (0.25 + 0.75 * f64::from(length) / average))
}

pub(super) fn inherited_score(idf: f64, length: usize, average: f64) -> f64 {
    0.25 * idf * 2.2 / (1.0 + 1.2 * (0.25 + 0.75 * length as f64 / average))
}

impl PostingList {
    /// Borrow aligned chunks, including the tail. A cached range is always
    /// relative to its own persistent vector leaf. Mutations invalidate the
    /// cache only on the writer's copy of this list.
    fn visit_blocks<'a>(&'a self, mut visit: impl FnMut(&Bounds, &'a [Posting])) {
        if self.hits.len() < 1024 {
            for leaf in self.hits.leaves() {
                for b in blocks(leaf) {
                    visit(&b, &leaf[b.start..b.end]);
                }
            }
        } else {
            let ranges = self
                .tail_bounds
                .get_or_init(|| std::sync::Arc::new(self.hits.leaves().flat_map(blocks).collect()));
            let mut ranges = ranges.iter();
            for leaf in self.hits.leaves().filter(|leaf| !leaf.is_empty()) {
                for b in ranges.by_ref() {
                    visit(b, &leaf[b.start..b.end]);
                    if b.end == leaf.len() {
                        break;
                    }
                }
            }
            debug_assert!(ranges.next().is_none());
        }
        for run in std::iter::successors(self.frozen.as_deref(), |r| r.previous.as_deref()) {
            let hits = run.hits.as_slice();
            for b in run.bounds.get_or_init(|| bounds(hits)) {
                visit(b, &hits[b.start..b.end]);
            }
        }
    }

    fn find(&self, doc: u64) -> Option<&Posting> {
        if let Ok(i) = self.hits.binary_search_by_key(&doc, |p| p.doc) {
            return Some(&self.hits[i]);
        }
        // Runs are immutable and sorted by document number. A positive
        // facet posting contains only live numbers, even after retraction.
        for run in std::iter::successors(self.frozen.as_deref(), |r| r.previous.as_deref()) {
            let hits = run.hits.as_slice();
            if let Ok(i) = hits.binary_search_by_key(&doc, |p| p.doc) {
                return Some(&hits[i]);
            }
        }
        None
    }
}

impl Term<'_> {
    pub fn live(&self) -> usize {
        self.body.map_or(0, |list| list.live) + self.inherited.map_or(0, |hits| hits.len())
    }

    fn contains(&self, n: u64) -> bool {
        self.inherited.is_some_and(|hits| hits.contains_key(&n))
            || self.body.is_some_and(|list| list.find(n).is_some())
    }

    /// Count a document at most once. Inheritance already excludes terms
    /// present in the body. Stale sealed postings need the live mask too.
    pub fn document_frequency(&self, index: &RetrievalIndex, scope: &LexicalScope) -> usize {
        if !scope.restricted() {
            return self.live();
        }
        if self.live() == index.count {
            return scope.count;
        }
        if let Some(selected) = &scope.selected
            && self.live() > selected.len() * 32
        {
            return selected.iter().filter(|&&n| self.contains(n)).count();
        }
        let mut count = self
            .inherited
            .into_iter()
            .flat_map(|hits| hits.keys())
            .filter(|&&n| scope.contains(n))
            .count();
        let Some(list) = self.body else { return count };
        if list.live < 1024 {
            count += list.hits.iter().filter(|p| scope.contains(p.doc)).count();
            for run in std::iter::successors(list.frozen.as_deref(), |r| r.previous.as_deref()) {
                count += run
                    .hits
                    .as_slice()
                    .iter()
                    .filter(|p| scope.contains(p.doc) && index.names.contains_key(&p.doc))
                    .count();
            }
        } else {
            list.visit_blocks(|block, _| {
                let mut bits = block.documents & scope.mask(block.page);
                if bits != 0 && scope.window().is_none() {
                    bits &= index.names.live_mask(block.page);
                }
                count += bits.count_ones() as usize;
            });
        }
        count
    }
}

pub(super) fn score_selected(terms: &[Term<'_>], docs: &[u64], avg: f64) -> HashMap<u64, f64> {
    let mut scores = HashMap::new();
    for &doc in docs {
        for term in terms {
            let score = if let Some(len) = term.inherited.and_then(|m| m.get(&doc)) {
                inherited_score(term.idf, *len, avg)
            } else if let Some(hit) = term.body.and_then(|body| body.find(doc)) {
                bm25(term.idf, hit.frequency, hit.length, avg)
            } else {
                continue;
            };
            *scores.entry(doc).or_default() += score;
        }
    }
    scores
}

// BM25 scores are positive. Keep only the lowest score / largest ID
// boundary even if every matching document ties.
#[derive(Default)]
struct Winners<'a> {
    heap: BinaryHeap<(Reverse<u64>, &'a str)>,
    cutoff: f64,
}

impl<'a> Winners<'a> {
    fn offer(&mut self, index: &'a RetrievalIndex, limit: usize, n: u64, score: f64) {
        if score < self.cutoff || score == 0.0 {
            return;
        }
        let candidate = (Reverse(score.to_bits()), &index.names[&n]);
        if self.heap.len() < limit {
            self.heap.push(candidate);
        } else if candidate < *self.heap.peek().unwrap() {
            *self.heap.peek_mut().unwrap() = candidate;
        }
        if self.heap.len() == limit {
            let (Reverse(bits), _) = *self.heap.peek().unwrap();
            self.cutoff = f64::from_bits(bits);
        }
    }

    fn sorted(self) -> Vec<(&'a str, f64)> {
        self.heap
            .into_sorted_vec()
            .into_iter()
            .map(|(Reverse(bits), id)| (id, f64::from_bits(bits)))
            .collect()
    }
}

// For a selective scope, score directly into a packed array instead of
// allocating and sorting a contribution list for every page.
fn score_window<'a>(
    index: &'a RetrievalIndex,
    terms: &[Term<'_>],
    limit: usize,
    avg: f64,
    window: &super::filter::Window,
    count: usize,
) -> Vec<(&'a str, f64)> {
    let mut scores = vec![0.0; count];
    for term in terms {
        for (&id, &len) in term.inherited.into_iter().flatten() {
            let (bits, start) = window.page(id / DOCS);
            let bit = 1u128 << (id % DOCS);
            if bits & bit != 0 {
                scores[start + (bits & (bit - 1)).count_ones() as usize] +=
                    inherited_score(term.idf, len, avg);
            }
        }
        let Some(list) = term.body else { continue };
        list.visit_blocks(|bounds, hits| {
            let (visible, start) = window.page(bounds.page);
            let mut matched = visible & bounds.documents;
            while matched != 0 {
                let earlier = (1u128 << matched.trailing_zeros()) - 1;
                let hit = hits[(bounds.documents & earlier).count_ones() as usize];
                let slot = start + (visible & earlier).count_ones() as usize;
                scores[slot] += bm25(term.idf, hit.frequency, hit.length, avg);
                matched &= matched - 1;
            }
        });
    }
    let mut best = Winners::default();
    for (doc, score) in window.matching().zip(scores) {
        best.offer(index, limit, doc, score);
    }
    best.sorted()
}

// Only cache individual, dense body terms. Different questions can share
// the same column. The corpus statistics are part of the key, inheritance
// is added separately, and the query must still apply its own live masks.
type ScoreKey = (Arc<str>, u64, u64);
type Column = Arc<OnceLock<Vec<f64>>>;
type Columns = lru::LruCache<ScoreKey, Column>;

#[derive(Default, Clone)]
pub(super) struct BodyScores(OnceLock<Arc<Mutex<Columns>>>);

impl BodyScores {
    pub fn clear(&mut self) {
        self.0.take();
    }

    fn repeated(&self, list: &PostingList, idf: f64, avg: f64, size: usize) -> Option<Column> {
        if list.live < size / 5 || size < 4096 {
            return None;
        }
        let columns = self.0.get_or_init(|| {
            let capacity = ((16 << 20) / (size * size_of::<f64>())).clamp(1, 128);
            Arc::new(Mutex::new(lru::LruCache::new(capacity.try_into().unwrap())))
        });
        let key = (list.term.clone(), idf.to_bits(), avg.to_bits());
        let mut guard = columns.lock().unwrap();
        if let Some(column) = guard.get(&key) {
            return Some(column.clone());
        }
        // A one-off query does not allocate a dense column. Subsequent
        // readers can initialize one together outside the LRU lock.
        guard.put(key, Column::default());
        None
    }
}

impl PostingList {
    fn accumulate(&self, scores: &mut [f64], idf: f64, avg: f64) {
        let mut add = |hits: &[Posting]| {
            for hit in hits {
                scores[hit.doc as usize] += bm25(idf, hit.frequency, hit.length, avg);
            }
        };
        for leaf in self.hits.leaves() {
            add(leaf);
        }
        for run in std::iter::successors(self.frozen.as_deref(), |r| r.previous.as_deref()) {
            add(run.hits.as_slice());
        }
    }
}

// For broad queries with many overlapping terms, a single pass in query
// order is cheaper than constructing a list of contributions for each page.
// Document numbers are never recycled, so stale hits can be masked once at
// the end. Bound scratch space per reader, including on churn-heavy stores.
fn score_dense<'a>(
    index: &'a RetrievalIndex,
    terms: &[Term<'_>],
    limit: usize,
    avg: f64,
    scope: &LexicalScope,
) -> Vec<(&'a str, f64)> {
    index
        .names
        .prepare_scan(index.next_doc, index.next_doc.div_ceil(DOCS) as usize);
    let mut scores = vec![0.0; index.next_doc as usize];
    for term in terms {
        for (&id, &len) in term.inherited.into_iter().flatten() {
            scores[id as usize] += inherited_score(term.idf, len, avg);
        }
        let Some(list) = term.body else { continue };
        if let Some(cell) = index
            .body_scores
            .repeated(list, term.idf, avg, scores.len())
        {
            let column = cell.get_or_init(|| {
                let mut values = vec![0.0; scores.len()];
                list.accumulate(&mut values, term.idf, avg);
                values
            });
            for (score, value) in scores.iter_mut().zip(column.iter()) {
                *score += value;
            }
        } else {
            list.accumulate(&mut scores, term.idf, avg);
        }
    }
    let mut best = Winners::default();
    for (page, chunk) in scores.chunks(DOCS as usize).enumerate() {
        let start = page as u64 * DOCS;
        let mut live = scope.mask(page as u64) & index.names.live_mask(page as u64);
        if live == u128::MAX {
            for (slot, &score) in chunk.iter().enumerate() {
                best.offer(index, limit, start + slot as u64, score);
            }
        } else {
            while live != 0 {
                let slot = live.trailing_zeros();
                live &= live - 1;
                best.offer(index, limit, start + u64::from(slot), chunk[slot as usize]);
            }
        }
    }
    best.sorted()
}

enum Contribution<'a> {
    Point(u64, f64),
    Slice(&'a [Posting], f64, u128),
}

#[derive(Default)]
struct Page<'a> {
    upper: f64,
    parts: Vec<Contribution<'a>>,
}

pub(super) fn use_dense(index: &RetrievalIndex, terms: &[Term<'_>], scope: &LexicalScope) -> bool {
    // At most eight MiB of scores. Neither a long retired prefix nor a few
    // rare words should trigger a full allocation or scan.
    index.next_doc <= 1 << 20
        && index.next_doc / 4 <= scope.count as u64
        && terms.iter().map(|t| t.live()).sum::<usize>() as u64 >= (index.next_doc / 4).max(64)
}

pub(super) fn search<'a>(
    index: &'a RetrievalIndex,
    terms: &[Term<'_>],
    limit: usize,
    avg: f64,
    scope: &LexicalScope,
) -> Vec<(&'a str, f64)> {
    if let Some(window) = scope.window()
        && scope.count <= index.count / 8
    {
        return score_window(index, terms, limit, avg, window, scope.count);
    }
    if use_dense(index, terms, scope) {
        return score_dense(index, terms, limit, avg, scope);
    }
    let mut pages = BTreeMap::<u64, Page>::new();
    for term in terms {
        for (&id, &len) in term.inherited.into_iter().flatten() {
            if !scope.contains(id) {
                continue;
            }
            let score = inherited_score(term.idf, len, avg);
            let page = pages.entry(id / DOCS).or_default();
            page.upper += score;
            page.parts.push(Contribution::Point(id, score));
        }
        let Some(body) = term.body else {
            continue;
        };
        // Mutable vector leaves and immutable runs are both ordered slices.
        // Keep contributions in query order for bit-identical accumulation.
        body.visit_blocks(|block, hits| {
            if block.documents & scope.mask(block.page) == 0 {
                return;
            }
            let page = pages.entry(block.page).or_default();
            page.upper += bm25(term.idf, block.frequency, block.min_length, avg);
            page.parts
                .push(Contribution::Slice(hits, term.idf, block.documents));
        });
    }
    let mut order: Vec<_> = pages.into_iter().collect();
    order.sort_unstable_by(|a, b| b.1.upper.total_cmp(&a.1.upper));
    let mut best = Winners::default();
    for (number, page) in order {
        if page.upper < best.cutoff {
            break;
        }
        let visible = scope.mask(number) & index.names.live_mask(number);
        if visible == 0 {
            continue;
        }
        let mut scores = [0.0; DOCS as usize];
        let mut touched = 0u128;
        for part in page.parts {
            match part {
                Contribution::Point(id, score) => {
                    let slot = id % DOCS;
                    scores[slot as usize] += score;
                    touched |= 1 << slot;
                }
                Contribution::Slice(hits, idf, docs) => {
                    let mut matched = visible & docs;
                    touched |= matched;
                    if matched.count_ones() as usize * 4 < hits.len() {
                        // Each set bit corresponds to one hit, even for
                        // retired rows. Rank within the original slice.
                        while matched != 0 {
                            let slot = matched.trailing_zeros();
                            let rank = (docs & ((1u128 << slot) - 1)).count_ones();
                            let hit = hits[rank as usize];
                            scores[slot as usize] += bm25(idf, hit.frequency, hit.length, avg);
                            matched &= matched - 1;
                        }
                    } else {
                        for hit in hits {
                            scores[(hit.doc % DOCS) as usize] +=
                                bm25(idf, hit.frequency, hit.length, avg);
                        }
                    }
                }
            }
        }
        touched &= visible;
        while touched != 0 {
            let slot = touched.trailing_zeros();
            touched &= touched - 1;
            best.offer(
                index,
                limit,
                number * DOCS + u64::from(slot),
                scores[slot as usize],
            );
        }
    }
    best.sorted()
}

#[cfg(test)]
mod tests {
    use crate::{Memory, Mutation, Options, Store};

    #[test]
    fn large_mutable_and_frozen_postings_match_literal_bm25_under_edits() -> crate::Result<()> {
        use crate::{MemoryFilter, MemoryMeta, RetrievalIndex};
        let row = |i: usize| {
            let id = format!("id-{:05}", i * 2713 % 65537);
            Memory {
                key: format!("k/{i}"),
                id,
                body: format!(
                    "common {} {}",
                    "apple ".repeat(i % 4),
                    "pear ".repeat(i % 7)
                ),
                ..Default::default()
            }
            .with_metadata(MemoryMeta {
                namespace: i.is_multiple_of(5).then(|| "team".into()),
                tags: [(11, "regular"), (400, "sparse"), (17, "hidden")]
                    .into_iter()
                    .filter(|(step, _)| i.is_multiple_of(*step))
                    .map(|(_, t)| t.to_owned())
                    .collect(),
                ..Default::default()
            })
        };
        // This reference derives statistics and term frequencies from literal
        // text only. It never uses the production postings or bitmap selection.
        let check = |index: &RetrievalIndex, live: &[Memory], hide: bool| -> crate::Result<()> {
            let mut view = std::sync::Arc::new(index.clone());
            if hide {
                RetrievalIndex::exclude_tag(&mut view, "hidden");
            }
            for (ns, tag) in [
                (None, None),
                (Some("team"), None),
                (None, Some("regular")),
                (None, Some("sparse")),
                (Some("team"), Some("regular")),
            ] {
                let filter = MemoryFilter {
                    namespace: ns.map(str::to_owned),
                    tags: tag.into_iter().map(str::to_owned).collect(),
                };
                let rows = live
                    .iter()
                    .filter(|m| {
                        let meta = m.meta.as_ref().unwrap();
                        meta.namespace == filter.namespace
                            && !(hide && meta.tags.iter().any(|t| t == "hidden"))
                            && filter.tags.iter().all(|t| meta.tags.contains(t))
                    })
                    .map(|m| (m.id.as_str(), m.body.split_whitespace().collect::<Vec<_>>()))
                    .collect::<Vec<_>>();
                let avg =
                    rows.iter().map(|(_, w)| w.len()).sum::<usize>() as f64 / rows.len() as f64;
                let scope = view.lexical_scope(&filter);
                assert_eq!(scope.count, rows.len());
                for query in ["common", "pear common apple", "apple pear"] {
                    let terms = query
                        .split_whitespace()
                        .map(|term| {
                            let df = rows
                                .iter()
                                .filter(|(_, words)| words.contains(&term))
                                .count();
                            let weight =
                                (((rows.len() - df) as f64 + 0.5) / (df as f64 + 0.5)).ln();
                            (term, if weight > 0.0 { weight } else { 1e-6 })
                        })
                        .collect::<Vec<_>>();
                    let mut expected = Vec::new();
                    for (id, words) in &rows {
                        let mut score = 0.0;
                        for &(term, idf) in &terms {
                            let tf = words.iter().filter(|&&w| w == term).count() as f64;
                            score += idf * (tf * 2.2)
                                / (tf + 1.2 * (0.25 + 0.75 * words.len() as f64 / avg));
                        }
                        if score > 0.0 {
                            expected.push((*id, score));
                        }
                    }
                    expected.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
                    for k in [1, 21, 10000] {
                        let actual = view.lexical_scores_matching(query, k, &scope)?;
                        assert_eq!(
                            actual,
                            expected[..k.min(expected.len())],
                            "{query} {filter:?}"
                        );
                    }
                }
            }
            Ok(())
        };
        let dir = tempfile::tempdir()?;
        let mut store = Store::open(dir.path(), Options::default())?;
        let mut live: Vec<_> = (0..6400).map(row).collect();
        store.apply(
            &live[..3100]
                .iter()
                .cloned()
                .map(Mutation::Put)
                .collect::<Vec<_>>(),
        )?;
        store.compact_vectors()?;
        store.apply(
            &live[3100..]
                .iter()
                .cloned()
                .map(Mutation::Put)
                .collect::<Vec<_>>(),
        )?;
        let old = store.index.retrieval.clone();
        // Warm both caches on the original instance before the writer forks it.
        for _ in 0..3 {
            for tags in [vec![], vec!["regular".to_owned()]] {
                let scope = old.lexical_scope(&MemoryFilter {
                    namespace: None,
                    tags,
                });
                old.lexical_scores_matching("pear common apple", 21, &scope)?;
            }
        }
        assert!(old.body_scores.0.get().is_some());
        check(&old, &live, false)?;
        check(&old, &live, true)?;
        let mut changes = live
            .iter()
            .step_by(23)
            .map(|m| Mutation::Retract {
                key: m.key.clone(),
                expected_id: m.id.clone(),
            })
            .collect::<Vec<_>>();
        let extra: Vec<_> = (6400..6650).map(row).collect();
        changes.extend(extra.iter().cloned().map(Mutation::Put));
        store.apply(&changes)?;
        check(&old, &live, false)?;
        check(&old, &live, true)?;
        live = live
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !i.is_multiple_of(23))
            .map(|(_, m)| m)
            .collect();
        live.extend(extra);
        check(&store.index.retrieval, &live, false)?;
        check(&store.index.retrieval, &live, true)?;
        // A sparse document-number space must take the bounded page path.
        let mut sparse = (*store.index.retrieval).clone();
        sparse.next_doc = 1 << 26;
        check(&sparse, &live, false)?;
        store.compact_vectors()?;
        drop(store);
        let reopened = Store::open(dir.path(), Options::default())?;
        check(&reopened.index.retrieval, &live, false)?;
        check(&reopened.index.retrieval, &live, true)
    }

    #[test]
    fn scoped_bm25_matches_independent_corpora_across_seals_and_retirements() -> crate::Result<()> {
        let dir = tempfile::tempdir()?;
        let options = Options {
            segment_bytes: 256,
            ..Default::default()
        };
        let mut store = Store::open(dir.path(), options.clone())?;
        let rows: Vec<_> = (0..2560)
            .map(|i| {
                let id = format!("note{i:04}");
                let mut tags = Vec::new();
                if i % 3 != 0 {
                    tags.push("work".into());
                }
                if i % 7 == 0 {
                    tags.push("project".into());
                }
                if i % 5 == 0 {
                    tags.push("preference".into());
                }
                Memory {
                    id: id.clone(),
                    key: id,
                    body: format!(
                        "popular {} {} {}",
                        "orchard ".repeat(i % 4),
                        if i % 11 == 0 { "harbor" } else { "field" },
                        "mail ".repeat(i % 13)
                    ),
                    ..Default::default()
                }
                .with_metadata(crate::MemoryMeta {
                    namespace: (i % 2 == 0).then(|| "mine".into()),
                    tags,
                    timestamp_ms: Some(i as i64),
                    ..Default::default()
                })
            })
            .collect();
        let check = |store: &Store, retired: bool| -> crate::Result<()> {
            for namespace in [None, Some("mine")] {
                for tags in [vec![], vec!["work"], vec!["work", "project"]] {
                    let filter = crate::MemoryFilter {
                        namespace: namespace.map(str::to_owned),
                        tags: tags.into_iter().map(str::to_owned).collect(),
                    };
                    let mut view = store.index.retrieval.clone();
                    crate::RetrievalIndex::exclude_tag(&mut view, "preference");
                    #[cfg(feature = "engine")]
                    let view = view.for_query(
                        &crate::engine::QueryContext {
                            filter: filter.clone(),
                            as_of_ms: Some(1850),
                            ..Default::default()
                        },
                        None,
                    );
                    let mut reference = crate::RetrievalIndex::default();
                    for (i, m) in rows.iter().enumerate() {
                        let meta = m.meta.as_deref().unwrap();
                        if (retired && i % 17 == 0)
                            || i % 5 == 0
                            || (cfg!(feature = "engine") && i > 1850)
                            || meta.namespace != filter.namespace
                            || !filter.tags.iter().all(|t| meta.tags.contains(t))
                        {
                            continue;
                        }
                        reference.insert(&m.id, &m.key, &m.body, None);
                    }
                    let scope = view.lexical_scope(&filter);
                    assert_eq!(
                        (scope.count, scope.terms),
                        (reference.count, reference.total_terms)
                    );
                    for query in ["popular", "orchard harbor", "field mail harbor popular"] {
                        for k in [1, 37, 3000] {
                            let actual = view.lexical_scores_matching(query, k, &scope)?;
                            let expected = reference.lexical_scores(query, k)?;
                            assert_eq!(
                                actual, expected,
                                "query={query} filter={filter:?} retired={retired} k={k}"
                            );
                        }
                    }
                }
            }
            Ok(())
        };
        store.apply(&rows.iter().cloned().map(Mutation::Put).collect::<Vec<_>>())?;
        check(&store, false)?;
        store.apply(
            &rows
                .iter()
                .step_by(17)
                .map(|m| Mutation::Retract {
                    key: m.key.clone(),
                    expected_id: m.id.clone(),
                })
                .collect::<Vec<_>>(),
        )?;
        check(&store, true)?;
        drop(store);
        check(&Store::open(dir.path(), options)?, true)
    }

    #[test]
    fn sparse_point_scores_match_scans_for_live_and_sealed_terms() -> crate::Result<()> {
        let dir = tempfile::tempdir()?;
        let options = Options {
            segment_bytes: 64,
            ..Default::default()
        };
        let mut store = Store::open(dir.path(), options.clone())?;
        let turn = |n: usize| {
            let id = format!("D:{n}");
            let body = match n {
                7 => "Orchid popular",
                8 => "popular popular",
                512 => "common rare",
                _ => "popular common",
            };
            let mut item = Memory {
                id: id.clone(),
                key: id,
                body: body.into(),
                ..Default::default()
            };
            if matches!(n, 7 | 8 | 512 | 2047 | 2400) {
                item = item.with_metadata(crate::MemoryMeta {
                    tags: vec!["rare".into()],
                    ..Default::default()
                });
            }
            Mutation::Put(item)
        };
        let check = |store: &Store| -> crate::Result<()> {
            let filter = crate::MemoryFilter {
                tags: vec!["rare".into()],
                ..Default::default()
            };
            let view = crate::RetrievalIndex::visible_context(
                std::borrow::Cow::Borrowed(store.index.retrieval.as_ref()),
                &filter,
            );
            let mut scan_scope = view.lexical_scope(&filter);
            let point_scope = view.lexical_scope(&filter);
            assert!(scan_scope.selected.take().is_some());
            for q in ["popular", "popular common", "popular orchid", "rare common"] {
                for k in [1, 3, 10] {
                    let scan = view.lexical_scores_matching(q, k, &scan_scope)?;
                    assert!(!scan.is_empty());
                    assert_eq!(view.lexical_scores_matching(q, k, &point_scope)?, scan);
                    assert_eq!(
                        view.lexical_filtered(q, k, &filter)?,
                        scan.iter().map(|p| p.0).collect::<Vec<_>>()
                    );
                }
            }
            Ok(())
        };
        store.apply(&(0..2400).map(turn).collect::<Vec<_>>())?;
        check(&store)?;
        store.apply(&[
            turn(2400),
            Mutation::Retract {
                key: "D:2047".into(),
                expected_id: "D:2047".into(),
            },
        ])?;
        check(&store)?;
        drop(store);
        check(&Store::open(dir.path(), options)?)
    }

    #[test]
    fn sealed_bounds_match_exhaustive_scoring_after_retractions_and_ties() {
        let dir = tempfile::tempdir().unwrap();
        let options = Options {
            segment_bytes: 128,
            ..Default::default()
        };
        let mut store = Store::open(dir.path(), options).unwrap();
        let mut reference = crate::RetrievalIndex::default();
        let ops: Vec<_> = (0..3072)
            .map(|i| {
                let id = format!("d{i}");
                let body = format!(
                    "popular {} {}",
                    "red ".repeat(i % 4),
                    if i < 12 { "unique" } else { "common" }
                );
                reference.insert(&id, &id, &body, None);
                Mutation::Put(Memory {
                    meta: None,
                    key: id.clone(),
                    id,
                    body,
                    source: String::new(),
                })
            })
            .collect();
        store.apply(&ops).unwrap();
        for n in [0, 2, 11] {
            let id = format!("d{n}");
            reference.remove(&id);
            store
                .apply(&[Mutation::Retract {
                    key: id.clone(),
                    expected_id: id,
                }])
                .unwrap();
        }
        assert!(
            store
                .index
                .retrieval
                .postings
                .values()
                .any(|p| p.frozen.as_ref().is_some_and(|r| r.total >= 2048))
        );
        for q in [
            "popular unique red",
            "popular common",
            "red popular",
            "red red",
        ] {
            for k in [1, 8, 100] {
                assert_eq!(
                    store.index.retrieval.lexical_scores(q, k).unwrap(),
                    reference.lexical_scores(q, k).unwrap()
                );
            }
        }
    }
}
