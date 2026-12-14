//! Upper bounds over aligned document-number ranges let sealed BM25 queries skip
//! whole posting slices. Strict cutoff comparisons preserve lexical tie breaking.
use super::{Posting, PostingList, RetrievalIndex, filter::LexicalScope};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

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
    let mut result = Vec::new();
    let mut start = 0;
    for slice in hits.chunk_by(|a, b| a.doc / DOCS == b.doc / DOCS) {
        result.push(Bounds {
            page: slice[0].doc / DOCS,
            documents: slice
                .iter()
                .fold(0, |bits, hit| bits | 1 << (hit.doc % DOCS)),
            start,
            end: start + slice.len(),
            frequency: slice.iter().map(|p| p.frequency).max().unwrap(),
            min_length: slice.iter().map(|p| p.length).min().unwrap(),
        });
        start += slice.len();
    }
    result
}

pub(super) fn bm25(idf: f64, tf: u32, length: u32, average: f64) -> f64 {
    let frequency = f64::from(tf);
    idf * (frequency * 2.2) / (frequency + 1.2 * (0.25 + 0.75 * f64::from(length) / average))
}

pub(super) fn inherited_score(idf: f64, length: usize, average: f64) -> f64 {
    0.25 * idf * 2.2 / (1.0 + 1.2 * (0.25 + 0.75 * length as f64 / average))
}

impl PostingList {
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
        count += list.hits.iter().filter(|p| scope.contains(p.doc)).count();
        for run in std::iter::successors(list.frozen.as_deref(), |r| r.previous.as_deref()) {
            let hits = run.hits.as_slice();
            if hits.len() < 2048 {
                count += hits
                    .iter()
                    .filter(|p| scope.contains(p.doc) && index.names.contains_key(&p.doc))
                    .count();
            } else {
                for block in run.bounds.get_or_init(|| bounds(hits)) {
                    let bits = block.documents & scope.mask(block.page);
                    if bits != 0 {
                        count += (bits & index.names.live_mask(block.page)).count_ones() as usize;
                    }
                }
            }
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

enum Contribution<'a> {
    Point(u64, f64),
    Slice(&'a [Posting], f64, bool),
}

#[derive(Default)]
struct Page<'a> {
    upper: f64,
    parts: Vec<Contribution<'a>>,
}

pub(super) fn search(
    index: &RetrievalIndex,
    terms: &[Term<'_>],
    limit: usize,
    avg: f64,
    scope: &LexicalScope,
) -> HashMap<u64, f64> {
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
        for hit in &body.hits {
            if !scope.contains(hit.doc) {
                continue;
            }
            let score = bm25(term.idf, hit.frequency, hit.length, avg);
            let page = pages.entry(hit.doc / DOCS).or_default();
            page.upper += score;
            page.parts.push(Contribution::Point(hit.doc, score));
        }
        let retired = body.live < body.hits.len() + body.frozen.as_ref().map_or(0, |r| r.total);
        for run in std::iter::successors(body.frozen.as_deref(), |r| r.previous.as_deref()) {
            let hits = run.hits.as_slice();
            for block in run.bounds.get_or_init(|| bounds(hits)) {
                if block.documents & scope.mask(block.page) == 0 {
                    continue;
                }
                let page = pages.entry(block.page).or_default();
                page.upper += bm25(term.idf, block.frequency, block.min_length, avg);
                page.parts.push(Contribution::Slice(
                    &hits[block.start..block.end],
                    term.idf,
                    retired,
                ));
            }
        }
    }
    let mut order: Vec<_> = pages.into_values().collect();
    order.sort_unstable_by(|a, b| b.upper.total_cmp(&a.upper));
    let mut best = BinaryHeap::<Reverse<u64>>::new();
    let mut winners = HashMap::new();
    let cutoff = |heap: &BinaryHeap<Reverse<u64>>| {
        heap.peek()
            .filter(|_| heap.len() == limit)
            .map_or(0., |v| f64::from_bits(v.0))
    };
    for page in order {
        if page.upper < cutoff(&best) {
            break;
        }
        let mut scores = HashMap::<u64, f64>::new();
        for part in page.parts {
            match part {
                Contribution::Point(id, score) => {
                    *scores.entry(id).or_default() += score;
                }
                Contribution::Slice(hits, idf, retired) => {
                    for hit in hits {
                        if scope.contains(hit.doc)
                            && (!retired || index.names.contains_key(&hit.doc))
                        {
                            *scores.entry(hit.doc).or_default() +=
                                bm25(idf, hit.frequency, hit.length, avg);
                        }
                    }
                }
            }
        }
        for (id, score) in scores {
            if score >= cutoff(&best) {
                best.push(Reverse(score.to_bits()));
                if best.len() > limit {
                    best.pop();
                }
                winners.insert(id, score);
            }
        }
    }
    winners
}

#[cfg(test)]
mod tests {
    use crate::{Memory, Mutation, Options, Store};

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
