//! Graph Beta. Read-only projection of the current originals and the last published sidecar.
use super::{Snapshot, Summary, rollup::topic, visible_source};
use crate::engine::{MemoryEngine, QueryContext};
use crate::{Error, Result, RetrievalIndex, storage::Heads};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[derive(Debug, Serialize)]
pub struct GraphPage {
    pub revision: u64,
    pub distilled_through_revision: u64,
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
    pub next_after: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GraphNode {
    Topic {
        id: String,
        label: String,
    },
    Entity {
        id: String,
        label: String,
    },
    Memory {
        id: String,
        memory_id: String,
        key: String,
        body: String,
    },
}

/// A facet was derived from these sources. This does not assert causality.
#[derive(Debug, Serialize)]
pub struct GraphEdge {
    pub from: String,
    pub to: String,
    pub source_ids: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct RelatedMemory {
    pub id: String,
    pub key: String,
    pub body: String,
    pub reasons: Vec<RelationReason>,
}

#[derive(Debug, Serialize)]
pub struct RelationReason {
    pub node_id: String,
    pub source_ids: Vec<String>,
}

struct View<'a> {
    side: Snapshot,
    raw: Arc<RetrievalIndex>,
    heads: Heads,
    revision: u64,
    context: &'a QueryContext,
    date: Option<String>,
}

impl<'a> View<'a> {
    fn new(engine: &MemoryEngine, context: &'a QueryContext, limit: usize) -> Result<Self> {
        if !engine.graph_enabled() {
            return Err(Error::InvalidQuery(
                "Graph Beta is disabled. Enable it per engine or set MEMORYH_GRAPH=1 before loading models".into(),
            ));
        }
        if !(1..=100).contains(&limit) {
            return Err(Error::InvalidQuery(
                "limit must be between 1 and 100".into(),
            ));
        }
        let side = engine
            .distilled
            .as_ref()
            .map(|d| d.snapshot())
            .unwrap_or_default();
        let (raw, _, heads, cursor) = engine.store.retrieval_directories()?;
        Ok(Self {
            side,
            raw,
            heads,
            revision: cursor.revision(),
            context,
            date: context.cutoff_date().map(|d| d.to_string()),
        })
    }

    // Check the entire citation set before exposing even a label or a cursor.
    fn visible(&self, id: &str) -> Option<&Summary> {
        let s = self.side.entries.get(id)?;
        let meta = &s.meta;
        (meta.through_revision <= self.revision
            && meta.valid_on(self.date.as_deref())
            && meta
                .source_ids
                .iter()
                .enumerate()
                .all(|(i, (key, source))| {
                    self.heads.get(key) == Some(source)
                        && visible_source(
                            self.context,
                            &self.raw,
                            source,
                            meta.source_days.get(i).copied().flatten(),
                        )
                }))
        .then_some(s)
    }

    fn summaries(&self, memory: &str) -> impl Iterator<Item = &Summary> {
        self.side
            .by_source
            .as_ref()
            .and_then(|index| index.get(memory))
            .into_iter()
            .flatten()
            .filter_map(|id| self.visible(id))
    }

    fn facets(&self, memory: &str) -> BTreeMap<String, &Summary> {
        let mut result = BTreeMap::new();
        for s in self.summaries(memory) {
            for name in &s.meta.topics {
                result.entry(format!("topic:{}", topic(name))).or_insert(s);
            }
            for name in &s.meta.entities {
                result.entry(format!("entity:{}", topic(name))).or_insert(s);
            }
        }
        result
    }

    fn members(&self, facet: &str) -> impl Iterator<Item = (&str, &Summary)> {
        let group = match facet.split_once(':') {
            Some(("topic", name)) => self.side.by_topic.get(name),
            Some(("entity", name)) => self.side.by_entity.get(name),
            _ => None,
        };
        group
            .into_iter()
            .flatten()
            .filter_map(|id| self.visible(id))
            .flat_map(|s| {
                s.meta
                    .source_ids
                    .iter()
                    .map(move |(_, id)| (id.as_str(), s))
            })
    }
}

fn sources(s: &Summary) -> impl Iterator<Item = &String> {
    s.meta.source_ids.iter().map(|(_, id)| id)
}

impl MemoryEngine {
    /// Whether this engine accepts Graph Beta queries. Independent of derived views.
    pub fn graph_enabled(&self) -> bool {
        self.models.graph
    }

    /// **Beta**. Browse topics, entities and ungrouped originals, or expand a returned node.
    /// Opt in with [crate::engine::EngineModels::with_graph] or MEMORYH_GRAPH=1.
    /// Limit counts primary entries, excluding an expansion's center and root examples.
    pub fn graph(
        &self,
        node_id: Option<&str>,
        after: &str,
        limit: usize,
        context: &QueryContext,
    ) -> Result<GraphPage> {
        let view = View::new(self, context, limit)?;
        // Keep facets ahead of ungrouped records, with stable ordering inside each group.
        let order = |id: String| (id.starts_with("memory:"), id);
        let cursor = order(after.to_owned());
        let mut page = BTreeMap::new();
        let mut more = false;
        let mut offer = |id: String, edge: Option<GraphEdge>| {
            let key = order(id);
            if key > cursor {
                page.entry(key).or_insert(edge);
                if page.len() > limit {
                    page.pop_last();
                    more = true;
                }
            }
            more
        };
        let edge = |facet: &str, id: &str, summary: &Summary| GraphEdge {
            from: facet.to_owned(),
            to: format!("memory:{id}"),
            source_ids: sources(summary).cloned().collect(),
        };
        let mut ids = BTreeSet::new();
        match node_id {
            None => {
                let topics = view.side.by_topic.keys().map(|s| format!("topic:{s}"));
                let entities = view.side.by_entity.keys().map(|s| format!("entity:{s}"));
                let mut overflow = false;
                if !cursor.0 {
                    for facet in topics.chain(entities).filter(|id| id.as_str() > after) {
                        let first = view.members(&facet).next();
                        if let Some((id, s)) = first {
                            let example = edge(&facet, id, s);
                            overflow = offer(facet, Some(example));
                        }
                    }
                }
                // A full page with another visible facet has no room for
                // ungrouped originals. Avoid walking the raw index in this case.
                if !overflow {
                    for id in view.raw.live_ids() {
                        if visible_source(context, &view.raw, id, None)
                            && !view
                                .summaries(id)
                                .any(|s| !s.meta.topics.is_empty() || !s.meta.entities.is_empty())
                        {
                            offer(format!("memory:{id}"), None);
                        }
                    }
                }
            }
            Some(node) if node.starts_with("memory:") => {
                let id = &node["memory:".len()..];
                if visible_source(context, &view.raw, id, None) {
                    for (facet, s) in view.facets(id) {
                        offer(facet.clone(), Some(edge(&facet, id, s)));
                    }
                    // An ungrouped memory is itself a valid leaf.
                    ids.insert(node.to_owned());
                }
            }
            Some(node) => {
                for (id, s) in view.members(node) {
                    let link = edge(node, id, s);
                    offer(link.to.clone(), Some(link));
                }
            }
        }
        let next_after = more.then(|| page.last_key_value().unwrap().0.1.clone());
        let mut edges = Vec::new();
        for ((_, id), link) in page {
            ids.insert(id);
            if let Some(link) = link {
                ids.insert(link.from.clone());
                ids.insert(link.to.clone());
                edges.push(link);
            }
        }
        let mut nodes = Vec::new();
        let mut memories = Vec::new();
        for id in ids {
            if let Some(label) = id.strip_prefix("topic:") {
                nodes.push(GraphNode::Topic {
                    label: label.to_owned(),
                    id,
                });
            } else if let Some(label) = id.strip_prefix("entity:") {
                nodes.push(GraphNode::Entity {
                    label: label.to_owned(),
                    id,
                });
            } else if let Some(memory) = id.strip_prefix("memory:") {
                memories.push(memory.to_owned());
            }
        }
        for r in self.store.recalled_records(&memories)? {
            nodes.push(GraphNode::Memory {
                id: format!("memory:{}", r.memory.id),
                memory_id: r.memory.id,
                key: r.memory.key,
                body: r.memory.body,
            });
        }
        Ok(GraphPage {
            revision: view.revision,
            distilled_through_revision: view.side.through_revision,
            nodes,
            edges,
            next_after,
        })
    }

    /// **Beta**. Rank originals by distinct shared facets. Each reason carries one complete
    /// visible citation set for each endpoint, never an inferred causal relation.
    pub fn related(
        &self,
        memory_id: &str,
        limit: usize,
        context: &QueryContext,
    ) -> Result<Vec<RelatedMemory>> {
        let view = View::new(self, context, limit)?;
        let facets = view.facets(memory_id);
        // Count each facet once per neighbor. Allocate the evidence only for
        // the winners, even if a common topic has thousands of members.
        let mut counts = std::collections::HashMap::<&str, (usize, usize)>::new();
        for (i, facet) in facets.keys().enumerate() {
            for (other, _) in view.members(facet) {
                if other != memory_id {
                    let (count, last) = counts.entry(other).or_default();
                    if *last != i + 1 {
                        *count += 1;
                        *last = i + 1;
                    }
                }
            }
        }
        let mut ranked: Vec<_> = counts
            .into_iter()
            .map(|(id, (count, _))| (std::cmp::Reverse(count), id))
            .collect();
        if ranked.len() > limit {
            ranked.select_nth_unstable(limit);
            ranked.truncate(limit);
        }
        ranked.sort_unstable();
        let ids = ranked
            .into_iter()
            .map(|(_, id)| id.to_owned())
            .collect::<Vec<_>>();
        Ok(self
            .store
            .recalled_records(&ids)?
            .into_iter()
            .map(|r| {
                let reasons = view
                    .facets(&r.memory.id)
                    .into_iter()
                    .filter_map(|(node_id, right)| {
                        let left = facets.get(&node_id)?;
                        let ids = sources(left).chain(sources(right)).collect::<BTreeSet<_>>();
                        Some(RelationReason {
                            node_id,
                            source_ids: ids.into_iter().cloned().collect(),
                        })
                    })
                    .collect();
                RelatedMemory {
                    reasons,
                    id: r.memory.id,
                    key: r.memory.key,
                    body: r.memory.body,
                }
            })
            .collect())
    }
}
