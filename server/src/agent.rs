//! High-level tools for agent hosts. Ordinary tags keep the context convention
//! usable from every binding. Retry identity is scoped to the MCP directory.
use crate::retry::{Precondition, Request, Reservation};
use crate::service::{Server, opt_bool, opt_str, opt_u64, req_str, resolve_namespace};
use memoryh::{Error, Memory, Mutation, Record};
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;

const PREFERENCE: &str = "preference";
const PROJECT: &str = "project:";

fn context_tag(key: &str) -> Option<String> {
    if key
        .strip_prefix("personal.preference.")
        .or_else(|| key.strip_prefix("prefs."))
        .is_some_and(|name| !name.is_empty())
    {
        return Some(PREFERENCE.into());
    }
    let (project, name) = key.strip_prefix("project.")?.split_once('.')?;
    (!project.is_empty() && !name.is_empty()).then(|| format!("{PROJECT}{project}"))
}

pub(super) fn ensure_context_tag(memory: &mut Memory) {
    if let Some(tag) = context_tag(&memory.key) {
        let tags = &mut memory.meta.get_or_insert_with(Default::default).tags;
        if !tags.contains(&tag) {
            tags.push(tag);
        }
    }
}

fn same_fact(current: &Memory, next: &Memory) -> bool {
    if current.body != next.body || current.source != next.source {
        return false;
    }
    // Tags are a set, while entity order can affect context inheritance.
    let normalized = |m: &Memory| {
        let mut meta = m.meta.as_deref().cloned().unwrap_or_default();
        meta.tags.sort_unstable();
        meta.tags.dedup();
        meta
    };
    normalized(current) == normalized(next)
}

fn outcome(key: &str, plan: &Reservation, revision: u64) -> Value {
    if plan.unchanged {
        json!({"status":"unchanged", "key":key, "id":plan.id, "revision":revision})
    } else if let Some(old) = &plan.before {
        json!({"status":"replaced","key":key,"id":plan.id,"revision":revision,"supersedes":old})
    } else {
        json!({"status":"created","key":key,"id":plan.id,"revision":revision})
    }
}

impl Server {
    fn matches_active_fact(
        &self,
        args: &Map<String, Value>,
        key: &str,
        namespace: Option<&str>,
        current: Option<&Record>,
    ) -> Result<Option<Value>, String> {
        let Some(head) = current else {
            return Ok(None);
        };
        if args.get("key").and_then(Value::as_str) != Some(key)
            || head.memory.key != key
            || head
                .memory
                .meta
                .as_ref()
                .and_then(|m| m.namespace.as_deref())
                != namespace
        {
            return Ok(None);
        }
        let mut candidate = self.build_memory(args, Some(&head.memory))?;
        ensure_context_tag(&mut candidate);
        Ok(same_fact(&head.memory, &candidate).then(|| {
            json!({
                "status": "unchanged",
                "key": key,
                "id": head.memory.id,
                "revision": head.revision,
            })
        }))
    }

    fn replay(
        &self,
        args: &Map<String, Value>,
        expected_key: &str,
        plan: &Reservation,
        explicit: bool,
    ) -> Result<Option<Value>, String> {
        let guarded = args.get("expected_id").is_some_and(|id| !id.is_null());
        let Some(record) = self
            .backend
            .get_by_id(&plan.id)
            .map_err(|e| e.to_string())?
        else {
            if plan.unchanged {
                return Err("missing original version for an unchanged request".into());
            }
            if plan.rejected {
                if !explicit && !guarded {
                    let namespace = resolve_namespace(args, self.default_namespace.as_deref())?;
                    let current = self.backend.get(expected_key).map_err(|e| e.to_string())?;
                    if let Some(reply) = self.matches_active_fact(
                        args,
                        expected_key,
                        namespace.as_deref(),
                        current.as_ref(),
                    )? {
                        return Ok(Some(reply));
                    }
                }
                return Err("memory mutation conflict: this save previously failed. Read the current version and use a fresh request_id".into());
            }
            // The process may have stopped between reservation and WAL sync.
            return Ok(None);
        };
        let key = record.memory.key.as_str();
        let namespace = resolve_namespace(args, self.default_namespace.as_deref())?;
        if expected_key != key
            || args.get("body").and_then(Value::as_str) != Some(record.memory.body.as_str())
            || record
                .memory
                .meta
                .as_ref()
                .and_then(|m| m.namespace.as_deref())
                != namespace.as_deref()
            || (!plan.unchanged && record.supersedes != plan.before)
        {
            return Err("request reservation does not match the stored version".into());
        }
        let current = self.backend.get(key).map_err(|e| e.to_string())?;
        let active = current.as_ref().is_some_and(|r| r.memory.id == plan.id);
        // A tokenless CAS still requires its original guard to be live.
        // Only a no-op can satisfy that condition after a successful save.
        if !explicit && guarded && (!plan.unchanged || !active) {
            return Err(Precondition::ExpectedId.message());
        }
        if !explicit && !active {
            if let Some(reply) =
                self.matches_active_fact(args, key, namespace.as_deref(), current.as_ref())?
            {
                return Ok(Some(reply));
            }
            return Err("this save was already superseded or retracted. Read the current version and use expected_id or a fresh request_id to restore it".into());
        }
        let mut reply = outcome(key, plan, record.revision);
        if !explicit {
            reply["status"] = json!("unchanged");
            reply.as_object_mut().unwrap().remove("supersedes");
        }
        reply["replayed"] = json!(true);
        reply["active"] = json!(active);
        Ok(Some(reply))
    }

    pub(super) fn tool_remember(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let key = req_str(args, "key")?;
        if key.trim().is_empty() {
            return Err("key must contain non-whitespace text".into());
        }
        let namespace = resolve_namespace(args, self.default_namespace.as_deref())?;
        let expected = opt_str(args, "expected_id")?;
        if expected.as_deref() == Some("") {
            return Err("expected_id must not be empty".into());
        }
        let request = Request::parse(args, namespace.as_deref())?;
        let _slot = self.requests.lock_slot(&request);
        if key.starts_with(memoryh::DERIVED_KEY_PREFIX)
            && let Some(plan) = self.requests.existing(&self.dir, &request)?
        {
            // Verify the original fingerprint before translating a historical
            // key. Only the immutable version can be acknowledged here.
            let keys =
                memoryh::migration::ReservedKeyMap::load(&self.dir).map_err(|e| e.to_string())?;
            if let Some(reply) = self.replay(
                args,
                keys.get(&key).unwrap_or(&key),
                &plan,
                request.explicit,
            )? {
                return Ok(reply);
            }
        }
        memoryh::validate_original_key(&key).map_err(|e| e.to_string())?;
        let (mut snapshot, mut current) = self
            .backend
            .get_with_revision(&key)
            .map_err(|e| e.to_string())?;
        let mut next = self.build_memory(args, current.as_ref().map(|r| &r.memory))?;
        if next.body.trim().is_empty() {
            return Err("body must contain non-whitespace text".into());
        }
        ensure_context_tag(&mut next);
        let propose = || {
            let prior = current.as_ref().map(|r| &r.memory);
            if prior.is_some_and(|m| {
                m.meta.as_ref().and_then(|m| m.namespace.as_ref()) != namespace.as_ref()
            }) {
                return Err(Precondition::Namespace);
            }
            if let Some(expected) = &expected
                && prior.map(|m| &m.id) != Some(expected)
            {
                return Err(Precondition::ExpectedId);
            }
            Ok(Reservation::new(
                snapshot,
                current.as_ref(),
                &next,
                prior.is_some_and(|m| same_fact(m, &next)),
            ))
        };
        let (plan, retry) = self.requests.bind(&self.dir, &request, propose)?;
        if retry && let Some(reply) = self.replay(args, &key, &plan, request.explicit)? {
            return Ok(reply);
        }
        if current.as_ref().map(|r| &r.memory.id) != plan.before.as_ref() {
            // Re-read the active head before rejecting so a stale snapshot never
            // poisons a live reservation bound by a concurrent retry.
            let (fresh_snapshot, fresh_current) = self
                .backend
                .get_with_revision(&key)
                .map_err(|e| e.to_string())?;
            if fresh_current.as_ref().map(|r| &r.memory.id) == plan.before.as_ref() {
                snapshot = fresh_snapshot;
                current = fresh_current;
                next = self.build_memory(args, current.as_ref().map(|r| &r.memory))?;
                ensure_context_tag(&mut next);
            } else {
                if let Some(reply) = self.replay(args, &key, &plan, request.explicit)? {
                    return Ok(reply);
                }
                self.requests.reject(&self.dir, &request, plan)?;
                if !request.explicit
                    && expected.is_none()
                    && let Some(reply) = self.matches_active_fact(
                        args,
                        &key,
                        namespace.as_deref(),
                        fresh_current.as_ref(),
                    )?
                {
                    return Ok(reply);
                }
                return Err(
                    "memory mutation conflict: the reserved version is no longer active".into(),
                );
            }
        }
        if plan.unchanged {
            return Ok(outcome(&key, &plan, current.unwrap().revision));
        }
        next.id.clone_from(&plan.id);
        let change = match &plan.before {
            None => Mutation::Put(next),
            Some(old) => Mutation::Replace {
                expected_id: old.clone(),
                memory: next,
            },
        };
        // A live immutable ID already guards replacements. Older journals
        // with no snapshot can still resume those against the reserved ID.
        let since = plan
            .snapshot
            .unwrap_or_else(|| if plan.before.is_some() { snapshot } else { 0 });
        match self.backend.apply_if_unchanged(&[change], since) {
            Ok(revision) => Ok(outcome(&key, &plan, revision)),
            // A concurrent retry can win after we looked up the reservation.
            // Only acknowledge the exact reserved version, never a later head.
            Err(e @ Error::Conflict(_)) => {
                if let Some(reply) = self.replay(args, &key, &plan, request.explicit)? {
                    return Ok(reply);
                }
                self.requests.reject(&self.dir, &request, plan)?;
                if !request.explicit && expected.is_none() {
                    let current = self.backend.get(&key).map_err(|e| e.to_string())?;
                    if let Some(reply) = self.matches_active_fact(
                        args,
                        &key,
                        namespace.as_deref(),
                        current.as_ref(),
                    )? {
                        return Ok(reply);
                    }
                }
                Err(e.to_string())
            }
            Err(e) => Err(e.to_string()),
        }
    }

    pub(super) fn tool_recall(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let top_k = crate::service::search_limit(args)?;
        let budget = opt_u64(args, "max_chars")?.unwrap_or(4000);
        if !(1..=32768).contains(&budget) {
            return Err("max_chars must be between 1 and 32768".into());
        }
        if req_str(args, "query")?.trim().is_empty() {
            return Err("query must contain non-whitespace text".into());
        }
        let project = opt_str(args, "project")?;
        if project.as_ref().is_some_and(|p| p.trim().is_empty()) {
            return Err("project must not be empty".into());
        }
        let project_tag = project.map(|p| format!("{PROJECT}{p}"));
        let preferences = opt_bool(args, "include_preferences")?.unwrap_or(true);
        let mut limits = Vec::new();
        if preferences {
            limits.push((PREFERENCE, 2));
        }
        if let Some(tag) = project_tag.as_deref() {
            limits.push((tag, 2));
        }
        let hits = self
            .search(
                args,
                top_k,
                memoryh::TaggedContext {
                    recent: &limits,
                    exclude_tag: (!preferences).then_some(PREFERENCE),
                },
            )
            .map_err(|e| e.to_string())?;
        let mut candidates = Vec::new();
        let mut seen = BTreeSet::new();
        for (records, reason) in [(&hits.ranked, "query"), (&hits.background, "background")] {
            for rec in records {
                if !seen.insert(&rec.memory.key) {
                    continue;
                }
                let tags = rec.memory.meta.as_deref().map_or(&[][..], |m| &m.tags[..]);
                let has_project = project_tag.as_ref().is_some_and(|tag| tags.contains(tag));
                let kind = if tags.iter().any(|t| t == PREFERENCE) {
                    if !preferences {
                        continue;
                    }
                    PREFERENCE
                } else if tags.iter().any(|t| t.starts_with(PROJECT)) {
                    "project"
                } else {
                    "history"
                };
                candidates.push(Candidate {
                    rec,
                    kind,
                    reason,
                    has_project,
                    sources: hits.summary_sources.get(&rec.memory.id).map(Vec::as_slice),
                });
            }
        }
        // Keep the best query hit first. Reserve at most one slot per
        // context type, preferring ranked evidence over a recent fallback.
        let mut selected = Vec::new();
        if !candidates.is_empty() && candidates[0].reason == "query" {
            selected.push(candidates.remove(0));
        }
        for kind in ["project", PREFERENCE] {
            let matches = |c: &Candidate| {
                if kind == "project" {
                    c.has_project
                } else {
                    c.kind == kind
                }
            };
            if !selected.iter().any(matches)
                && let Some(i) = candidates.iter().position(matches)
            {
                selected.push(candidates.remove(i));
            }
        }
        selected.extend(candidates);
        selected.truncate(top_k.min(budget as usize));
        let records = excerpts(&selected, budget as usize);
        Ok(json!({
            "mode": self.backend.mode_name(),
            "count": records.len(),
            "records": records,
        }))
    }
}

struct Candidate<'a> {
    rec: &'a Record,
    kind: &'static str,
    reason: &'static str,
    has_project: bool,
    sources: Option<&'a [String]>,
}

fn excerpts(selected: &[Candidate<'_>], mut budget: usize) -> Vec<Value> {
    // Share space fairly, reallocating unused capacity from shorter facts.
    let mut order: Vec<_> = (0..selected.len()).collect();
    let mut lengths: Vec<_> = selected
        .iter()
        .map(|c| c.rec.memory.body.chars().take(budget + 1).count())
        .collect();
    order.sort_by_key(|&i| lengths[i]);
    for (pos, &i) in order.iter().enumerate() {
        lengths[i] = lengths[i].min(budget / (order.len() - pos));
        budget -= lengths[i];
    }
    selected
        .iter()
        .zip(lengths)
        .map(|(c, n)| {
            let m = &c.rec.memory;
            let end = m
                .body
                .char_indices()
                .nth(n)
                .map_or(m.body.len(), |(i, _)| i);
            let mut result = json!({
                "id": m.id, "key": m.key, "revision": c.rec.revision,
                "body": &m.body[..end], "kind": c.kind, "reason": c.reason,
                "truncated": end < m.body.len(),
            });
            if let Some(ids) = c.sources {
                // Synthesized IDs and internal sidecar metadata are not
                // addresses for memory_get. Give agents the originals.
                result["source_ids"] = json!(ids);
            } else if !m.source.is_empty() {
                result["source"] = Value::String(m.source.chars().take(256).collect());
            }
            result
        })
        .collect()
}

#[test]
fn hybrid_excerpts_link_to_originals_instead_of_showing_internal_metadata() {
    let card = Record {
        memory: Memory {
            id: "card".into(),
            body: "summary".into(),
            source: "internal sidecar metadata".into(),
            ..Default::default()
        },
        revision: 1,
        supersedes: None,
    };
    let rows = excerpts(
        &[Candidate {
            rec: &card,
            kind: "history",
            reason: "query",
            has_project: false,
            sources: Some(&["a".into(), "b".into()]),
        }],
        3,
    );
    assert!(rows[0].get("source").is_none());
    assert_eq!(rows[0]["source_ids"], json!(["a", "b"]));
    assert_eq!(rows[0]["truncated"], true);
}
