//! Default cross-key checks for remember only. Raw writes stay create-only/CAS.
use super::{
    MemoryService, ServiceError,
    operations::outcome,
    retry::{Request, Reservation},
};
use crate::{Error, Memory, MemoryFilter, Mutation, Record, storage::WriteGuard};
use serde_json::{Value, json};

enum Check {
    Create,
    Duplicate(Record),
    Review(Value),
}

impl MemoryService {
    pub(super) fn commit_remember(
        &self,
        change: &Mutation,
        mut snapshot: u64,
        plan: &Reservation,
        request: &Request,
        confirmation: Option<&str>,
    ) -> Result<Value, ServiceError> {
        let batch = std::slice::from_ref(change);
        let Mutation::Put(memory) = change else {
            // A live version ID already guards a replacement, including older receipts.
            let guard = WriteGuard {
                since: plan.snapshot.or(Some(snapshot)),
                checked_revision: None,
            };
            let revision = self.backend.apply_guarded(batch, guard, None)?;
            return Ok(outcome(change.key(), plan, revision));
        };
        let since = plan.snapshot.unwrap_or(0);
        let mut cached = None;
        for attempt in 0..8 {
            // First attempts run concurrently. On a revision race, queue retries
            // so they don't all check the same stale snapshot again. Raw writes
            // and edits remain independent, so still guard the final commit.
            let _retry = (attempt > 0).then(|| self.requests.create_retry.lock().unwrap());
            if attempt > 0 || snapshot != since {
                let (revision, versions) = self.backend.history_with_revision(&memory.key)?;
                // A create/retract cycle still invalidates a reserved create.
                if versions.last().is_some_and(|v| v.revision > since) {
                    return Err(Error::Conflict(
                        "reserved key changed during duplicate check".into(),
                    )
                    .into());
                }
                snapshot = revision;
            }
            let check = self.check_create(memory, request, confirmation, &mut cached)?;
            if !matches!(check, Check::Create) && self.backend.revision()? != snapshot {
                continue;
            }
            match check {
                Check::Review(reply) => return Ok(reply),
                Check::Duplicate(record) => {
                    let mut receipt = plan.clone();
                    receipt.duplicate = true;
                    receipt.id = record.memory.id;
                    let reply = outcome(&record.memory.key, &receipt, record.revision);
                    if request.explicit {
                        self.requests.finish(&self.dir, request, receipt)?;
                    }
                    return Ok(reply);
                }
                Check::Create => {
                    let guard = WriteGuard {
                        since: Some(since),
                        checked_revision: Some(snapshot),
                    };
                    match self.backend.apply_guarded(batch, guard, cached.as_deref()) {
                        Ok(revision) => return Ok(outcome(&memory.key, plan, revision)),
                        Err(Error::Conflict(_)) if self.backend.revision()? != snapshot => continue,
                        Err(e) => return Err(e.into()),
                    }
                }
            }
        }
        Err("concurrent writes interrupted duplicate detection, retry the same request".into())
    }

    fn check_create(
        &self,
        memory: &Memory,
        request: &Request,
        confirmation: Option<&str>,
        _cached: &mut Option<Vec<f32>>,
    ) -> Result<Check, ServiceError> {
        let filter = MemoryFilter {
            namespace: memory.meta.as_ref().and_then(|m| m.namespace.clone()),
            tags: Vec::new(),
        };
        let originals = self.backend.originals();
        let index = originals.retrieval_snapshot()?;
        let mut ids = index.exact_body_candidates(&memory.body, &filter)?;
        ids.sort_unstable();
        for batch in ids.chunks(32) {
            if let Some(record) = originals
                .recalled_records(batch)?
                .into_iter()
                .find(|r| r.memory.body == memory.body)
            {
                return Ok(Check::Duplicate(record));
            }
        }
        #[cfg(feature = "engine")]
        let matches = match self.engine() {
            Some(engine) => engine.similar_originals(&index, &memory.body, &filter, _cached)?,
            None => Vec::new(),
        };
        #[cfg(not(feature = "engine"))]
        let matches: Vec<Record> = Vec::new();
        if matches.is_empty() {
            if confirmation.is_some() {
                return Err("confirm_distinct is stale or has no matching review".into());
            }
            return Ok(Check::Create);
        }
        let token = request.confirmation(&memory.id, &matches);
        if confirmation == Some(token.as_str()) {
            return Ok(Check::Create);
        }
        let candidates: Vec<_> = matches.iter().map(|r| json!({
            "key":r.memory.key, "id":r.memory.id, "body":r.memory.body, "revision":r.revision,
        })).collect();
        Ok(Check::Review(json!({
            "status":"similar_found", "written":false, "candidates":candidates,
            "confirmation_token":token,
        })))
    }
}
