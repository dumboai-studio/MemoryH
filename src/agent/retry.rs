//! Durable request identities for memory_remember. The main WAL is authoritative
//! for commits. A reservation pins the intended CAS before the encoder runs,
//! including a no-op's original ID, without adding a revision to the user's data.
use super::{ServiceError, opt_str};
use crate::migration::REQUESTS;
use crate::{Memory, Mutation, Options, Record, SharedStore, Store};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
    path::Path,
    sync::{Condvar, Mutex},
};

fn digest(data: impl AsRef<[u8]>) -> String {
    URL_SAFE_NO_PAD.encode(Sha256::digest(data))
}

pub(super) struct Request {
    slot: String,
    fingerprint: String,
    pub explicit: bool,
}

impl Request {
    // Confirmation is a continuation of the same intent. Bind the token to
    // that intent and to the exact set of immutable versions under review.
    pub fn confirmation(&self, reserved_id: &str, records: &[Record]) -> String {
        let mut ids: Vec<_> = records.iter().map(|r| &r.memory.id).collect();
        ids.sort_unstable();
        digest(serde_json::to_vec(&(&self.slot, &self.fingerprint, reserved_id, ids)).unwrap())
    }

    pub fn parse(args: &Map<String, Value>, namespace: Option<&str>) -> Result<Self, String> {
        let token = opt_str(args, "request_id")?;
        if let Some(id) = &token
            && (id.trim().is_empty() || id.chars().count() > 128)
        {
            return Err("request_id must contain 1 to 128 characters and cannot be blank".into());
        }
        // Hash caller intent, never metadata inherited from a mutable head.
        // Explicit null namespace is resolved before canonicalizing optional fields.
        let mut fields: BTreeMap<_, _> = args
            .iter()
            .filter(|(k, v)| {
                !matches!(k.as_str(), "namespace" | "request_id" | "confirm_distinct")
                    && !v.is_null()
            })
            .map(|(k, v)| (k.as_str(), Cow::Borrowed(v)))
            .collect();
        fields.insert("namespace", Cow::Owned(json!(namespace)));
        if let Some(Value::Array(tags)) = fields.get_mut("tags").map(Cow::to_mut) {
            tags.sort_unstable_by(|a, b| a.as_str().cmp(&b.as_str()));
            tags.dedup();
        }
        let fingerprint = digest(serde_json::to_vec(&fields).map_err(|e| e.to_string())?);
        let slot = match &token {
            Some(id) => format!("request-{}", digest(id)),
            None => format!("auto-{fingerprint}"),
        };
        Ok(Self {
            slot,
            fingerprint,
            explicit: token.is_some(),
        })
    }
}

/// Only definite business conflicts belong here. Malformed input and failures
/// reading the current snapshot must never consume the caller's request ID.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Precondition {
    Namespace,
    ExpectedId,
}

impl Precondition {
    pub fn message(&self) -> String {
        match self {
            Self::Namespace => "key is active in another namespace; choose a different key",
            Self::ExpectedId => "memory mutation conflict: expected_id is no longer active",
        }
        .into()
    }
}

// Keep the v1 reservation wire shape. An early refusal never had a candidate
// version, so it cannot be resumed or mistaken for a concurrent commit.
#[derive(Serialize, Deserialize)]
struct Binding {
    fingerprint: String,
    #[serde(flatten)]
    decision: Decision,
}

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum Decision {
    Refused { conflict: Precondition },
    Attempt(Reservation),
}

impl Decision {
    fn resolve(self) -> Result<Reservation, String> {
        match self {
            Self::Refused { conflict } => Err(conflict.message()),
            Self::Attempt(plan) => Ok(plan),
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Reservation {
    pub before: Option<String>,
    // Older v1 journals only pinned a live ID. A missing guard for a
    // create can safely resume only if the key has never been touched.
    #[serde(default)]
    pub snapshot: Option<u64>,
    #[serde(default)]
    pub rejected: bool,
    pub id: String,
    pub unchanged: bool,
    #[serde(default)]
    pub duplicate: bool,
}

impl Reservation {
    pub fn new(snapshot: u64, current: Option<&Record>, next: &Memory, unchanged: bool) -> Self {
        let before = current.map(|r| r.memory.id.clone());
        let id = if unchanged {
            before.clone().expect("a no-op has a committed head")
        } else {
            next.id.clone()
        };
        Self {
            before,
            snapshot: Some(snapshot),
            rejected: false,
            id,
            unchanged,
            duplicate: false,
        }
    }
}

#[derive(Default)]
pub(super) struct Requests {
    journal: Mutex<Option<SharedStore>>,
    inflight: Mutex<HashSet<String>>,
    released: Condvar,
    pub(super) create_retry: Mutex<()>,
}

pub(super) struct SlotGuard<'a> {
    requests: &'a Requests,
    slot: String,
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        self.requests.inflight.lock().unwrap().remove(&self.slot);
        self.requests.released.notify_all();
    }
}

impl Requests {
    /// Serialize concurrent attempts for the same request slot so one call
    /// cannot commit a reservation after a sibling attempt already rejected it.
    pub fn lock_slot(&self, request: &Request) -> SlotGuard<'_> {
        let mut active = self.inflight.lock().unwrap();
        while !active.insert(request.slot.clone()) {
            active = self.released.wait(active).unwrap();
        }
        SlotGuard {
            requests: self,
            slot: request.slot.clone(),
        }
    }

    fn journal(&self, directory: &Path) -> Result<SharedStore, ServiceError> {
        let mut log = self.journal.lock().unwrap();
        if let Some(db) = &*log {
            return Ok(db.clone());
        }
        let db = Store::open(
            directory.join(REQUESTS),
            Options {
                cache_bytes: 256 * 1024,
                ..Default::default()
            },
        )
        .map_err(|e| ServiceError::Journal(format!("cannot open request journal: {e}")))?
        .into_shared();
        *log = Some(db.clone());
        Ok(db)
    }

    fn lookup(db: &SharedStore, request: &Request) -> Result<Option<Reservation>, ServiceError> {
        let Some(row) = db.get(&request.slot)? else {
            return Ok(None);
        };
        let saved: Binding = serde_json::from_str(&row.memory.source)
            .map_err(|e| ServiceError::Journal(format!("invalid request reservation: {e}")))?;
        if saved.fingerprint != request.fingerprint {
            return Err("request_id is already bound to different arguments".into());
        }
        Ok(Some(saved.decision.resolve()?))
    }

    /// Old reserved keys can only replay an existing receipt. Never reserve a
    /// new slot, create a journal or resume an interrupted write for them.
    pub fn existing(
        &self,
        directory: &Path,
        request: &Request,
    ) -> Result<Option<Reservation>, ServiceError> {
        if !directory
            .join(REQUESTS)
            .try_exists()
            .map_err(crate::Error::from)?
        {
            return Ok(None);
        }
        Self::lookup(&self.journal(directory)?, request)
    }

    /// A create-only write selects the original reservation. Independent
    /// callers can share a WAL sync. Concurrent retries use the winner's CAS.
    pub fn bind(
        &self,
        directory: &Path,
        request: &Request,
        propose: impl FnOnce() -> Result<Reservation, Precondition>,
    ) -> Result<(Reservation, bool), ServiceError> {
        let db = self.journal(directory)?;
        if let Some(saved) = Self::lookup(&db, request)? {
            return Ok((saved, true));
        }
        let saved = Binding {
            fingerprint: request.fingerprint.clone(),
            decision: match propose() {
                Ok(plan) => Decision::Attempt(plan),
                Err(conflict) => Decision::Refused { conflict },
            },
        };
        // No bodies, tokens, tags or other user metadata in this auxiliary WAL.
        match db.apply(&[Mutation::Put(Memory {
            key: request.slot.clone(),
            id: request.slot.clone(),
            source: serde_json::to_string(&saved)
                .map_err(|e| ServiceError::Journal(e.to_string()))?,
            ..Default::default()
        })]) {
            Ok(_) => Ok((saved.decision.resolve()?, false)),
            Err(e @ crate::Error::Conflict(_)) => Self::lookup(&db, request)?
                .map(|winner| (winner, true))
                .ok_or_else(|| e.into()),
            Err(e) => Err(ServiceError::Journal(format!(
                "cannot persist request reservation: {e}"
            ))),
        }
    }

    /// Keep a definite conflict terminal even when the conflicting resource
    /// (for example another key's turn coordinate) is freed later. The main
    /// WAL remains authoritative if a simultaneous attempt already succeeded.
    pub fn reject(
        &self,
        directory: &Path,
        request: &Request,
        mut plan: Reservation,
    ) -> Result<(), ServiceError> {
        plan.rejected = true;
        self.finish(directory, request, plan)
    }

    /// Replace a pending reservation with a terminal conflict or duplicate receipt.
    pub fn finish(
        &self,
        directory: &Path,
        request: &Request,
        plan: Reservation,
    ) -> Result<(), ServiceError> {
        let db = self.journal(directory)?;
        let prefix = if plan.duplicate {
            "duplicate"
        } else {
            "rejected"
        };
        let saved = Binding {
            fingerprint: request.fingerprint.clone(),
            decision: Decision::Attempt(plan),
        };
        let id = format!("{prefix}-{}", request.slot);
        let change = Mutation::Replace {
            expected_id: request.slot.clone(),
            memory: Memory {
                key: request.slot.clone(),
                id: id.clone(),
                source: serde_json::to_string(&saved)
                    .map_err(|e| ServiceError::Journal(e.to_string()))?,
                ..Default::default()
            },
        };
        match db.apply(&[change]) {
            Ok(_) => Ok(()),
            Err(crate::Error::Conflict(_)) if db.get_by_id(&id)?.is_some() => Ok(()),
            Err(e) => Err(ServiceError::Journal(format!(
                "cannot finalize request: {e}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_journal_resumes_only_verifiable_creates_and_replacements() {
        let (_dir, server) = crate::agent::tests::test_service(None);
        let journal = server.requests.journal(&server.dir).unwrap();
        let pending = |key: &str, before: Option<&str>| {
            let args = json!({"key":key, "body":"saved", "request_id":key});
            let request = Request::parse(args.as_object().unwrap(), None).unwrap();
            // Write the original on-disk wire shape, without a revision or a conflict flag.
            journal
                .apply(&[Mutation::Put(Memory {
                    id: request.slot.clone(),
                    key: request.slot,
                    source: json!({"fingerprint":request.fingerprint,"before":before,
                    "id":format!("reserved-{key}"),"unchanged":false})
                    .to_string(),
                    ..Default::default()
                })])
                .unwrap();
            args
        };
        let untouched = pending("untouched", None);
        let contested = pending("contested", None);
        let put = |key: &str| {
            Mutation::Put(Memory {
                key: key.into(),
                id: key.into(),
                body: "before".into(),
                ..Default::default()
            })
        };
        server
            .backend
            .apply(&[put("contested"), put("live")])
            .unwrap();
        let update = pending("live", Some("live"));
        server
            .backend
            .apply(&[Mutation::Retract {
                key: "contested".into(),
                expected_id: "contested".into(),
            }])
            .unwrap();
        let retry = |args: &Value| server.remember_inner(args.as_object().unwrap());
        assert!(
            retry(&contested)
                .unwrap_err()
                .to_string()
                .contains("conflict")
        );
        assert!(server.backend.get("contested").unwrap().is_none());
        assert_eq!(retry(&untouched).unwrap()["id"], "reserved-untouched");
        assert_eq!(retry(&update).unwrap()["supersedes"], "live");
        assert_eq!(retry(&update).unwrap()["replayed"], true);
        assert_eq!(server.backend.revision().unwrap(), 4);
    }
}
