//! Raw writes share validation, metadata inheritance and receipts. Build the
//! entire batch before submitting a single atomic mutation frame.
use super::{MemoryService, Operation, ServiceError, original_key, req_str};
use crate::{Error, Mutation};
use serde_json::{Map, Value, json};
use std::collections::HashMap;

/// Maximum number of raw writes in one agent transaction.
pub const MAX_MUTATIONS: usize = 128;

impl MemoryService {
    pub(super) fn write_one(
        &self,
        operation: Operation,
        args: &Map<String, Value>,
    ) -> Result<Value, ServiceError> {
        let change = self.prepare_change(operation, args, None)?;
        let revision = self.backend.apply(std::slice::from_ref(&change))?;
        Ok(receipt(&change, revision))
    }

    pub(super) fn apply_mutations(&self, args: &Map<String, Value>) -> Result<Value, ServiceError> {
        let items = args
            .get("mutations")
            .and_then(Value::as_array)
            .filter(|items| (1..=MAX_MUTATIONS).contains(&items.len()))
            .ok_or_else(|| format!("mutations must be an array of 1 to {MAX_MUTATIONS} writes"))?;
        let mut changes = Vec::with_capacity(items.len());
        let mut latest = HashMap::new();
        for (i, item) in items.iter().enumerate() {
            let item = item
                .as_object()
                .ok_or_else(|| format!("mutations[{i}] must be an object"))?;
            let op = match item.get("op").and_then(Value::as_str) {
                Some("put") => Operation::Put,
                Some("replace") => Operation::Replace,
                Some("retract") => Operation::Retract,
                _ => {
                    return Err(format!("mutations[{i}].op must be put, replace or retract").into());
                }
            };
            if let Some(field) = item.keys().find(|k| *k != "op" && !op.accepts(k)) {
                return Err(format!("mutations[{i}]: unsupported parameter `{field}`").into());
            }
            // An earlier change to the same key takes precedence over the
            // committed head. The store still validates every CAS at commit.
            let previous = item
                .get("key")
                .and_then(Value::as_str)
                .and_then(|key| latest.get(key))
                .map(|&at| &changes[at]);
            let change = self
                .prepare_change(op, item, previous)
                .map_err(|e| match e {
                    ServiceError::Invalid(msg) => {
                        ServiceError::Invalid(format!("mutations[{i}]: {msg}"))
                    }
                    ServiceError::Engine(Error::Conflict(msg)) => {
                        ServiceError::Engine(Error::Conflict(format!("mutations[{i}]: {msg}")))
                    }
                    other => other,
                })?;
            latest.insert(change.key().to_owned(), i);
            changes.push(change);
        }
        let revision = self.backend.apply(&changes)?;
        let results = changes
            .iter()
            .map(|m| receipt(m, revision))
            .collect::<Vec<_>>();
        Ok(json!({"revision":revision, "results":results}))
    }

    fn prepare_change(
        &self,
        operation: Operation,
        args: &Map<String, Value>,
        previous: Option<&Mutation>,
    ) -> Result<Mutation, ServiceError> {
        match operation {
            Operation::Put => Ok(Mutation::Put(self.build_memory(args, None)?)),
            Operation::Replace => {
                let expected_id = req_str(args, "expected_id")?;
                let key = original_key(args)?;
                let stored;
                let current = match previous {
                    Some(Mutation::Put(m) | Mutation::Replace { memory: m, .. }) => Some(m),
                    Some(Mutation::Retract { .. }) => None,
                    None => {
                        stored = self.backend.get(&key)?;
                        stored.as_ref().map(|r| &r.memory)
                    }
                };
                let current = current
                    .filter(|m| m.id == expected_id)
                    .ok_or_else(|| Error::Conflict("expected_id is no longer active".into()))?;
                Ok(Mutation::Replace {
                    expected_id,
                    memory: self.build_memory(args, Some(current))?,
                })
            }
            Operation::Retract => Ok(Mutation::Retract {
                key: original_key(args)?,
                expected_id: req_str(args, "expected_id")?,
            }),
            _ => unreachable!("only raw writes can be prepared"),
        }
    }
}

fn receipt(change: &Mutation, revision: u64) -> Value {
    match change {
        Mutation::Put(memory) => json!({
            "status":"committed", "id":memory.id, "key":memory.key, "revision":revision,
        }),
        Mutation::Replace {
            expected_id,
            memory,
        } => json!({
            "status":"replaced", "id":memory.id, "key":memory.key,
            "supersedes":expected_id, "revision":revision,
        }),
        Mutation::Retract { key, expected_id } => json!({
            "status":"retracted", "key":key, "retracted_id":expected_id, "revision":revision,
        }),
    }
}
