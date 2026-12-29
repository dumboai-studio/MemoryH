use memoryh::agent::MAX_MUTATIONS;
use serde_json::{Map, Value, json};

fn metadata_schema_properties() -> Map<String, Value> {
    let Value::Object(map) = json!({
        "source": { "type": "string", "description": "Optional provenance or date prefix such as '2026-06-10 Session 1'." },
        "namespace": { "type": ["string", "null"], "description": "Default search scope for this record. Keys are unique across the directory. Null selects the unnamed namespace." },
        "tags": { "type": "array", "items": { "type": "string" }, "description": "Optional tags for AND-filtered search." },
        "session_id": { "type": "string", "description": "Conversation session ID (paired with turn_index for entity inheritance and neighbor expansion)." },
        "turn_index": { "type": "integer", "minimum": 0, "description": "Numeric turn index within session_id." },
        "standalone": { "type": "boolean", "description": "Keep session coordinates as provenance only. Disable session inheritance and neighbour links. Omit to keep the current setting." },
        "role": { "type": "string", "description": "Speaker role, e.g. 'user' or 'assistant'." },
        "timestamp_ms": { "type": "integer", "description": "UTC Unix timestamp in milliseconds." },
        "entities": { "type": "array", "items": { "type": "string" }, "description": "Optional extracted entity names to strengthen session-local BM25 inheritance." }
    }) else {
        unreachable!()
    };
    map
}

pub(crate) fn tool_definitions(engine: bool) -> Vec<Value> {
    let mut put_props = Map::new();
    put_props.insert(
        "key".into(),
        json!({ "type": "string", "description": "Logical key (e.g. 'prefs.coffee' or '<session>:<turn>'). Must not currently have an active version. personal.preference.<name>, prefs.<name> and project.<slug>.<name> add context tags automatically. The __derived__/ prefix is reserved." }),
    );
    put_props.insert(
        "body".into(),
        json!({ "type": "string", "description": "Verbatim memory content to store." }),
    );
    put_props.insert(
        "id".into(),
        json!({ "type": "string", "description": "Optional globally unique immutable version ID (auto-generated if omitted)." }),
    );
    put_props.extend(metadata_schema_properties());

    let mut replace_props = Map::new();
    replace_props.insert(
        "key".into(),
        json!({ "type": "string", "description": "Logical key of the memory to update." }),
    );
    replace_props.insert(
        "expected_id".into(),
        json!({ "type": "string", "description": "Current active version ID of `key` for MVCC optimistic concurrency." }),
    );
    replace_props.insert(
        "body".into(),
        json!({ "type": "string", "description": "New verbatim memory content that supersedes the previous version." }),
    );
    replace_props.insert(
        "id".into(),
        json!({ "type": "string", "description": "Optional globally unique immutable version ID for the new version (auto-generated if omitted)." }),
    );
    replace_props.extend(metadata_schema_properties());

    let mut search_props = json!({
        "query": { "type": "string", "description": "Search query or question." },
        "top_k": { "type": "integer", "minimum": 1, "maximum": 50, "default": 5, "description": "Maximum number of results to return." },
        "namespace": { "type": ["string", "null"], "description": "Search one namespace. Defaults to --namespace if set. Null selects the unnamed namespace." },
        "tags": { "type": "array", "items": { "type": "string" }, "description": "Require all specified tags." }
    });
    if engine {
        search_props["question_date"] = json!({
            "type": "string",
            "format": "date",
            "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$",
            "description": "Inclusive UTC calendar date in YYYY-MM-DD format. Use as_of_ms for an exact time."
        });
        search_props["as_of_ms"] =
            json!({ "type": "integer", "description": "Inclusive UTC Unix millisecond cutoff." });
        search_props["hybrid"] = json!({ "type": "boolean", "default": false, "description": "Allow distilled summary and rollup cards alongside originals." });
    }

    let mut remember_props = put_props.clone();
    remember_props.remove("id");
    remember_props.insert("key".into(), json!({
        "type": "string", "description": "Stable, directory-wide key. personal.preference.<name>, prefs.<name> and project.<slug>.<name> add context tags automatically. The __derived__/ prefix is reserved."
    }));
    remember_props.insert("expected_id".into(), json!({
        "type": "string", "minLength":1, "description": "Only update if this version is still active. Use when editing a known fact."
    }));
    remember_props.insert("request_id".into(), json!({
        "type":"string", "minLength":1, "maxLength":128,
        "description":"Unique ID for one logical save. Retry a timeout with the same arguments and ID, even after restart. A replay returns the original version, which may no longer be active. After a conflict, read the current state and use a new request_id for a new save."
    }));
    if engine {
        remember_props.insert("confirm_distinct".into(), json!({
            "type":"string", "description":"Only after reviewing similar_found. Resubmit the same write and request_id with its confirmation_token here to create a distinct fact."
        }));
    }
    let mut recall_props = search_props.clone();
    recall_props["project"] = json!({"type":"string","description":"Project slug for project:<slug> context. Use namespace or tags for strict filtering."});
    recall_props["include_preferences"] = json!({"type":"boolean","default":true,"description":"Include recent preferences. False also omits preference-tagged query hits."});
    recall_props["max_chars"] = json!({"type":"integer","minimum":1,"maximum":32768,"default":4000,"description":"Total Unicode character budget for returned record bodies."});
    let mut tools = vec![
        json!({
            "name": "memory_remember",
            "description": "Save one approved durable fact under a stable key. New keys reuse exact duplicates in the namespace. On similar_found nothing was written. Review candidates before confirming a distinct fact. Existing keys retain omitted metadata. Use memory_put for create-only.",
            "inputSchema": {"type":"object","properties":remember_props,"required":["key","body"], "additionalProperties":false}
        }),
        json!({
            "name": "memory_recall",
            "description": "Start a task with one bounded context of ranked history, recent preferences and optional project facts. Each record indicates query match or background. Use memory_search for full evidence.",
            "inputSchema": {"type":"object","properties":recall_props,"required":["query"], "additionalProperties":false},
            "annotations": {"readOnlyHint":true}
        }),
        json!({
            "name": "memory_put",
            "description": "Write a new MVCC-versioned memory under a logical key. Fails if the key already has an active version (use memory_replace to update existing keys).",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": put_props,
                "required": ["key", "body"]
            }
        }),
        json!({
            "name": "memory_replace",
            "description": "Atomically replace the current version of a key using MVCC optimistic concurrency (expected_id). Omitted metadata, including namespace, is retained. The old version remains in audit history.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": replace_props,
                "required": ["key", "expected_id", "body"]
            }
        }),
        json!({
            "name": "memory_retract",
            "description": "Retract the current version of a key so it disappears from active search while keeping full immutable history.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "key": { "type": "string", "description": "Logical key to retract." },
                    "expected_id": { "type": "string", "description": "Current active version ID of `key`." }
                },
                "required": ["key", "expected_id"]
            }
        }),
        json!({
            "name": "memory_search",
            "description": if engine {
                "Search active memories with hybrid semantic recall, reranking and source-backed delivery blocks."
            } else {
                "Search active memories with entity-inherited BM25, optionally scoped by namespace and tags."
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": search_props,
                "required": ["query"]
            }
        }),
        json!({
            "name": "memory_get",
            "description": "Read a memory record by logical key (current version or point-in-time at `revision`) or by immutable version `id` (including superseded or retracted versions).",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "key": { "type": "string", "description": "Logical key to look up." },
                    "revision": { "type": "integer", "minimum": 0, "description": "Optional committed revision number for point-in-time lookup with `key`." },
                    "id": { "type": "string", "description": "Exact immutable version ID (takes precedence over `key`)." }
                }
            }
        }),
        json!({
            "name": "memory_audit",
            "description": "Inspect the full MVCC version timeline (puts, replacements, retractions) for a logical key, or return overall store status when `key` is omitted.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "key": { "type": "string", "description": "Logical key to audit (omit for overall store status)." },
                    "include_records": { "type": "boolean", "default": false, "description": "Include full record bodies for each version in the timeline." }
                }
            }
        }),
        json!({
            "name": "memory_compact",
            "description": "Strip raw FP32 vectors from cold sealed WAL segments into CompactSq8 (~75% smaller vectors) and/or archive fully retired WAL segments into .memoryh-archive/.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "compact_vectors": { "type": "boolean", "default": true, "description": "Whether to compact FP32 vectors to CompactSq8." },
                    "keep_recent_fp32": { "type": "integer", "minimum": 0, "default": 0, "description": "Leave the newest N sealed segments untouched, counted after any rotation. Requires compact_vectors when non-zero." },
                    "rotate_active": { "type": "boolean", "default": false, "description": "Seal the nonempty active WAL before applying keep_recent_fp32. Requires compact_vectors." },
                    "archive_keep_recent": { "type": "integer", "minimum": 0, "description": "If set, move fully retired sealed segments older than the newest N segments to .memoryh-archive/." }
                }
            }
        }),
        json!({
            "name": "memory_list",
            "description": "Page through active records in logical key order. Pass next_after as after until it is null. Each page uses its own snapshot.",
            "inputSchema": {
                "type": "object", "additionalProperties": false,
                "properties": {
                    "namespace": search_props["namespace"],
                    "tags": search_props["tags"],
                    "after": {"type":"string", "description":"Exclusive logical key cursor."},
                    "limit": {"type":"integer", "minimum":1, "maximum":100, "default":50}
                }
            },
            "annotations": {"readOnlyHint":true}
        }),
    ];
    // Derive the three item shapes from the standalone tools. Avoid
    // repeating their descriptions in every client's tool context.
    let mut variants = Vec::new();
    for tool in &tools {
        let Some(op) = tool["name"]
            .as_str()
            .and_then(|s| s.strip_prefix("memory_"))
        else {
            continue;
        };
        if !matches!(op, "put" | "replace" | "retract") {
            continue;
        }
        let mut item = tool["inputSchema"].clone();
        for field in item["properties"].as_object_mut().unwrap().values_mut() {
            field.as_object_mut().unwrap().remove("description");
        }
        item["properties"]["op"] = json!({"type":"string", "const":op});
        item["required"].as_array_mut().unwrap().push(json!("op"));
        variants.push(item);
    }
    tools.push(json!({
        "name": "memory_apply",
        "description": "Commit approved raw puts, conditional replacements and retractions in order at one revision. A conflict rejects all writes. Use memory_remember for deduplication and request receipts.",
        "inputSchema": {
            "type":"object", "additionalProperties":false, "required":["mutations"],
            "properties":{"mutations":{
                "type":"array", "minItems":1, "maxItems":MAX_MUTATIONS,
                "items":{"oneOf":variants}
            }}
        }
    }));
    tools
}
