use crate::{
    config::{parse_namespace_env, parse_vector_storage_env},
    schema::tool_definitions,
    *,
};
use memoryh::{Memory, Mutation, Options, Store, VectorStorage};
use serde_json::{Value, json};

pub(super) fn test_server(default_ns: Option<&str>) -> (tempfile::TempDir, Server) {
    let dir = tempfile::tempdir().unwrap();
    let options = Options {
        segment_bytes: 2048,
        vector_storage: VectorStorage::CompactSq8,
        ..Default::default()
    };
    let configured_dir = dir.path().join(".");
    let store = Store::open(&configured_dir, options).unwrap();
    let server = Server {
        configured_dir,
        memory: MemoryService::from_store(store).with_namespace(default_ns.map(str::to_owned)),
    };
    (dir, server)
}

fn call(server: &Server, req: Value) -> Value {
    server
        .handle_line(&req.to_string())
        .expect("expected JSON-RPC response")
}

#[test]
fn rotation_precedes_retention_even_when_zero_is_explicit() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path(), Options::default()).unwrap();
    let server = Server {
        configured_dir: dir.path().to_owned(),
        memory: MemoryService::from_store(store),
    };
    let put = |id: &str| {
        let db = server.memory.store().unwrap();
        db.apply_with_embeddings(
            &[Mutation::Put(Memory {
                key: id.into(),
                id: id.into(),
                body: id.into(),
                ..Default::default()
            })],
            &[Some(&[1., 0.])],
        )
        .unwrap();
    };
    let compact = |args: Value| {
        call(
            &server,
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name":"memory_compact","arguments":args}}),
        )["result"]
            .clone()
    };
    let rotate = |keep| {
        compact(json!({"rotate_active":true,"keep_recent_fp32":keep}))
        ["structuredContent"]["compacted_vectors"].as_u64().unwrap()
    };
    put("one");
    assert_eq!(
        compact(json!({"compact_vectors":false,"rotate_active":true}))["isError"],
        true
    );
    assert_eq!(
        compact(json!({"compact_vectors":false,"keep_recent_fp32":1}))["isError"],
        true
    );
    assert!(
        compact(json!({"compact_vectors":false,"keep_recent_fp32":0,"rotate_active":false}))
            ["isError"]
            .is_null()
    );
    assert!(!dir.path().join("0000000000000002.mhl").exists());
    assert_eq!(rotate(1), 0);
    assert!(dir.path().join("0000000000000002.mhl").is_file());
    put("two");
    assert_eq!(rotate(1), 1);
    assert_eq!(rotate(0), 1);
    assert!(!dir.path().join("0000000000000004.mhl").exists());
    put("three");
    assert_eq!(rotate(0), 1);
    put("four");
    assert_eq!(
        compact(json!({"rotate_active":true}))["structuredContent"]["compacted_vectors"],
        1
    );
}

#[test]
fn search_schema_and_validation_follow_the_open_backend() {
    let (_dir, server) = test_server(None);
    let list = call(
        &server,
        json!({"jsonrpc":"2.0", "id":1, "method":"tools/list"}),
    );
    let properties = |tools: &[Value]| {
        tools.iter().find(|t| t["name"] == "memory_search").unwrap()["inputSchema"]["properties"]
            .clone()
    };
    let store = properties(list["result"]["tools"].as_array().unwrap());
    let definitions = tool_definitions(true);
    let engine = properties(&definitions);
    let recall = definitions
        .iter()
        .find(|t| t["name"] == "memory_recall")
        .unwrap();
    let date = &engine["question_date"];
    assert_eq!(date["format"], "date");
    assert_eq!(date["pattern"], "^[0-9]{4}-[0-9]{2}-[0-9]{2}$");
    assert_eq!(recall["inputSchema"]["properties"]["question_date"], *date);
    let search = |params| {
        call(
            &server,
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": { "name": "memory_search", "arguments": params }
            }),
        )
    };
    let omitted = search(json!({"query":"needle"}));
    assert!(omitted["result"]["structuredContent"].is_object());
    assert_eq!(
        search(json!({
            "query":"needle", "as_of_ms":null, "question_date":null, "hybrid":null
        })),
        omitted
    );
    for (field, value) in [
        ("as_of_ms", json!(2000)),
        ("question_date", json!("2025-01-02")),
        ("hybrid", json!(false)),
    ] {
        assert!(store.get(field).is_none());
        assert!(engine.get(field).is_some());
        let response = call(
            &server,
            json!({
                "jsonrpc":"2.0", "id":2, "method":"tools/call",
                "params":{"name":"memory_search", "arguments":{"query":"needle", (field):value}}
            }),
        );
        assert_eq!(response["result"]["isError"], true);
        assert!(
            response["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains(field)
        );
    }
}

#[test]
fn mcp_lifecycle_mvcc_filter_audit_and_compact() {
    let (_dir, server) = test_server(None);

    // 1. Initialize & notifications/initialized
    let init = call(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": { "name": "test", "version": "1.0" } }
        }),
    );
    assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(init["result"]["serverInfo"]["name"], "memoryh-mcp");
    assert!(
        server
            .handle_line(
                &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string()
            )
            .is_none()
    );
    assert_eq!(
        call(
            &server,
            json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" })
        )["result"],
        json!({})
    );

    // 2. tools/list
    let tools = call(
        &server,
        json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }),
    );
    let names: Vec<&str> = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "memory_remember",
            "memory_recall",
            "memory_put",
            "memory_replace",
            "memory_retract",
            "memory_search",
            "memory_get",
            "memory_audit",
            "memory_compact",
            "memory_list",
            "memory_apply",
        ]
    );

    // 3. memory_put with explicit metadata + namespace/tags
    let put1 = call(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "memory_put",
                "arguments": {
                    "id": "coffee-v1",
                    "key": "prefs.coffee",
                    "source": "2026-06-01 Session 1",
                    "body": "Iced Americano without milk",
                    "namespace": "personal",
                    "tags": ["drink", "diet"]
                }
            }
        }),
    );
    assert_eq!(put1["result"]["structuredContent"]["revision"], 1);

    let put_work = call(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "memory_put",
                "arguments": {
                    "key": "work.coffee",
                    "body": "Office espresso machine uses dark roast beans",
                    "namespace": "work",
                    "tags": ["drink"]
                }
            }
        }),
    );
    assert_eq!(put_work["result"]["structuredContent"]["revision"], 2);
    assert!(
        put_work["result"]["structuredContent"]["id"]
            .as_str()
            .unwrap()
            .starts_with("mem-")
    );

    // Duplicate put fails as tool-level isError (not protocol crash)
    let dup = call(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "memory_put",
                "arguments": { "key": "prefs.coffee", "body": "duplicate" }
            }
        }),
    );
    assert_eq!(dup["result"]["isError"], true);

    // 4. memory_replace updates atomically and hides old fact from active search
    let rep = call(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "memory_replace",
                "arguments": {
                    "id": "coffee-v2",
                    "key": "prefs.coffee",
                    "expected_id": "coffee-v1",
                    "source": "2026-06-15 Session 2",
                    "body": "Hot oat-milk latte without sugar",
                    "namespace": "personal",
                    "tags": ["drink", "diet"]
                }
            }
        }),
    );
    assert_eq!(rep["result"]["structuredContent"]["revision"], 3);

    // Search scoped to namespace="personal" + tags=["diet"] finds v2, not work or v1
    let search = call(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "memory_search",
                "arguments": {
                    "query": "latte oat-milk",
                    "namespace": "personal",
                    "tags": ["drink", "diet"],
                    "top_k": 5
                }
            }
        }),
    );
    let recs = search["result"]["structuredContent"]["records"]
        .as_array()
        .unwrap();
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0]["id"], "coffee-v2");

    // Old version does not leak into active search
    let stale_search = call(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "memory_search",
                "arguments": { "query": "Americano", "namespace": "personal" }
            }
        }),
    );
    assert_eq!(stale_search["result"]["structuredContent"]["count"], 0);

    // 5. Point-in-time memory_get and immutable ID lookup
    let at_rev1 = call(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "memory_get",
                "arguments": { "key": "prefs.coffee", "revision": 1 }
            }
        }),
    );
    assert_eq!(
        at_rev1["result"]["structuredContent"]["record"]["id"],
        "coffee-v1"
    );

    // 6. memory_retract + memory_audit
    let retract = call(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "memory_retract",
                "arguments": { "key": "prefs.coffee", "expected_id": "coffee-v2" }
            }
        }),
    );
    assert_eq!(retract["result"]["structuredContent"]["revision"], 4);

    let audit = call(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "memory_audit",
                "arguments": { "key": "prefs.coffee", "include_records": true }
            }
        }),
    );
    let versions = audit["result"]["structuredContent"]["versions"]
        .as_array()
        .unwrap();
    assert_eq!(versions.len(), 3);
    assert_eq!(versions[0]["id"], "coffee-v1");
    assert_eq!(versions[1]["id"], "coffee-v2");
    assert_eq!(versions[2]["action"], "retract");

    // Status audit without key
    let status = call(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": { "name": "memory_audit", "arguments": {} }
        }),
    );
    assert_eq!(status["result"]["structuredContent"]["revision"], 4);
    assert_eq!(
        status["result"]["structuredContent"]["dir"],
        server.configured_dir.display().to_string()
    );
    assert_eq!(
        status["result"]["structuredContent"]["vector_storage"],
        "compact_sq8"
    );

    // 7. memory_compact succeeds cleanly
    let compact = call(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "memory_compact",
                "arguments": { "rotate_active": true, "archive_keep_recent": 0 }
            }
        }),
    );
    assert!(compact["result"]["isError"].is_null());
}

#[test]
fn stdio_loop_handles_multiple_requests_and_parse_errors() {
    let (_dir, server) = test_server(Some("team-a"));
    let input = format!(
        "{}\n{}\n{}\n{}\n",
        json!({ "jsonrpc": "2.0", "id": "a", "method": "ping" }),
        "not valid json",
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        json!({
            "jsonrpc": "2.0",
            "id": "b",
            "method": "tools/call",
            "params": {
                "name": "memory_put",
                "arguments": { "key": "note:1", "body": "default namespace test" }
            }
        }),
    );
    let mut out = Vec::new();
    serve_stdio(&server, io::Cursor::new(input.as_bytes()), &mut out).unwrap();
    let lines: Vec<&str> = std::str::from_utf8(&out).unwrap().lines().collect();
    assert_eq!(lines.len(), 3);
    let r0: Value = serde_json::from_str(lines[0]).unwrap();
    let r1: Value = serde_json::from_str(lines[1]).unwrap();
    let r2: Value = serde_json::from_str(lines[2]).unwrap();
    assert_eq!(r0["id"], "a");
    assert_eq!(r1["error"]["code"], -32700);
    assert_eq!(r2["id"], "b");
    assert_eq!(r2["result"]["structuredContent"]["revision"], 1);

    // Search without explicit namespace uses default_namespace="team-a"
    let hit = call(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": "c",
            "method": "tools/call",
            "params": {
                "name": "memory_search",
                "arguments": { "query": "default namespace" }
            }
        }),
    );
    assert_eq!(hit["result"]["structuredContent"]["count"], 1);
}

#[test]
fn env_parsing_fails_closed_and_help_runs_first() {
    assert_eq!(
        parse_namespace_env(Err(env::VarError::NotPresent)),
        Ok(None)
    );
    assert_eq!(
        parse_namespace_env(Ok("personal".into())),
        Ok(Some("personal".into()))
    );
    assert!(parse_namespace_env(Ok(String::new())).is_err());
    assert!(
        parse_namespace_env(Err(env::VarError::NotUnicode(std::ffi::OsString::from(
            "bad"
        ))))
        .is_err()
    );

    assert_eq!(
        parse_vector_storage_env(Err(env::VarError::NotPresent)),
        Ok(None)
    );
    assert_eq!(
        parse_vector_storage_env(Ok("compact_sq8".into())),
        Ok(Some(VectorStorage::CompactSq8))
    );
    assert!(
        parse_vector_storage_env(Err(env::VarError::NotUnicode(std::ffi::OsString::from(
            "bad"
        ))))
        .is_err()
    );

    assert!(
        Config::from_args([
            "memoryh-mcp".into(),
            "--http".into(),
            "0.0.0.0:8787".into(),
            "--help".into(),
        ])
        .unwrap()
        .is_none()
    );
    assert!(
        Config::from_args([
            "memoryh-mcp".into(),
            "--http".into(),
            "0.0.0.0:8787".into(),
            "--version".into(),
        ])
        .unwrap()
        .is_none()
    );
    assert!(Config::from_args(["memoryh-mcp".into(), "--dir".into(), String::new()]).is_err());
    #[cfg(feature = "engine")]
    assert!(Config::from_args(["memoryh-mcp".into(), "--ort-lib".into(), String::new()]).is_err());
    let remember_schema = tool_definitions(false)
        .into_iter()
        .find(|t| t["name"] == "memory_remember")
        .unwrap();
    assert!(
        remember_schema["inputSchema"]["properties"]["key"]["description"]
            .as_str()
            .unwrap()
            .contains("prefs.<name>")
    );
}
