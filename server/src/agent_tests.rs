use super::{tests::test_server, *};
use memoryh::{
    Memory, MemoryFilter, MemoryMeta, Mutation, Options, SearchOptions, Store, VectorStorage,
};
use memoryh::{Query, SearchMethod};
use serde_json::{Value, json};

fn tool(server: &Server, name: &str, args: Value) -> Value {
    server
        .handle_tool_call(Some(&json!({
            "name":format!("memory_{name}"),"arguments":args
        })))
        .unwrap()
}

fn run(server: &Server, name: &str, args: Value) -> Value {
    let v = tool(server, name, args);
    assert!(v["structuredContent"].is_object(), "{v}");
    v["structuredContent"].clone()
}

#[test]
fn inherited_keyword_survives_tokenless_turns_only_with_its_source_visible() {
    let (_dir, server) = test_server(None);
    run(
        &server,
        "put",
        json!({
            "key":"D:0", "body":"📅", "entities":["Barbara"], "tags":["chat"]
        }),
    );
    run(
        &server,
        "put",
        json!({
            "key":"D:1", "body":"👍", "tags":["chat","answer"]
        }),
    );
    for name in ["search", "recall"] {
        let hits = |tags: Value| {
            run(&server, name, json!({"query":"Barbara","tags":tags}))["records"].clone()
        };
        assert_eq!(hits(json!([]))[0]["key"], "D:1");
        assert_eq!(hits(json!(["chat"]))[0]["key"], "D:1");
        assert_eq!(hits(json!(["answer"])), json!([]));
    }
}

#[test]
fn hidden_terms_cannot_rerank_visible_search_or_recall_hits() {
    for (hidden, filter) in [
        (json!({"namespace":"other"}), json!({})),
        (json!({"tags":["other"]}), json!({"tags":["work"]})),
        (
            json!({"tags":["preference"]}),
            json!({"include_preferences":false}),
        ),
    ] {
        let (_dir, server) = test_server(Some("mine"));
        for (key, body) in [
            ("garden", "orchard orchard"),
            ("wharf", "harbor meadow"),
            ("one", "green field"),
            ("two", "wool shoes"),
        ] {
            run(
                &server,
                "put",
                json!({"key":key,"body":body,"id":key,"tags":["work"]}),
            );
        }
        let mut args = hidden;
        args["key"] = json!("hidden");
        args["body"] = json!("late mail");
        let put = run(&server, "put", args);
        let check = || {
            for name in ["search", "recall"] {
                if name == "search" && filter.get("include_preferences").is_some() {
                    continue;
                }
                let mut args = filter.clone();
                args["query"] = json!("orchard harbor");
                args["top_k"] = json!(1);
                let result = run(&server, name, args);
                assert_eq!(result["records"][0]["key"], "garden", "{name} {filter}");
            }
        };
        check();
        run(
            &server,
            "replace",
            json!({"key":"hidden","expected_id":put["id"],"body":"orchard mail"}),
        );
        check();
    }
}

#[test]
fn namespace_cannot_turn_a_plain_key_into_a_session() {
    for prefix in [":", "_c"] {
        let (_dir, server) = test_server(Some("项目/s/1"));
        for (suffix, body) in [
            ("1", "I met Barbara"),
            ("2", "she owns a bakery"),
            ("01", "unrelated"),
            ("1~", "an independent key"),
        ] {
            run(
                &server,
                "remember",
                json!({"key": format!("{prefix}{suffix}"), "body":body}),
            );
        }
        let results = run(&server, "search", json!({"query":"Barbara"}));
        let records = results["records"].as_array().unwrap();
        assert_eq!(records.len(), 1, "{results}");
        assert_eq!(records[0]["key"], format!("{prefix}1"));
        for (n, body) in [(1, "I met Cynthia"), (2, "she owns a bakery")] {
            run(
                &server,
                "put",
                json!({"key":format!("plain{n}"), "body":body,
                "session_id":"team", "turn_index":n}),
            );
        }
        let results = run(&server, "search", json!({"query":"Cynthia"}));
        assert_eq!(results["records"].as_array().unwrap().len(), 2, "{results}");
    }
}

#[test]
fn standalone_metadata_survives_remember_and_can_be_changed_deliberately() {
    let (_dir, server) = test_server(None);
    run(&server, "put", json!({"key":"D:7","body":"agenda"}));
    let independent = json!({"key":"alias","body":"I met Barbara","standalone":true,
        "session_id":"D","turn_index":7,"request_id":"initial"});
    let saved = run(&server, "remember", independent.clone());
    let replaced = run(
        &server,
        "remember",
        json!({"key":"alias","body":"I met Cynthia"}),
    );
    assert_eq!(replaced["supersedes"], saved["id"]);
    assert_eq!(run(&server, "remember", independent)["id"], saved["id"]);
    let meta = run(&server, "get", json!({"key":"alias"}))["record"]["meta"].clone();
    assert_eq!(meta["standalone"], true);
    assert_eq!(meta["turn_index"], 7);
    assert_eq!(
        tool(
            &server,
            "remember",
            json!({"key":"alias","body":"I met Cynthia","standalone":false})
        )["isError"],
        true
    );
}

#[test]
fn remember_is_idempotent_inherits_fields_and_guards_known_versions() {
    let (_dir, s) = test_server(Some("me"));
    let key = "personal.preference.lang";
    let write = |args| run(&s, "remember", args);
    let first = write(json!({"key":key, "body":"中文", "tags":["pinned","local"],
        "source":"conversation", "entities":["A"], "role":"user", "timestamp_ms":10,
        "session_id":"abc","turn_index":3}));
    assert_eq!(first["status"], "created");
    let retry =
        write(json!({"key":key,"body":"中文","source":null,"tags":["local","pinned","local"]}));
    assert_eq!(retry["status"], "unchanged");
    assert_eq!(retry["id"], first["id"]);
    assert_eq!(retry["revision"], 1);
    let next = write(json!({"key":key, "expected_id":first["id"], "body":"English", "tags":null}));
    assert_eq!(next["status"], "replaced");
    assert_eq!(next["supersedes"], first["id"]);
    assert_eq!(next["revision"], 2);
    let active = run(&s, "get", json!({"key":key}))["record"].clone();
    assert_eq!(active["source"], "conversation");
    assert_eq!(
        active["meta"],
        json!({
            "tags":["pinned","local","preference"], "namespace":"me", "session_id":"abc",
            "turn_index":3,"timestamp_ms":10,"role":"user","entities":["A"]
        })
    );
    for invalid in [
        json!({"key":key,"body":"English","expected_id":first["id"]}),
        json!({"key":key,"body":"changed","expectedId":first["id"]}),
        json!({"key":key,"body":"other","namespace":"work"}),
        json!({"key":key,"body":"other","namespace":null}),
        json!({"key":"absent","body":"text","expected_id":"never"}),
        json!({"key":key,"body":"  "}),
        json!({"key":key,"body":"text","id":"explicit"}),
    ] {
        assert_eq!(tool(&s, "remember", invalid)["isError"], true);
    }
    assert_eq!(s.backend.revision().unwrap(), 2);
    let updated = write(json!({"key":key,"body":"English","source":"","tags":[],"entities":[]}));
    assert_eq!(updated["revision"], 3);
    let active = run(&s, "get", json!({"key":key}))["record"].clone();
    assert_eq!(active["meta"]["tags"], json!(["preference"]));
    assert_eq!(active["meta"]["entities"], json!([]));
    assert_eq!(active["source"], "");
    run(
        &s,
        "retract",
        json!({"key":key,"expected_id":updated["id"]}),
    );
    let restored = write(json!({"key":key,"body":"reintroduced"}));
    assert_eq!(restored["status"], "created");
    assert_eq!(restored["revision"], 5);
    assert_eq!(
        run(&s, "audit", json!({"key":key}))["versions"]
            .as_array()
            .unwrap()
            .len(),
        5
    );
}

#[test]
fn recall_mixes_ranked_and_recent_facts_with_one_budget_and_scope() {
    let (_dir, s) = test_server(Some("mine"));
    for (key, body) in [
        ("personal.preference.lang", "中文回答"),
        ("project.memoryh.tests", "cargo test"),
        ("project.other.tests", "unrelated"),
        ("session:1", "release checklist"),
    ] {
        run(
            &s,
            "remember",
            json!({"key":key,"body":body,"tags":["pinned"]}),
        );
    }
    run(
        &s,
        "put",
        json!({"key":"other","tags":["preference","pinned"],"body":"release","namespace":"work"}),
    );
    run(
        &s,
        "put",
        json!({"key":"hidden","tags":["preference"],"body":"release"}),
    );
    let ask = |args| run(&s, "recall", args);
    let mut args = json!({"query":"release", "project":"memoryh","tags":["pinned"],"top_k":3});
    let hits = ask(args.clone());
    let rows = hits["records"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0]["key"], "session:1");
    assert_eq!(rows[0]["reason"], "query");
    assert_eq!(rows[1]["key"], "project.memoryh.tests");
    assert_eq!(rows[1]["reason"], "background");
    assert_eq!(rows[2]["key"], "personal.preference.lang");
    assert_eq!(rows[2]["kind"], "preference");
    args["top_k"] = json!(1);
    assert_eq!(ask(args.clone())["records"][0], rows[0]);
    args["top_k"] = json!(5);
    args["query"] = json!("中文");
    let hit = ask(args.clone());
    assert_eq!(
        hit["count"], 2,
        "query and preference must not duplicate a record"
    );
    assert_eq!(hit["records"][0]["reason"], "query");
    args["max_chars"] = json!(5);
    let limited = ask(args.clone());
    assert_eq!(limited["records"][0]["body"], "中文");
    assert_eq!(limited["records"][1]["body"], "car");
    assert_eq!(limited["records"][0]["truncated"], true);
    args["include_preferences"] = json!(false);
    assert_eq!(ask(args.clone())["count"], 1);
    args["tags"] = json!(["pinned", "missing"]);
    assert_eq!(ask(args)["count"], 0);
    assert_eq!(ask(json!({"query":"release","namespace":null}))["count"], 0);
    for args in [
        json!({"query":"release","as_of_ms":0}),
        json!({"query":"release","namepsace":"work"}),
        json!({"query":"release","max_chars":0}),
        json!({"query":"release","project":""}),
        json!({"query":" "}),
    ] {
        assert_eq!(tool(&s, "recall", args)["isError"], true);
    }
    assert_eq!(
        ask(json!({"query":"release","as_of_ms":null}))["mode"],
        "store"
    );
}

#[test]
fn tagged_context_survives_sealed_segments_replacements_and_retractions() {
    let (dir, s) = test_server(None);
    let first = run(
        &s,
        "put",
        json!({"key":"old","body":"stale","tags":["preference"]}),
    );
    let retired = run(
        &s,
        "remember",
        json!({"key":"prefs.unused","body":"retire me"}),
    );
    run(&s, "put", json!({"key":"pad","body":"z ".repeat(1200)}));
    run(
        &s,
        "replace",
        json!({"key":"old","expected_id":first["id"],"body":"new","tags":["preference"]}),
    );
    run(
        &s,
        "retract",
        json!({"key":"prefs.unused","expected_id":retired["id"]}),
    );
    let other = run(
        &s,
        "remember",
        json!({"key":"project.m.build","body":"compile"}),
    );
    run(&s, "put", json!({"key":"pad2","body":"b ".repeat(1200)}));
    let check = |server: &Server| {
        let v = run(server, "recall", json!({"query":"different","project":"m"}));
        assert_eq!(v["count"], 2);
        assert_eq!(v["records"][0]["id"], other["id"]);
        assert_eq!(v["records"][1]["body"], "new");
    };
    check(&s);
    drop(s);
    let store = Store::open(dir.path(), Options::default()).unwrap();
    let s = Server::new(
        Backend::from_store(store),
        dir.path().to_owned(),
        VectorStorage::Fp32,
        None,
    );
    check(&s);
    let duplicate = run(
        &s,
        "remember",
        json!({"key":"project.m.build","body":"compile"}),
    );
    assert_eq!(duplicate["status"], "unchanged");
    assert_eq!(duplicate["revision"], other["revision"]);
}

#[test]
fn modern_requests_are_stateless_and_legacy_handshake_still_works() {
    let (_dir, s) = test_server(None);
    let send = |req: Value| s.handle_request(&req).unwrap();
    let mut request = json!({"jsonrpc":"2.0","id":1,"method":"server/discover","params":{
        "_meta": {"io.modelcontextprotocol/protocolVersion":protocol::CURRENT,
                   "io.modelcontextprotocol/clientCapabilities":{}}
    }});
    let discover = send(request.clone());
    assert_eq!(discover["result"]["resultType"], "complete");
    assert_eq!(
        discover["result"]["supportedVersions"][0],
        protocol::CURRENT
    );
    request["method"] = json!("tools/list");
    let tools = send(request.clone());
    assert_eq!(tools["result"]["tools"].as_array().unwrap().len(), 9);
    request["params"]["_meta"]["io.modelcontextprotocol/clientCapabilities"] = Value::Null;
    assert_eq!(send(request.clone())["error"]["code"], -32602);
    request["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"] = json!("2099-01-01");
    assert_eq!(send(request)["error"]["code"], -32022);
    let legacy = send(
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}),
    );
    assert_eq!(legacy["result"]["protocolVersion"], "2025-11-25");
    assert!(legacy["result"].get("resultType").is_none());
}

#[test]
fn ranked_ids_consume_their_context_quota_before_record_io() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(
        dir.path(),
        Options {
            cache_bytes: 0,
            ..Default::default()
        },
    )
    .unwrap()
    .into_shared();
    let rows = ["oldest", "middle", "needle"].map(|body| {
        Mutation::Put(
            Memory {
                key: body.into(),
                id: body.into(),
                body: body.into(),
                ..Default::default()
            }
            .with_metadata(MemoryMeta {
                tags: vec!["preference".into(), "project:repo".into()],
                ..Default::default()
            }),
        )
    });
    store.apply(&rows).unwrap();
    let (hits, extra) = store
        .retrieve_with_tagged_context(
            &[Query {
                text: "needle",
                embedding: None,
            }],
            &SearchOptions {
                top_k: 1,
                ..Default::default()
            },
            SearchMethod::Keywords,
            &MemoryFilter::default(),
            memoryh::TaggedContext {
                recent: &[("preference", 2), ("project:repo", 2)],
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].memory.id, "needle");
    assert_eq!(extra.len(), 1);
    assert_eq!(extra[0].memory.id, "middle");
}

#[test]
fn disabling_preferences_fills_the_top_hit_and_the_project_quota() {
    let (_dir, s) = test_server(None);
    let remember = |key, body| run(&s, "remember", json!({"key":key, "body":body}));
    remember("personal.preference.lang", "needle");
    remember(
        "history.1",
        "needle some more context about what happened in the coffee shop",
    );
    let best = |enabled| {
        let v = run(
            &s,
            "recall",
            json!({"query":"needle","top_k":1,"include_preferences":enabled}),
        );
        v["records"][0]["key"].clone()
    };
    assert_eq!(best(true), "personal.preference.lang");
    assert_eq!(best(false), "history.1");
    assert_eq!(best(true), "personal.preference.lang");

    remember("project.foo.old", "build");
    remember("project.foo.new", "deploy");
    run(
        &s,
        "remember",
        json!({"key":"project.foo.private","tags":["preference"],"body":"local"}),
    );
    let v = run(
        &s,
        "recall",
        json!({"query":"unknown","project":"foo","include_preferences":false}),
    );
    assert_eq!(v["count"], 2);
    assert_eq!(v["records"][0]["key"], "project.foo.new");
    assert_eq!(v["records"][1]["key"], "project.foo.old");
}

#[test]
fn disabling_preferences_removes_inherited_names_from_keyword_matches() {
    let (_dir, s) = test_server(None);
    run(
        &s,
        "remember",
        json!({"key":"prefs.author","body":"I met Barbara","entities":["Barbara"],
        "session_id":"story","turn_index":1}),
    );
    run(
        &s,
        "remember",
        json!({"key":"history.story","body":"She owns a bakery",
        "session_id":"story","turn_index":2}),
    );
    let ask = |enabled| {
        run(
            &s,
            "recall",
            json!({"query":"Barbara","include_preferences":enabled}),
        )
    };
    assert_eq!(ask(true)["count"], 2);
    assert_eq!(ask(false)["count"], 0);
    assert_eq!(ask(true)["count"], 2);
}

#[test]
fn store_opens_model_bound_directories_read_only_even_before_the_first_vector() {
    for marker in [
        Some("MEMORYH_EMBED_SPACE_test-v1"),
        Some("MEMORYH_EMBED_SPACE_custom.mhl"),
        Some("QWEN3_EMBEDDING_06B_MPS_FP16_V2"),
        Some("QWEN3_EMBEDDING_06B_INT8_V1"),
        None,
    ] {
        let dir = tempfile::tempdir().unwrap();
        if let Some(name) = marker {
            std::fs::write(dir.path().join(name), []).unwrap();
        }
        let mut db = Store::open(dir.path(), Options::default()).unwrap();
        if marker.is_none() {
            db.apply_with_embeddings(
                &[Mutation::Put(Memory {
                    id: "original".into(),
                    key: "project.demo.recipe".into(),
                    body: "cappuccino".into(),
                    ..Default::default()
                })],
                &[Some(&[1., 0.])],
            )
            .unwrap();
        }
        let rev = db.revision();
        let s = Server::new(
            Backend::from_store(db),
            dir.path().into(),
            VectorStorage::Fp32,
            None,
        );
        assert_eq!(run(&s, "audit", json!({}))["read_only"], true);
        let hello = s
            .handle_request(&json!({
                "jsonrpc":"2.0", "id":1, "method":"initialize", "params":{}
            }))
            .unwrap();
        let instructions = hello["result"]["instructions"].as_str().unwrap();
        assert!(instructions.contains("read-only"));
        assert!(!instructions.contains("memory_remember"));
        let list = s
            .handle_request(&json!({"jsonrpc":"2.0", "id":2, "method":"tools/list"}))
            .unwrap();
        let mut names: Vec<_> = list["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["name"].as_str().unwrap())
            .collect();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                "memory_audit",
                "memory_get",
                "memory_recall",
                "memory_search"
            ]
        );
        let key = "project.demo.recipe";
        for (name, args) in [
            ("remember", json!({"key":key, "body":"cappuccino"})),
            ("put", json!({"key":"other", "body":"espresso"})),
            (
                "replace",
                json!({"key":key, "body":"espresso", "expected_id":"original"}),
            ),
            ("retract", json!({"key":key, "expected_id":"original"})),
            ("compact", json!({})),
        ] {
            let response = tool(&s, name, args);
            assert_eq!(response["isError"], true, "{response}");
            assert!(
                response["content"][0]["text"]
                    .as_str()
                    .unwrap()
                    .contains("read-only")
            );
        }
        assert_eq!(s.backend.revision().unwrap(), rev);
        if marker.is_none() {
            assert_eq!(
                run(&s, "get", json!({"key":key}))["record"]["id"],
                "original"
            );
            assert_eq!(run(&s, "recall", json!({"query":"cappuccino"}))["count"], 1);
        }
    }
}

#[test]
fn cli_rejects_overflowing_sizes() {
    for field in ["--cache-mb", "--segment-mb"] {
        assert!(
            matches!(Config::from_args([SERVER_NAME.to_owned(), field.to_owned(), u64::MAX.to_string()]),
            Err(message) if message.contains("too large") || message.contains("integer"))
        );
    }
}

#[test]
fn null_typos_and_invalid_top_k_do_not_change_scope_or_execute() {
    let (_dir, s) = test_server(Some("team"));
    for name in ["remember", "put"] {
        let args = json!({"key":name,"body":"hello","namepsace":null});
        assert_eq!(tool(&s, name, args)["isError"], true);
    }
    assert_eq!(s.backend.revision().unwrap(), 0);
    run(
        &s,
        "remember",
        json!({"key":"a","body":"hello","namespace":null}),
    );
    for name in ["recall", "search"] {
        for args in [
            json!({"query":"hello","namepsace":null}),
            json!({"query":"hello","top_k":0}),
            json!({"query":"hello","top_k":51}),
            json!({"query":"hello","top_k":1.5}),
            json!({"query":"hello","top_k":-1}),
        ] {
            assert_eq!(tool(&s, name, args)["isError"], true);
        }
        for k in [1, 50] {
            let args = json!({"query":"hello","as_of_ms":null,"hybrid":null,
                "question_date":null,"top_k":k,"namespace":null});
            assert_eq!(run(&s, name, args)["count"], 1);
        }
        assert_eq!(run(&s, name, json!({"query":"hello"}))["count"], 0);
    }
}

#[test]
fn legacy_replace_inherits_the_guarded_records_scope_and_context() {
    let (_dir, s) = test_server(Some("server"));
    for (key, tag) in [
        ("personal.preference.lang", "preference"),
        ("project.demo.recipe", "project:demo"),
    ] {
        let initial = run(
            &s,
            "remember",
            json!({"key":key,"body":"original","source":"file",
            "namespace":"custom","tags":["pinned"],"entities":["Barbara"],"role":"user",
            "timestamp_ms":2345,"session_id":key,"turn_index":7}),
        );
        let get = || run(&s, "get", json!({"key":key}))["record"].clone();
        let old = get();
        let edit = json!({"key":key,"expected_id":initial["id"],"body":"edited"});
        let second = run(&s, "replace", edit.clone());
        assert_eq!(get()["meta"], old["meta"]);
        assert_eq!(get()["source"], "file");
        assert_eq!(tool(&s, "replace", edit)["isError"], true);
        run(
            &s,
            "replace",
            json!({"key":key,"expected_id":second["id"],
            "body":"corrected","tags":[],"entities":[],"source":""}),
        );
        assert_eq!(get()["meta"]["tags"], json!([tag]));
        assert_eq!(get()["meta"]["entities"], json!([]));
        assert_eq!(get()["source"], "");
        if tag == "preference" {
            assert_eq!(
                run(
                    &s,
                    "recall",
                    json!({"query":"corrected","include_preferences":false,"namespace":"custom"})
                )["count"],
                0
            );
        }
    }
}

#[test]
fn concurrent_audit_and_edits_share_one_revision() {
    let (_dir, s) = test_server(None);
    let first = run(&s, "remember", json!({"key":"a", "body":"seed"}));
    let gate = std::sync::Barrier::new(5);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            gate.wait();
            let mut active = first;
            for n in 0..80 {
                active = run(
                    &s,
                    "replace",
                    json!({"key":"a", "body":n.to_string(), "expected_id":active["id"]}),
                );
            }
        });
        for _ in 0..4 {
            scope.spawn(|| {
                gate.wait();
                for n in 0..80 {
                    let audit = run(&s, "audit", json!({"key":"a", "include_records":n%10==0}));
                    let list = audit["versions"].as_array().unwrap();
                    let last = list.last().unwrap();
                    assert_eq!(audit["current_revision"], last["revision"]);
                    assert_eq!(audit["current_revision"], list.len());
                    if n % 10 == 0 {
                        assert_eq!(last["id"], last["record"]["id"]);
                    }
                }
            });
        }
    });
    let audit = run(&s, "audit", json!({"key":"a"}));
    assert_eq!(audit["current_revision"], 81);
    assert_eq!(audit["versions"].as_array().unwrap().len(), 81);
}

#[test]
fn remember_retries_do_not_restore_superseded_or_retracted_facts() {
    let (dir, s) = test_server(Some("mine"));
    let key = "personal.preference.lang";
    let basic = json!({"key":key, "body":"中文"});
    let first = run(&s, "remember", basic.clone());
    let edit = json!({"key":key,"body":"English","expected_id":first["id"],
        "request_id":"client-b/1","tags":["user","local"]});
    let next = run(&s, "remember", edit.clone());
    assert_eq!(next["revision"], 2);
    // Replaying the legacy create must not silently overwrite a later edit.
    assert_eq!(tool(&s, "remember", basic.clone())["isError"], true);
    assert_eq!(
        run(&s, "get", json!({"key":key}))["record"]["id"],
        next["id"]
    );
    let mut reordered = edit.clone();
    reordered["tags"] = json!(["local", "user", "local"]);
    reordered["namespace"] = json!("mine");
    reordered["source"] = Value::Null;
    let replay = run(&s, "remember", reordered);
    assert_eq!(replay["id"], next["id"]);
    assert_eq!(replay["replayed"], true);
    assert_eq!(replay["active"], true);
    for (field, value) in [
        ("key", json!("different")),
        ("body", json!("Cantonese")),
        ("tags", json!([])),
        ("namespace", Value::Null),
        ("expected_id", next["id"].clone()),
    ] {
        let mut bad = edit.clone();
        bad[field] = value;
        assert_eq!(tool(&s, "remember", bad)["isError"], true);
    }
    for id in [json!(""), json!("  "), json!("x".repeat(129)), json!(1)] {
        assert_eq!(
            tool(
                &s,
                "remember",
                json!({"key":key,"body":"oops","request_id":id})
            )["isError"],
            true
        );
    }
    assert_eq!(s.backend.revision().unwrap(), 2);
    // A distinct request that does not change content still needs its own
    // durable result. It must not turn into a write on a later retry.
    let duplicate = json!({"key":key,"body":"English","request_id":"client-a/no-op"});
    assert_eq!(
        run(&s, "remember", duplicate.clone())["status"],
        "unchanged"
    );
    let restored = run(
        &s,
        "remember",
        json!({"key":key,"body":"中文","expected_id":next["id"]}),
    );
    assert_eq!(restored["revision"], 3);
    run(
        &s,
        "retract",
        json!({"key":key,"expected_id":restored["id"]}),
    );
    run(
        &s,
        "compact",
        json!({"rotate_active":true,"archive_keep_recent":0}),
    );
    drop(s);
    let s = Server::new(
        Backend::from_store(Store::open(dir.path(), Options::default()).unwrap()),
        dir.path().into(),
        VectorStorage::Fp32,
        Some("mine".into()),
    );
    for (args, status) in [(edit, "replaced"), (duplicate, "unchanged")] {
        let prior = run(&s, "remember", args);
        assert_eq!(prior["status"], status);
        assert_eq!(prior["replayed"], true);
        assert_eq!(prior["active"], false);
        assert_eq!(prior["id"], next["id"]);
        assert_eq!(prior["revision"], 2);
    }
    assert_eq!(tool(&s, "remember", basic)["isError"], true);
    assert_eq!(run(&s, "get", json!({"key":key}))["found"], false);
    assert_eq!(s.backend.revision().unwrap(), 4);
    let intentional = run(
        &s,
        "remember",
        json!({"key":key,"body":"中文","request_id":"client-a/restore"}),
    );
    assert_eq!(intentional["revision"], 5);
}

#[test]
fn concurrent_request_id_reuse_binds_exactly_one_payload() {
    let (_dir, s) = test_server(None);
    let key = "project.demo.format";
    let args = |body| json!({"key":key, "request_id":"same", "body":body});
    for (field, empty) in [("role", "   "), ("session_id", "")] {
        let mut invalid = args("invalid");
        invalid[field] = json!(empty);
        assert_eq!(tool(&s, "remember", invalid)["isError"], true);
    }
    let barrier = std::sync::Barrier::new(8);
    let replies = std::thread::scope(|scope| {
        let clients = (0..8)
            .map(|i| {
                let body = if i % 2 == 0 { "json" } else { "text" };
                let (s, barrier) = (&s, &barrier);
                scope.spawn(move || {
                    barrier.wait();
                    (body, tool(s, "remember", args(body)))
                })
            })
            .collect::<Vec<_>>();
        clients
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect::<Vec<_>>()
    });
    let active = run(&s, "get", json!({"key":key}))["record"].clone();
    assert_eq!(s.backend.revision().unwrap(), 1);
    let mut replays = 0;
    for (body, reply) in replies {
        if active["body"] == body {
            assert_eq!(reply["structuredContent"]["id"], active["id"], "{reply}");
            replays += usize::from(reply["structuredContent"]["replayed"] == true);
        } else {
            assert_eq!(reply["isError"], true, "{reply}");
            assert!(
                reply["content"][0]["text"]
                    .as_str()
                    .unwrap()
                    .contains("different arguments")
            );
        }
    }
    assert_eq!(replays, 3);
}

#[test]
fn interrupted_request_recovers_only_against_its_reserved_head() {
    let (dir, s) = test_server(None);
    let mut requests = Vec::new();
    for key in ["uncontested", "contested", "reused-id"] {
        let args = json!({"key":key, "body":"reserved","request_id":key});
        let map = args.as_object().unwrap();
        let request = retry::Request::parse(map, None).unwrap();
        let next = s.build_memory(map, None).unwrap();
        let (plan, retry) = s
            .requests
            .bind(&s.dir, &request, || {
                Ok(retry::Reservation::new(0, None, &next, false))
            })
            .unwrap();
        assert!(!retry);
        requests.push((args, plan.id));
    }
    // Stop before the primary WAL write. Another operation wins the second key.
    run(&s, "put", json!({"key":"contested","body":"winner"}));
    run(
        &s,
        "put",
        json!({"key":"reused-id","id":requests[2].1,"body":"unrelated"}),
    );
    drop(s);
    let s = Server::new(
        Backend::from_store(Store::open(dir.path(), Options::default()).unwrap()),
        dir.path().into(),
        VectorStorage::Fp32,
        None,
    );
    let written = run(&s, "remember", requests[0].0.clone());
    assert_eq!(written["id"], requests[0].1);
    assert_eq!(written["revision"], 3);
    assert_eq!(tool(&s, "remember", requests[1].0.clone())["isError"], true);
    assert_eq!(tool(&s, "remember", requests[2].0.clone())["isError"], true);
    assert_eq!(
        run(&s, "get", json!({"key":"contested"}))["record"]["body"],
        "winner"
    );
    assert_eq!(s.backend.revision().unwrap(), 3);
}

#[test]
fn pending_create_cannot_cross_a_create_retract_cycle_even_after_restart() {
    for explicit in [false, true] {
        let (dir, s) = test_server(None);
        let key = "prefs.language";
        let mut args = json!({"key":key, "body":"loser"});
        if explicit {
            args["request_id"] = json!("lost");
        }
        let map = args.as_object().unwrap();
        let request = retry::Request::parse(map, None).unwrap();
        let next = s.build_memory(map, None).unwrap();
        let (snapshot, current) = s.backend.get_with_revision(key).unwrap();
        assert!(current.is_none());
        s.requests
            .bind(&s.dir, &request, || {
                Ok(retry::Reservation::new(snapshot, None, &next, false))
            })
            .unwrap();
        let winner = run(&s, "remember", json!({"key":key,"body":"winner"}));
        assert_eq!(tool(&s, "remember", args.clone())["isError"], true);
        run(
            &s,
            "retract",
            json!({"key":key, "expected_id":winner["id"]}),
        );
        drop(s);
        let s = Server::new(
            Backend::from_store(Store::open(dir.path(), Options::default()).unwrap()),
            dir.path().into(),
            VectorStorage::Fp32,
            None,
        );
        assert_eq!(tool(&s, "remember", args.clone())["isError"], true);
        assert!(s.backend.get(key).unwrap().is_none());
        assert_eq!(s.backend.revision().unwrap(), 2);
        args["request_id"] = json!("new-intent");
        assert_eq!(run(&s, "remember", args)["revision"], 3);
    }
}

#[test]
fn migrated_keys_replay_only_verified_receipts_without_resuming_writes() {
    use super::retry::{Request, Reservation};
    let (dir, s) = test_server(None);
    let old = "__derived__/saved";
    let new = "legacy/saved";
    run(&s, "put", json!({"key":new,"id":"v1","body":"saved"}));
    let args = |token: &str| json!({"key":old,"body":"saved","request_id":token});
    for (token, id) in [("done", "v1"), ("pending", "never-committed")] {
        let request = Request::parse(args(token).as_object().unwrap(), None).unwrap();
        let proposed = Memory {
            key: old.into(),
            id: id.into(),
            body: "saved".into(),
            ..Default::default()
        };
        s.requests
            .bind(dir.path(), &request, || {
                Ok(Reservation::new(0, None, &proposed, false))
            })
            .unwrap();
    }
    assert_eq!(tool(&s, "remember", args("done"))["isError"], true);
    std::fs::write(
        dir.path().join(".memoryh-key-map-v1.json"),
        json!({old:new}).to_string(),
    )
    .unwrap();
    let replayed = run(&s, "remember", args("done"));
    assert_eq!(replayed["key"], new);
    assert_eq!(replayed["id"], "v1");
    assert_eq!(replayed["active"], true);
    assert_eq!(replayed["replayed"], true);
    let mut changed = args("done");
    changed["body"] = json!("changed");
    for rejected in [changed, args("pending"), args("fresh")] {
        assert_eq!(tool(&s, "remember", rejected)["isError"], true);
    }
    assert_eq!(s.backend.revision().unwrap(), 1);
    run(&s, "retract", json!({"key":new,"expected_id":"v1"}));
    assert_eq!(run(&s, "remember", args("done"))["active"], false);
    assert!(s.backend.get(old).unwrap().is_none());
    assert!(s.backend.get(new).unwrap().is_none());
    assert_eq!(s.backend.revision().unwrap(), 2);
}

#[test]
fn reserved_keys_are_rejected_without_claiming_a_request_id() {
    let (dir, s) = test_server(None);
    let key = "__derived__/saved";
    for (name, args) in [
        (
            "remember",
            json!({"key":key,"body":"legacy","request_id":"unused"}),
        ),
        ("put", json!({"key":key,"body":"legacy"})),
        (
            "replace",
            json!({"key":key,"body":"legacy","expected_id":"never"}),
        ),
        ("retract", json!({"key":key,"expected_id":"never"})),
    ] {
        let reply = tool(&s, name, args);
        assert_eq!(reply["isError"], true, "{reply}");
        assert!(
            reply["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("reserved derived-view key"),
            "{reply}"
        );
    }
    assert_eq!(
        tool(
            &s,
            "remember",
            json!({"key":"ok","body":"fresh","request_id":"unused","expected_id":""})
        )["isError"],
        true
    );
    assert_eq!(s.backend.revision().unwrap(), 0);
    assert!(!dir.path().join(".memoryh-mcp-requests-v1").exists());
    assert_eq!(
        run(
            &s,
            "remember",
            json!({"key":"ok","body":"fresh","request_id":"unused"})
        )["revision"],
        1
    );
}

#[test]
fn rejected_preconditions_bind_intent_across_restart() {
    let (dir, s) = test_server(Some("mine"));
    let mut declined = Vec::new();
    for (i, guarded) in [false, true].into_iter().enumerate() {
        for explicit in [false, true] {
            let key = format!("case-{i}-{explicit}");
            let mut args = json!({"key":key, "body":"declined"});
            if explicit {
                args["request_id"] = json!(key);
            }
            if guarded {
                args["expected_id"] = json!(format!("future-{key}"));
            } else {
                run(
                    &s,
                    "put",
                    json!({"key":key,"id":key,"namespace":"other","body":"taken"}),
                );
            }
            let error = tool(&s, "remember", args.clone());
            assert_eq!(error["isError"], true, "{error}");
            if guarded {
                run(
                    &s,
                    "put",
                    json!({"key":key,"id":args["expected_id"],"body":"new"}),
                );
            } else {
                run(&s, "retract", json!({"key":key,"expected_id":key}));
            }
            declined.push((args, error["content"][0]["text"].clone()));
        }
    }
    let revision = s.backend.revision().unwrap();
    drop(s);
    let s = Server::new(
        Backend::from_store(Store::open(dir.path(), Options::default()).unwrap()),
        dir.path().into(),
        VectorStorage::Fp32,
        Some("mine".into()),
    );
    for (args, reason) in &declined {
        let error = tool(&s, "remember", args.clone());
        assert_eq!(error["isError"], true, "{error}");
        assert_eq!(error["content"][0]["text"], *reason);
        if let Some(token) = args.get("request_id") {
            let other = json!({"key":"other","body":"different","request_id":token});
            let reply = tool(&s, "remember", other);
            assert!(
                reply["content"][0]["text"]
                    .as_str()
                    .unwrap()
                    .contains("different arguments")
            );
        }
    }
    assert_eq!(s.backend.revision().unwrap(), revision);
    for (i, (mut args, _)) in declined.into_iter().enumerate() {
        args["request_id"] = json!(format!("fresh-{i}"));
        let reply = run(&s, "remember", args);
        assert_eq!(reply["revision"], revision + i as u64 + 1);
    }
}

#[test]
fn guarded_saves_without_tokens_still_require_a_live_guard_on_replay() {
    let (_dir, s) = test_server(None);
    run(&s, "put", json!({"key":"k","id":"v1","body":"start"}));
    let mut args = json!({"key":"k","expected_id":"v1","body":"start"});
    for _ in 0..2 {
        assert_eq!(run(&s, "remember", args.clone())["status"], "unchanged");
    }
    args["body"] = json!("next");
    assert_eq!(run(&s, "remember", args.clone())["status"], "replaced");
    assert_eq!(tool(&s, "remember", args)["isError"], true);
    assert_eq!(s.backend.revision().unwrap(), 2);
}

#[test]
fn definite_coordinate_conflict_survives_release_and_restart() {
    let (dir, s) = test_server(None);
    let first = run(
        &s,
        "remember",
        json!({"key":"first","session_id":"s","turn_index":7,"body":"first"}),
    );
    let mut args =
        json!({"key":"second","session_id":"s","turn_index":7,"body":"second","request_id":"r"});
    let failure = tool(&s, "remember", args.clone());
    assert!(
        failure["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("coordinate")
    );
    run(
        &s,
        "retract",
        json!({"key":"first","expected_id":first["id"]}),
    );
    drop(s);
    let s = Server::new(
        Backend::from_store(Store::open(dir.path(), Options::default()).unwrap()),
        dir.path().into(),
        VectorStorage::Fp32,
        None,
    );
    assert_eq!(tool(&s, "remember", args.clone())["isError"], true);
    assert_eq!(s.backend.revision().unwrap(), 2);
    args["request_id"] = json!("intentional");
    assert_eq!(run(&s, "remember", args)["revision"], 3);
}

#[test]
fn unguarded_remember_stays_idempotent_when_fact_is_active_after_restore_or_conflict() {
    let (dir, s) = test_server(Some("mine"));
    let key = "prefs.theme";

    // 1. Create -> supersede -> restore with different tags still conflicts -> restore matching tags is unchanged.
    let v1 = run(
        &s,
        "remember",
        json!({"key":key,"body":"dark","tags":["ui"]}),
    );
    assert_eq!(v1["status"], "created");
    let v2 = run(&s, "remember", json!({"key":key,"body":"light"}));
    assert_eq!(v2["status"], "replaced");
    let v3 = run(
        &s,
        "remember",
        json!({"key":key,"body":"dark","tags":[],"expected_id":v2["id"]}),
    );
    assert_eq!(v3["status"], "replaced");
    assert_eq!(
        tool(
            &s,
            "remember",
            json!({"key":key,"body":"dark","tags":["ui"]})
        )["isError"],
        true
    );
    let v4 = run(
        &s,
        "remember",
        json!({"key":key,"body":"dark","tags":["ui"],"expected_id":v3["id"]}),
    );
    let same = run(
        &s,
        "remember",
        json!({"key":key,"body":"dark","tags":["ui"]}),
    );
    assert_eq!(same["status"], "unchanged");
    assert_eq!(same["id"], v4["id"]);
    assert_eq!(same["revision"], v4["revision"]);

    // 2. Transient conflict rejects an unguarded auto-slot; once active matches, repeat is unchanged.
    let k2 = "prefs.font";
    let loser = json!({"key":k2,"body":"mono"});
    let req = retry::Request::parse(loser.as_object().unwrap(), Some("mine")).unwrap();
    let next = s.build_memory(loser.as_object().unwrap(), None).unwrap();
    s.requests
        .bind(&s.dir, &req, || {
            Ok(retry::Reservation::new(0, None, &next, false))
        })
        .unwrap();
    let winner = run(&s, "remember", json!({"key":k2,"body":"serif"}));
    assert_eq!(tool(&s, "remember", loser.clone())["isError"], true);
    let switched = run(
        &s,
        "remember",
        json!({"key":k2,"body":"mono","expected_id":winner["id"]}),
    );
    let rev_before = s.backend.revision().unwrap();
    drop(s);
    let s = Server::new(
        Backend::from_store(Store::open(dir.path(), Options::default()).unwrap()),
        dir.path().into(),
        VectorStorage::Fp32,
        Some("mine".into()),
    );
    let idempotent = run(&s, "remember", loser.clone());
    assert_eq!(idempotent["status"], "unchanged");
    assert_eq!(idempotent["id"], switched["id"]);
    assert_eq!(s.backend.revision().unwrap(), rev_before);
    // Retracting the key still prevents the rejected unguarded save from resurrecting it.
    run(
        &s,
        "retract",
        json!({"key":k2,"expected_id":switched["id"]}),
    );
    assert_eq!(tool(&s, "remember", loser)["isError"], true);

    // 3. An interrupted unguarded reservation recovers directly when the active fact already matches,
    //    and records rejection so later retractions cannot resurrect it.
    let k3 = "prefs.density";
    let pending = json!({"key":k3,"body":"compact"});
    let req3 = retry::Request::parse(pending.as_object().unwrap(), Some("mine")).unwrap();
    let next3 = s.build_memory(pending.as_object().unwrap(), None).unwrap();
    s.requests
        .bind(&s.dir, &req3, || {
            Ok(retry::Reservation::new(0, None, &next3, false))
        })
        .unwrap();
    let first = run(&s, "remember", json!({"key":k3,"body":"spacious"}));
    let matched = run(
        &s,
        "remember",
        json!({"key":k3,"body":"compact","expected_id":first["id"]}),
    );
    let rev_before = s.backend.revision().unwrap();
    let direct = run(&s, "remember", pending.clone());
    assert_eq!(direct["status"], "unchanged");
    assert_eq!(direct["id"], matched["id"]);
    assert_eq!(direct["revision"], matched["revision"]);
    assert_eq!(s.backend.revision().unwrap(), rev_before);
    run(&s, "retract", json!({"key":k3,"expected_id":matched["id"]}));
    assert_eq!(tool(&s, "remember", pending)["isError"], true);

    // 4. An interrupted explicit reservation is also durably rejected when superseded.
    let k4 = "prefs.keymap";
    let initial = run(&s, "remember", json!({"key":k4,"body":"vim"}));
    let explicit = json!({"key":k4,"body":"helix","request_id":"req-dead"});
    let req4 = retry::Request::parse(explicit.as_object().unwrap(), Some("mine")).unwrap();
    let head4 = s.backend.get(k4).unwrap();
    let next4 = s
        .build_memory(
            explicit.as_object().unwrap(),
            head4.as_ref().map(|r| &r.memory),
        )
        .unwrap();
    s.requests
        .bind(&s.dir, &req4, || {
            Ok(retry::Reservation::new(
                initial["revision"].as_u64().unwrap(),
                head4.as_ref(),
                &next4,
                false,
            ))
        })
        .unwrap();
    run(
        &s,
        "remember",
        json!({"key":k4,"body":"emacs","expected_id":initial["id"]}),
    );
    assert_eq!(tool(&s, "remember", explicit.clone())["isError"], true);
    let repeat = tool(&s, "remember", explicit);
    assert_eq!(repeat["isError"], true);
    assert!(
        repeat["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("previously failed"),
        "{repeat}"
    );
}

#[test]
fn initialize_fallback_and_empty_preference_suffixes() {
    let (_dir, s) = test_server(None);
    let fallback = s
        .handle_request(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2099-01-01"}
        }))
        .unwrap();
    assert_eq!(fallback["result"]["protocolVersion"], "2025-11-25");

    for key in ["personal.preference.", "prefs.", "project.demo."] {
        run(&s, "remember", json!({"key":key,"body":"empty suffix"}));
        let rec = run(&s, "get", json!({"key":key}))["record"].clone();
        assert!(
            rec.get("meta").is_none(),
            "{key} should not auto-tag: {rec}"
        );
    }

    run(&s, "put", json!({"key":"prefs.tea","body":"oolong"}));
    run(
        &s,
        "put",
        json!({"key":"project.demo.owner","body":"alice"}),
    );
    let tea = run(&s, "get", json!({"key":"prefs.tea"}))["record"].clone();
    assert_eq!(tea["meta"]["tags"], json!(["preference"]));
    let owner = run(&s, "get", json!({"key":"project.demo.owner"}))["record"].clone();
    assert_eq!(owner["meta"]["tags"], json!(["project:demo"]));
    let no_prefs = run(
        &s,
        "recall",
        json!({"query":"oolong","include_preferences":false,"project":"demo"}),
    );
    let keys: Vec<_> = no_prefs["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|r| r["key"].as_str())
        .collect();
    assert!(!keys.contains(&"prefs.tea"));
    assert!(keys.contains(&"project.demo.owner"));
}

#[test]
fn concurrent_same_slot_retry_cannot_commit_after_coordinate_rejection() {
    use std::sync::{Arc, mpsc};
    use std::time::Duration;
    let (_dir, s) = test_server(None);
    let s = Arc::new(s);
    let first = run(
        &s,
        "remember",
        json!({"key":"first","session_id":"s","turn_index":7,"body":"first"}),
    );
    let args =
        json!({"key":"second","session_id":"s","turn_index":7,"body":"second","request_id":"r1"});
    let req = retry::Request::parse(args.as_object().unwrap(), None).unwrap();

    // Hold the slot lock to simulate an in-flight call that fails and rejects the slot.
    let guard = s.requests.lock_slot(&req);
    let next = s.build_memory(args.as_object().unwrap(), None).unwrap();
    let (plan, _) = s
        .requests
        .bind(&s.dir, &req, || {
            Ok(retry::Reservation::new(
                first["revision"].as_u64().unwrap(),
                None,
                &next,
                false,
            ))
        })
        .unwrap();

    let (tx, rx) = mpsc::channel();
    let s2 = Arc::clone(&s);
    let args2 = args.clone();
    let waiter = std::thread::spawn(move || {
        let reply = tool(&s2, "remember", args2);
        tx.send(reply).unwrap();
    });
    // The sibling retry must block while the first attempt owns the slot.
    assert!(rx.recv_timeout(Duration::from_millis(50)).is_err());

    // First attempt records coordinate rejection and releases the slot; then "first" is retracted.
    s.requests.reject(&s.dir, &req, plan).unwrap();
    drop(guard);
    run(
        &s,
        "retract",
        json!({"key":"first","expected_id":first["id"]}),
    );

    let sibling = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    waiter.join().unwrap();
    assert_eq!(sibling["isError"], true, "{sibling}");
    assert_eq!(run(&s, "get", json!({"key":"second"}))["found"], false);
    assert_eq!(s.backend.revision().unwrap(), 2);
}
