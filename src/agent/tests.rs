use super::*;
use crate::{Options, Store};

pub(super) fn test_service(namespace: Option<&str>) -> (tempfile::TempDir, MemoryService) {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(
        dir.path(),
        Options {
            segment_bytes: 2048,
            vector_storage: VectorStorage::CompactSq8,
            ..Default::default()
        },
    )
    .unwrap();
    (
        dir,
        MemoryService::from_store(store).with_namespace(namespace.map(str::to_owned)),
    )
}

fn try_run(service: &MemoryService, op: Operation, args: Value) -> Result<Value, ServiceError> {
    service.execute(op, args.as_object().unwrap())
}

fn run(service: &MemoryService, op: Operation, args: Value) -> Value {
    try_run(service, op, args).unwrap()
}

#[test]
fn interrupted_request_recovers_only_against_its_reserved_head() {
    let (dir, s) = test_service(None);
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
    run(
        &s,
        Operation::Put,
        json!({"key":"contested","body":"winner"}),
    );
    run(
        &s,
        Operation::Put,
        json!({"key":"reused-id","id":requests[2].1,"body":"unrelated"}),
    );
    drop(s);
    let s = MemoryService::from_store(Store::open(dir.path(), Options::default()).unwrap());
    let written = run(&s, Operation::Remember, requests[0].0.clone());
    assert_eq!(written["id"], requests[0].1);
    assert_eq!(written["revision"], 3);
    assert!(try_run(&s, Operation::Remember, requests[1].0.clone()).is_err());
    assert!(try_run(&s, Operation::Remember, requests[2].0.clone()).is_err());
    assert_eq!(
        run(&s, Operation::Get, json!({"key":"contested"}))["record"]["body"],
        "winner"
    );
    assert_eq!(s.backend.revision().unwrap(), 3);
}

#[test]
fn pending_create_cannot_cross_a_create_retract_cycle_even_after_restart() {
    for explicit in [false, true] {
        let (dir, s) = test_service(None);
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
        let winner = run(&s, Operation::Remember, json!({"key":key,"body":"winner"}));
        assert!(try_run(&s, Operation::Remember, args.clone()).is_err());
        run(
            &s,
            Operation::Retract,
            json!({"key":key, "expected_id":winner["id"]}),
        );
        drop(s);
        let s = MemoryService::from_store(Store::open(dir.path(), Options::default()).unwrap());
        assert!(try_run(&s, Operation::Remember, args.clone()).is_err());
        assert!(s.backend.get(key).unwrap().is_none());
        assert_eq!(s.backend.revision().unwrap(), 2);
        args["request_id"] = json!("new-intent");
        assert_eq!(run(&s, Operation::Remember, args)["revision"], 3);
    }
}

#[test]
fn migrated_keys_replay_only_verified_receipts_without_resuming_writes() {
    use super::retry::{Request, Reservation};
    let (dir, s) = test_service(None);
    let old = "__derived__/saved";
    let new = "legacy/saved";
    run(
        &s,
        Operation::Put,
        json!({"key":new,"id":"v1","body":"saved"}),
    );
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
    assert!(try_run(&s, Operation::Remember, args("done")).is_err());
    std::fs::write(
        dir.path().join(".memoryh-key-map-v1.json"),
        json!({old:new}).to_string(),
    )
    .unwrap();
    let replayed = run(&s, Operation::Remember, args("done"));
    assert_eq!(replayed["key"], new);
    assert_eq!(replayed["id"], "v1");
    assert_eq!(replayed["active"], true);
    assert_eq!(replayed["replayed"], true);
    let mut changed = args("done");
    changed["body"] = json!("changed");
    for rejected in [changed, args("pending"), args("fresh")] {
        assert!(try_run(&s, Operation::Remember, rejected).is_err());
    }
    assert_eq!(s.backend.revision().unwrap(), 1);
    run(
        &s,
        Operation::Retract,
        json!({"key":new,"expected_id":"v1"}),
    );
    assert_eq!(run(&s, Operation::Remember, args("done"))["active"], false);
    assert!(s.backend.get(old).unwrap().is_none());
    assert!(s.backend.get(new).unwrap().is_none());
    assert_eq!(s.backend.revision().unwrap(), 2);
}

#[test]
fn unguarded_remember_stays_idempotent_when_fact_is_active_after_restore_or_conflict() {
    let (dir, s) = test_service(Some("mine"));
    let key = "prefs.theme";

    // 1. Create -> supersede -> restore with different tags still conflicts -> restore matching tags is unchanged.
    let v1 = run(
        &s,
        Operation::Remember,
        json!({"key":key,"body":"dark","tags":["ui"]}),
    );
    assert_eq!(v1["status"], "created");
    let v2 = run(&s, Operation::Remember, json!({"key":key,"body":"light"}));
    assert_eq!(v2["status"], "replaced");
    let v3 = run(
        &s,
        Operation::Remember,
        json!({"key":key,"body":"dark","tags":[],"expected_id":v2["id"]}),
    );
    assert_eq!(v3["status"], "replaced");
    assert!(
        try_run(
            &s,
            Operation::Remember,
            json!({"key":key,"body":"dark","tags":["ui"]})
        )
        .is_err()
    );
    let v4 = run(
        &s,
        Operation::Remember,
        json!({"key":key,"body":"dark","tags":["ui"],"expected_id":v3["id"]}),
    );
    let same = run(
        &s,
        Operation::Remember,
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
    let winner = run(&s, Operation::Remember, json!({"key":k2,"body":"serif"}));
    assert!(try_run(&s, Operation::Remember, loser.clone()).is_err());
    let switched = run(
        &s,
        Operation::Remember,
        json!({"key":k2,"body":"mono","expected_id":winner["id"]}),
    );
    let rev_before = s.backend.revision().unwrap();
    drop(s);
    let s = MemoryService::from_store(Store::open(dir.path(), Options::default()).unwrap())
        .with_namespace(Some("mine".into()));
    let idempotent = run(&s, Operation::Remember, loser.clone());
    assert_eq!(idempotent["status"], "unchanged");
    assert_eq!(idempotent["id"], switched["id"]);
    assert_eq!(s.backend.revision().unwrap(), rev_before);
    // Retracting the key still prevents the rejected unguarded save from resurrecting it.
    run(
        &s,
        Operation::Retract,
        json!({"key":k2,"expected_id":switched["id"]}),
    );
    assert!(try_run(&s, Operation::Remember, loser).is_err());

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
    let first = run(&s, Operation::Remember, json!({"key":k3,"body":"spacious"}));
    let matched = run(
        &s,
        Operation::Remember,
        json!({"key":k3,"body":"compact","expected_id":first["id"]}),
    );
    let rev_before = s.backend.revision().unwrap();
    let direct = run(&s, Operation::Remember, pending.clone());
    assert_eq!(direct["status"], "unchanged");
    assert_eq!(direct["id"], matched["id"]);
    assert_eq!(direct["revision"], matched["revision"]);
    assert_eq!(s.backend.revision().unwrap(), rev_before);
    run(
        &s,
        Operation::Retract,
        json!({"key":k3,"expected_id":matched["id"]}),
    );
    assert!(try_run(&s, Operation::Remember, pending).is_err());

    // 4. An interrupted explicit reservation is also durably rejected when superseded.
    let k4 = "prefs.keymap";
    let initial = run(&s, Operation::Remember, json!({"key":k4,"body":"vim"}));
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
        Operation::Remember,
        json!({"key":k4,"body":"emacs","expected_id":initial["id"]}),
    );
    assert!(try_run(&s, Operation::Remember, explicit.clone()).is_err());
    let repeat = try_run(&s, Operation::Remember, explicit);
    assert!(
        repeat
            .unwrap_err()
            .to_string()
            .contains("previously failed")
    );
}

#[test]
fn concurrent_same_slot_retry_cannot_commit_after_coordinate_rejection() {
    use std::sync::{Arc, mpsc};
    use std::time::Duration;
    let (_dir, s) = test_service(None);
    let s = Arc::new(s);
    let first = run(
        &s,
        Operation::Remember,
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
        let reply = try_run(&s2, Operation::Remember, args2);
        tx.send(reply).unwrap();
    });
    // The sibling retry must block while the first attempt owns the slot.
    assert!(rx.recv_timeout(Duration::from_millis(50)).is_err());

    // First attempt records coordinate rejection and releases the slot; then "first" is retracted.
    s.requests.reject(&s.dir, &req, plan).unwrap();
    drop(guard);
    run(
        &s,
        Operation::Retract,
        json!({"key":"first","expected_id":first["id"]}),
    );

    let sibling = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    waiter.join().unwrap();
    assert!(sibling.is_err());
    assert_eq!(
        run(&s, Operation::Get, json!({"key":"second"}))["found"],
        false
    );
    assert_eq!(s.backend.revision().unwrap(), 2);
}

#[test]
fn duplicate_receipts_survive_sealing_replacements_retractions_and_restart() {
    let (dir, s) = test_service(Some("team"));
    let same = "Run both themes before release.";
    let original = run(
        &s,
        Operation::Put,
        json!({"key":"checks","body":same,"tags":["ui"]}),
    );
    // Produce retired and sealed postings with the same tokens and different bytes.
    for n in 0..40 {
        run(
            &s,
            Operation::Put,
            json!({"key":format!("order{n}"),"body":"Release before run both themes."}),
        );
    }
    let rev = s.revision().unwrap();
    drop(s);
    let open = || {
        MemoryService::from_store(Store::open(dir.path(), Options::default()).unwrap())
            .with_namespace(Some("team".into()))
    };
    let s = open();
    let request = json!({"key":"alias","body":same,"request_id":"dedup","tags":["other"]});
    let duplicate = run(&s, Operation::Remember, request.clone());
    assert_eq!(
        duplicate,
        json!({"key":"checks","id":original["id"],"status":"duplicate",
                                 "revision":original["revision"],"written":false})
    );
    assert_eq!(s.revision().unwrap(), rev);
    assert!(s.backend.get("alias").unwrap().is_none());
    assert_eq!(
        s.backend
            .get("checks")
            .unwrap()
            .unwrap()
            .memory
            .meta
            .unwrap()
            .tags,
        ["ui"]
    );
    assert!(
        try_run(
            &s,
            Operation::Remember,
            json!({"key":"alias","body":same,"expected_id":"stale"})
        )
        .is_err()
    );
    for ns in [json!(null), json!("other")] {
        let result = run(
            &s,
            Operation::Remember,
            json!({"key":format!("other-{ns}"),"body":same,"namespace":ns}),
        );
        assert_eq!(result["status"], "created");
    }
    run(
        &s,
        Operation::Remember,
        json!({"key":"checks","body":"new policy","expected_id":original["id"]}),
    );
    let created = s.remember("independent", same).unwrap();
    assert_eq!(created["status"], "created");
    run(
        &s,
        Operation::Retract,
        json!({"key":"independent","expected_id":created["id"]}),
    );
    drop(s);
    let s = open();
    let replay = run(&s, Operation::Remember, request);
    assert_eq!(replay["status"], "duplicate");
    assert_eq!(replay["id"], original["id"]);
    assert_eq!(replay["active"], false);
    assert_eq!(replay["replayed"], true);
    assert_eq!(s.remember("alias", same).unwrap()["status"], "created");
    assert_eq!(s.remember("symbol", "👍").unwrap()["status"], "created");
    assert_eq!(s.remember("emoji", "👍").unwrap()["key"], "symbol");
    assert_eq!(s.remember("another", "👍!").unwrap()["status"], "created");
}

#[test]
fn concurrent_keys_only_create_one_copy() {
    let (_dir, s) = test_service(None);
    let start = std::sync::Barrier::new(8);
    let results = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..8).map(|i| {
            let start = &start;
            let s = &s;
            scope.spawn(move || {
                start.wait();
                run(s, Operation::Remember, json!({"key":format!("key{i}"),"body":"same","request_id":format!("req{i}")}))
            })
        }).collect();
        jobs.into_iter()
            .map(|j| j.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert_eq!(s.revision().unwrap(), 1);
    assert_eq!(
        results.iter().filter(|r| r["status"] == "created").count(),
        1
    );
    assert!(
        results
            .iter()
            .all(|r| r["id"] == results[0]["id"] && r["key"] == results[0]["key"])
    );
}

#[test]
fn concurrent_distinct_creates_make_progress_without_external_retries() {
    let (_dir, service) = test_service(None);
    const WRITERS: usize = 32;
    let start = std::sync::Barrier::new(WRITERS);
    std::thread::scope(|scope| {
        for i in 0..WRITERS {
            let start = &start;
            let service = &service;
            scope.spawn(move || {
                let key = format!("checks.{i}");
                let body = format!("Independent release check {i}");
                start.wait();
                let reply = service.remember(&key, &body).unwrap();
                assert_eq!(reply["status"], "created");
                assert_eq!(reply["key"], key);
            });
        }
    });
    assert_eq!(service.revision().unwrap(), WRITERS as u64);
}

#[test]
fn raw_batch_preserves_cas_inheritance_and_order_on_one_durable_revision() {
    let (dir, s) = test_service(Some("team"));
    let batch = json!({"mutations":[
        {"op":"put","key":"prefs.locale","id":"one","body":"en","source":"host","tags":["ui"]},
        {"op":"replace","key":"prefs.locale","id":"two","expected_id":"one","body":"zh"},
        {"op":"put","key":"scratch","id":"old","body":"short-lived"},
        {"op":"retract","key":"scratch","expected_id":"old"},
        {"op":"put","key":"scratch","body":"private","namespace":null},
        {"op":"put","key":"work","body":"zh","tags":["ui"]}
    ]});
    let reply = run(&s, Operation::Apply, batch);
    let results = reply["results"].as_array().unwrap();
    assert_eq!(results.len(), 6);
    assert_eq!(reply["revision"], 1);
    assert!(results.iter().all(|v| v["revision"] == 1));
    assert_eq!(results[0]["status"], "committed");
    assert_eq!(results[1]["supersedes"], "one");
    assert_eq!(results[3]["retracted_id"], "old");
    assert_eq!(s.store().unwrap().data_syncs().unwrap(), 1);
    drop(s);
    let s = MemoryService::from_store(Store::open(dir.path(), Options::default()).unwrap())
        .with_namespace(Some("team".into()));
    let first = run(&s, Operation::List, json!({"limit":1,"tags":["ui"]}));
    assert_eq!(first["records"][0]["id"], "two");
    assert_eq!(first["records"][0]["source"], "host");
    assert_eq!(
        first["records"][0]["meta"]["tags"],
        json!(["ui", "preference"])
    );
    assert_eq!(first["next_after"], "prefs.locale");
    let last = run(
        &s,
        Operation::List,
        json!({"after":first["next_after"],"tags":["ui"]}),
    );
    assert_eq!(last["records"][0]["key"], "work");
    assert_eq!(last["next_after"], Value::Null);
    let unnamed = run(&s, Operation::List, json!({"namespace":null}));
    assert_eq!(unnamed["records"][0]["id"], results[4]["id"]);
    let old = run(&s, Operation::Get, json!({"id":"one"}));
    assert_eq!(old["record"]["body"], "en");
    let update = run(
        &s,
        Operation::Apply,
        json!({"mutations":[
            {"op":"replace","key":"prefs.locale","expected_id":"two","body":"fr"},
            {"op":"retract","key":"work","expected_id":results[5]["id"]}
        ]}),
    );
    assert_eq!(update["revision"], 2);
    let page = run(&s, Operation::List, json!({"tags":["preference"]}));
    assert_eq!(page["records"][0]["body"], "fr");
    assert_eq!(page["records"].as_array().unwrap().len(), 1);
}

#[test]
fn invalid_or_conflicting_raw_batches_never_publish_a_prefix() {
    let (_dir, s) = test_service(None);
    run(
        &s,
        Operation::Put,
        json!({"key":"active","id":"v1","body":"original"}),
    );
    let put = json!({"op":"put","key":"new","id":"fresh","body":"first"});
    for bad in [
        json!({"mutations":[]}),
        json!({"mutations":vec![put.clone(); MAX_MUTATIONS + 1]}),
        json!({"mutations":[put],"request_id":null}),
        json!({"mutations":[put,null]}),
        json!({"mutations":[put,{"op":"remember","body":"second","key":"active"}]}),
        json!({"mutations":[put,{"op":"put","body":"new","key":"x","namespce":null}]}),
        json!({"mutations":[put,{"op":"put","body":"secret","key":"__derived__/x"}]}),
        json!({"mutations":[put,{"op":"replace","body":"new","key":"active","expected_id":"stale"}]}),
        json!({"mutations":[put,{"op":"retract","key":"active","expected_id":"stale"}]}),
        json!({"mutations":[put,{"op":"put","id":"v1","body":"new","key":"x"}]}),
        json!({"mutations":[put,put]}),
    ] {
        assert!(try_run(&s, Operation::Apply, bad.clone()).is_err(), "{bad}");
        assert_eq!(s.revision().unwrap(), 1);
        assert!(s.backend.get("new").unwrap().is_none());
        assert_eq!(s.backend.get("active").unwrap().unwrap().memory.id, "v1");
    }
    for bad in [
        json!({"limit":0}),
        json!({"limit":101}),
        json!({"after":7}),
        json!({"tag":"x"}),
    ] {
        assert!(try_run(&s, Operation::List, bad).is_err());
    }
}

#[test]
fn competing_full_batches_publish_only_the_winners_rows() {
    let (dir, service) = test_service(None);
    run(
        &service,
        Operation::Put,
        json!({"key":"guard","id":"v0","body":"open"}),
    );
    let start = std::sync::Barrier::new(2);
    let compete = |owner: &str| {
        let mut writes: Vec<_> = (0..MAX_MUTATIONS - 1)
            .map(|i| {
                json!({
                    "op":"put", "key":format!("{owner}.{i:03}"), "body":owner
                })
            })
            .collect();
        writes.push(json!({"op":"replace","key":"guard","body":owner,"expected_id":"v0"}));
        start.wait();
        try_run(&service, Operation::Apply, json!({"mutations":writes}))
    };
    let (left, right) = std::thread::scope(|scope| {
        let left = scope.spawn(|| compete("left"));
        let right = compete("right");
        (left.join().unwrap(), right)
    });
    let (owner, reply) = match (left, right) {
        (Ok(v), Err(ServiceError::Engine(crate::Error::Conflict(_)))) => ("left", v),
        (Err(ServiceError::Engine(crate::Error::Conflict(_))), Ok(v)) => ("right", v),
        other => panic!("expected exactly one commit, got {other:?}"),
    };
    assert_eq!(reply["results"].as_array().unwrap().len(), MAX_MUTATIONS);
    assert_eq!(reply["revision"], 2);
    drop(service);
    let reopened = MemoryService::from_store(Store::open(dir.path(), Options::default()).unwrap());
    let page = run(&reopened, Operation::List, json!({"limit":100}));
    let rest = run(
        &reopened,
        Operation::List,
        json!({"after":page["next_after"]}),
    );
    let rows = page["records"].as_array().unwrap();
    assert_eq!(rows.len(), 100);
    let more = rest["records"].as_array().unwrap();
    assert_eq!(rows.len() + more.len(), MAX_MUTATIONS);
    assert!(
        rows.iter()
            .chain(more)
            .all(|r| r["body"] == owner && r["revision"] == 2)
    );
    assert!(rest["next_after"].is_null());
}
