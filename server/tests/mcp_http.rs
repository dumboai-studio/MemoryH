#![cfg(feature = "mcp")]
//! Exercise the real transport without a model, HTTP client crate or fixed port.
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::Path,
    process::{Child, Command, Stdio},
    sync::Barrier,
    thread,
    time::Duration,
};

const AUTH: &str = "Authorization: Bearer test-token\r\n";
const LEGACY: &str = "Mcp-Protocol-Version: 2025-11-25\r\n";
const CURRENT: &str = "2026-07-28";

struct Service {
    child: Child,
    addr: String,
}

impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn command(dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_memoryh-mcp"));
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("MEMORYH_") {
            cmd.env_remove(name);
        }
    }
    cmd.env("HOME", dir)
        .env("USERPROFILE", dir)
        .arg("--dir")
        .arg(dir);
    cmd
}

fn start(dir: &Path) -> Service {
    // Guard the process before reading stderr so a failed startup gets reaped too.
    let mut service = Service {
        child: command(dir)
            .args(["--http", "127.0.0.1:0"])
            .env("MEMORYH_MCP_TOKEN", "test-token")
            .stderr(Stdio::piped())
            .stdin(Stdio::null())
            .spawn()
            .unwrap(),
        addr: String::new(),
    };
    let mut log = BufReader::new(service.child.stderr.take().unwrap());
    let mut line = String::new();
    loop {
        assert!(
            log.read_line(&mut line).unwrap() > 0,
            "server exited: {line}"
        );
        if let Some((_, address)) = line.split_once("listening on http://") {
            service.addr = address.split_once("/mcp").unwrap().0.to_owned();
            return service;
        }
    }
}

impl Service {
    fn send(&self, method: &str, host: &str, headers: &str, body: &str) -> (u16, String) {
        self.request(method, "/mcp", host, headers, body)
    }

    fn request(
        &self,
        method: &str,
        path: &str,
        host: &str,
        headers: &str,
        body: &str,
    ) -> (u16, String) {
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        // A header-only rejection can close the socket before write_fmt's
        // separate body write. Submit each small test request as a unit.
        let request = format!(
            "{method} {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\nContent-Type: application/json; charset=utf-8\r\nAccept: application/json, text/event-stream\r\n{headers}Content-Length: {}\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(request.as_bytes()).unwrap();
        let mut reply = String::new();
        stream.read_to_string(&mut reply).unwrap();
        let status = reply.split_whitespace().nth(1).unwrap().parse().unwrap();
        (status, reply.split_once("\r\n\r\n").unwrap().1.to_owned())
    }
    fn post(&self, headers: &str, req: Value) -> (u16, Value) {
        let (status, body) = self.send(
            "POST",
            &self.addr,
            &format!("{AUTH}{headers}"),
            &req.to_string(),
        );
        (
            status,
            if body.is_empty() {
                Value::Null
            } else {
                serde_json::from_str(&body).unwrap()
            },
        )
    }
    fn tool(&self, name: &str, args: Value) -> Value {
        let (status, reply) = self.post(
            LEGACY,
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name":format!("memory_{name}"),"arguments":args}}),
        );
        assert_eq!(status, 200, "{reply}");
        assert_eq!(reply["id"], 1);
        reply["result"].clone()
    }
}

#[test]
fn http_checks_route_origin_auth_and_version_before_mutation() {
    let dir = tempfile::tempdir().unwrap();
    for (bind, token) in [
        ("0.0.0.0:0", "token"),
        ("[::]:0", "token"),
        ("127.0.0.1:0", ""),
    ] {
        let output = command(dir.path())
            .args(["--http", bind])
            .env("MEMORYH_MCP_TOKEN", token)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
    }
    let s = start(dir.path());
    for (method, host, headers, status) in [
        ("POST", s.addr.as_str(), "", 401),
        ("POST", &s.addr, "Authorization: Bearer wrong\r\n", 401),
        ("POST", "other.invalid", AUTH, 403),
        ("POST", &s.addr, "Origin: https://other.invalid\r\n", 403),
        ("GET", &s.addr, AUTH, 405),
        ("DELETE", &s.addr, AUTH, 405),
        ("POST", &s.addr, AUTH, 400),
    ] {
        assert_eq!(s.send(method, host, headers, "bad json").0, status);
    }
    let init = json!({"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"2025-11-25"}});
    let (status, response) = s.post(&format!("Origin: http://{}\r\n", s.addr), init);
    assert_eq!(status, 200);
    assert_eq!(response["result"]["protocolVersion"], "2025-11-25");
    let notification = json!({"jsonrpc":"2.0","method":"notifications/initialized"});
    assert_eq!(s.post(LEGACY, notification), (202, Value::Null));
    let meta = json!({"io.modelcontextprotocol/protocolVersion":CURRENT,"io.modelcontextprotocol/clientCapabilities":{}});
    let discover =
        json!({"jsonrpc":"2.0","id":"hello","method":"server/discover","params":{"_meta":meta}});
    assert_eq!(s.post("", discover.clone()).0, 400);
    let (status, reply) = s.post(
        &format!("Mcp-Protocol-Version: {CURRENT}\r\nMcp-Method: server/discover\r\n"),
        discover,
    );
    assert_eq!(status, 200);
    assert_eq!(reply["result"]["supportedVersions"][0], CURRENT);
    assert_eq!(reply["id"], "hello");
    let mut write = json!({"jsonrpc":"2.0","id":3,"method":"tools/call",
        "params":{"name":"memory_remember","arguments":{"key":"guard","body":"write"}}});
    let (status, error) = s.post("Mcp-Protocol-Version: 2099-12-31\r\n", write.clone());
    assert_eq!(status, 400);
    assert_eq!(error["error"]["code"], -32022);
    write["params"]["_meta"] = meta;
    let headers = format!("Mcp-Protocol-Version: {CURRENT}\r\nMcp-Method: tools/call\r\n");
    for extra in [
        "",
        "Mcp-Name: memory_audit\r\n",
        "Mcp-Method: ping\r\nMcp-Name: memory_remember\r\n",
    ] {
        let (status, err) = s.post(&format!("{headers}{extra}"), write.clone());
        assert_eq!(status, 400);
        assert_eq!(err["error"]["code"], -32020);
    }
    assert_eq!(
        s.tool("audit", json!({}))["structuredContent"]["revision"],
        0
    );
    let success = s.post(
        &format!("{headers}Mcp-Name: =?base64?bWVtb3J5X3JlbWVtYmVy?=\r\n"),
        write,
    );
    assert_eq!(success.0, 200);
    assert_eq!(success.1["result"]["resultType"], "complete");
    assert_eq!(success.1["result"]["structuredContent"]["revision"], 1);
}

#[test]
fn rest_pages_use_logical_keys_across_checkpoints_and_mcp_edits() {
    let dir = tempfile::tempdir().unwrap();
    let s = start(dir.path());
    let path = "/memories?namespace=demo&limit=1";
    assert_eq!(s.request("GET", path, &s.addr, "", "").0, 401);
    for (key, ns) in [("a", "demo"), ("b", "other"), ("c", "demo"), ("d", "demo")] {
        let args = json!({"id":key, "key":key, "body":"old", "namespace":ns, "standalone":true});
        assert_eq!(
            s.request("POST", "/memories", &s.addr, AUTH, &args.to_string())
                .0,
            201
        );
    }
    assert!(s.tool("compact", json!({"rotate_active":true}))["structuredContent"].is_object());
    s.tool("retract", json!({"key":"c","expected_id":"c"}));
    let edited = s.tool("replace", json!({"key":"a","expected_id":"a","body":"new"}));
    let stale = r#"{"expected_id":"a","body":"late"}"#;
    assert_eq!(s.request("PUT", "/memories/a", &s.addr, AUTH, stale).0, 409);
    drop(s);

    let s = start(dir.path());
    let page = |path: &str| {
        let (status, body) = s.request("GET", path, &s.addr, AUTH, "");
        assert_eq!(status, 200, "{body}");
        serde_json::from_str::<Value>(&body).unwrap()
    };
    let first = page(path);
    assert_eq!(first["records"][0]["id"], edited["structuredContent"]["id"]);
    assert_eq!(first["records"][0]["body"], "new");
    assert_eq!(first["next_after"], "a");
    let last = page(&format!("{path}&after=a"));
    assert_eq!(last["records"][0]["key"], "d");
    assert_eq!(last["next_after"], Value::Null);
    assert_eq!(page("/memories/a/history")["versions"][0]["id"], "a");
}

#[test]
fn concurrent_clients_share_a_store_and_compare_versions_across_restart() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path());
    let key = "personal.preference.reply";
    let race = |args: [Value; 2]| {
        let gate = Barrier::new(2);
        thread::scope(|scope| {
            let clients = args.map(|arg| {
                scope.spawn(|| {
                    gate.wait();
                    server.tool("remember", arg)
                })
            });
            clients.map(|c| c.join().unwrap())
        })
    };
    let first = json!({"key":key,"body":"默认中文"});
    let results = race([first.clone(), first]);
    let [a, b] = results.map(|r| r["structuredContent"].clone());
    assert_eq!(a["id"], b["id"]);
    assert_eq!(a["revision"], 1);
    assert_eq!(b["revision"], 1);
    assert_ne!(a["status"], b["status"]);
    let update = |body| json!({"key":key,"body":body,"expected_id":a["id"]});
    let results = race([update("French"), update("Italian")]);
    assert_eq!(results.iter().filter(|r| r["isError"] == true).count(), 1);
    let new_id = results
        .iter()
        .find_map(|r| r["structuredContent"]["id"].as_str())
        .unwrap();
    assert_eq!(
        server.tool("audit", json!({}))["structuredContent"]["revision"],
        2
    );
    drop(server);
    let server = start(dir.path());
    let recalled = server.tool("recall", json!({"query":"unrelated"}));
    assert_eq!(recalled["structuredContent"]["records"][0]["id"], new_id);
    assert_eq!(
        server.tool("retract", json!({"key":key,"expected_id":new_id}))["structuredContent"]["revision"],
        3
    );
    assert_eq!(
        server.tool("recall", json!({"query":"中文"}))["structuredContent"]["count"],
        0
    );
}

#[test]
fn incomplete_model_configuration_is_never_silently_downgraded() {
    let dir = tempfile::tempdir().unwrap();
    for key in ["MEMORYH_ENCODER_DIR", "MEMORYH_RERANKER_DIR"] {
        let output = command(dir.path())
            .env(key, dir.path())
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{output:?}");
    }
}

#[cfg(feature = "engine")]
#[test]
fn model_config_precedence_is_cli_then_env_then_home() {
    let home = tempfile::tempdir().unwrap();
    let default = home.path().join(".memoryh/models.toml");
    std::fs::create_dir(default.parent().unwrap()).unwrap();
    std::fs::write(&default, "[invalid]").unwrap();

    // Malformed and missing files identify the selected path without loading models.
    let check = |cmd: &mut Command, expected: &str| {
        let output = cmd.output().unwrap();
        assert_eq!(output.status.code(), Some(2));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(expected), "{stderr}");
    };
    let mut cmd = command(home.path());
    check(&mut cmd, &default.to_string_lossy());
    check(cmd.env("MEMORYH_CONFIG", "from-env.toml"), "from-env.toml");
    check(cmd.args(["--config", "from-cli.toml"]), "from-cli.toml");
}

#[cfg(unix)]
#[test]
fn stalled_response_does_not_hold_the_directory_lock_after_shutdown() {
    use memoryh::{Memory, Mutation, Options, Store};
    use std::time::Instant;
    let dir = tempfile::tempdir().unwrap();
    // Exceed the socket buffer even on platforms with TCP window scaling.
    let mut store = Store::open(dir.path(), Options::default()).unwrap();
    store
        .apply(&[Mutation::Put(Memory {
            id: "big-id".into(),
            key: "big".into(),
            body: " ".repeat(4 * 1024 * 1024),
            ..Default::default()
        })])
        .unwrap();
    drop(store);
    let mut server = start(dir.path());
    let mut socket = TcpStream::connect(&server.addr).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(15)))
        .unwrap();
    let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
        "params":{"name":"memory_get","arguments":{"id":"big-id"}}})
    .to_string();
    write!(socket, "POST /mcp HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\n{AUTH}{LEGACY}Content-Length: {}\r\n\r\n{body}", server.addr, body.len()).unwrap();
    let mut response = BufReader::new(socket);
    let mut status = String::new();
    response.read_line(&mut status).unwrap();
    assert!(status.starts_with("HTTP/1.1 200"), "{status}");
    assert!(
        Command::new("kill")
            .args(["-TERM", &server.child.id().to_string()])
            .status()
            .unwrap()
            .success()
    );
    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        if let Some(status) = server.child.try_wait().unwrap() {
            assert!(status.success(), "{status}");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "server did not stop with a stalled reader"
        );
        thread::sleep(Duration::from_millis(25));
    }
    let mut reopened = Store::open(dir.path(), Options::default()).unwrap();
    assert_eq!(reopened.get("big").unwrap().unwrap().memory.id, "big-id");
    drop(response);
}

#[test]
fn simultaneous_and_delayed_http_retries_share_the_first_durable_result() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path());
    let args = json!({"key":"project.demo.lang","body":"中文", "request_id":"A-1"});
    let barrier = Barrier::new(6);
    let replies = thread::scope(|scope| {
        let threads = std::array::from_fn::<_, 6, _>(|_| {
            scope.spawn(|| {
                barrier.wait();
                server.tool("remember", args.clone())
            })
        });
        threads.map(|t| t.join().unwrap())
    });
    let original = &replies[0]["structuredContent"];
    for reply in &replies {
        let row = &reply["structuredContent"];
        assert_eq!(row["revision"], 1, "{reply}");
        assert_eq!(row["id"], original["id"]);
    }
    assert_eq!(
        replies
            .iter()
            .filter(|r| r["structuredContent"]["replayed"] == true)
            .count(),
        5
    );
    let edit = server.tool(
        "remember",
        json!({"key":args["key"],"body":"English",
        "expected_id":original["id"],"request_id":"B-1"}),
    );
    assert_eq!(edit["structuredContent"]["revision"], 2);
    drop(server);
    let server = start(dir.path());
    let replay = server.tool("remember", args.clone());
    let row = &replay["structuredContent"];
    assert_eq!(row["replayed"], true);
    assert_eq!(row["active"], false);
    assert_eq!(row["id"], original["id"]);
    assert_eq!(row["revision"], 1);
    assert_eq!(
        server.tool("get", json!({"key":args["key"]}))["structuredContent"]["record"]["body"],
        "English"
    );
    assert_eq!(
        server.tool("audit", json!({}))["structuredContent"]["revision"],
        2
    );
}

#[test]
fn raw_apply_is_atomic_across_rest_mcp_and_restart() {
    let dir = tempfile::tempdir().unwrap();
    let s = start(dir.path());
    let path = "/memories/apply";
    let import = json!({"mutations":[
        {"op":"put","key":"a","body":"tea","id":"v1","tags":["drink"]},
        {"op":"put","key":"b","body":"coffee","id":"v2","tags":["drink"]}
    ]})
    .to_string();
    assert_eq!(s.request("POST", path, &s.addr, "", &import).0, 401);
    let (status, raw) = s.request("POST", path, &s.addr, AUTH, &import);
    assert_eq!(status, 200);
    let reply: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(
        reply["results"][0]["revision"],
        reply["results"][1]["revision"]
    );
    assert_eq!(s.request("POST", path, &s.addr, AUTH, &import).0, 409);
    let bad =
        json!({"mutations":[{"op":"retract","key":"b","expected_id":"v2","typo":1}]}).to_string();
    let (status, err) = s.request("POST", path, &s.addr, AUTH, &bad);
    assert_eq!(status, 400);
    assert!(err.contains("mutations[0]") && err.contains("typo"));
    let edits = json!({"mutations":[
        {"op":"replace","key":"a","body":"water","expected_id":"v1"},
        {"op":"retract","key":"b","expected_id":"v2"}
    ]});
    let mut stale = edits.clone();
    stale["mutations"][1]["expected_id"] = json!("stale");
    assert_eq!(s.tool("apply", stale)["isError"], true);
    assert_eq!(
        s.tool("get", json!({"key":"a"}))["structuredContent"]["record"]["id"],
        "v1"
    );
    assert_eq!(s.tool("apply", edits)["structuredContent"]["revision"], 2);
    drop(s);
    let s = start(dir.path());
    let page = s.tool("list", json!({"tags":["drink"]}));
    let (status, list) = s.request(
        "POST",
        "/memories/list",
        &s.addr,
        AUTH,
        r#"{"tags":["drink"]}"#,
    );
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&list).unwrap(),
        page["structuredContent"]
    );
    let rows = page["structuredContent"]["records"].as_array().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["body"], "water");
    assert_eq!(rows[0]["revision"], 2);
    assert_eq!(s.request("GET", "/memories/b", &s.addr, AUTH, "").0, 404);
    assert_eq!(
        s.request("GET", "/memories/b/history", &s.addr, AUTH, "").0,
        200
    );
}
