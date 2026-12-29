"""Black-box test of an unpacked Engine archive. Optional server arguments follow the binary."""
import http.client
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from urllib.parse import quote, urlencode


def exercise(port):
    def request(method, path, args=None, status=200, authenticated=True):
        headers = {"Accept": "application/json"}
        if authenticated:
            headers["Authorization"] = "Bearer smoke"
        if args is not None:
            headers["Content-Type"] = "application/json"
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
        try:
            conn.request(method, path, None if args is None else json.dumps(args), headers)
            response = conn.getresponse()
            raw = response.read()
            assert response.status == status, (path, response.status, raw)
            return json.loads(raw) if raw else None
        finally:
            conn.close()

    def tool(name, **args):
        rpc = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": "memory_" + name, "arguments": args}}
        reply = request("POST", "/mcp", rpc)
        assert "result" in reply and not reply["result"].get("isError"), reply
        return reply["result"]["structuredContent"]

    request("GET", "/memories", status=401, authenticated=False)
    request("POST", "/mcp", {}, status=401, authenticated=False)
    assert tool("audit")["mode"] == "engine"
    key = "发布/例会"
    item = "/memories/" + quote(key, safe="")
    old = tool("remember", key=key, body="Release sync is on Tuesday.")
    request("POST", "/memories", {"key": "a", "body": "The kitchen is green."}, 201)
    request("POST", "/memories", {"key": "b", "body": "Other team.", "namespace": "other"}, 201)
    request("POST", "/memories", {"key": key, "body": "Already exists."}, 409)
    request("GET", "/memories?limit=0", status=400)
    first = request("GET", "/memories?namespace=demo&limit=1")
    assert [r["key"] for r in first["records"]] == ["a"] and first["next_after"] == "a", first
    page = request("GET", "/memories?" + urlencode({"after": first["next_after"], "limit": 1}))
    assert page["records"] == [request("GET", item)["record"]] and page["next_after"] is None, page
    assert page["records"][0]["id"] == old["id"]
    update = {"body": "Release sync is on Thursday.", "expected_id": old["id"]}
    new = request("PUT", item, update)
    request("PUT", item, update, 409)
    request("DELETE", item, {"expected_id": old["id"]}, 409)
    assert tool("get", key=key)["record"]["id"] == new["id"]
    history = request("GET", item + "/history")["versions"]
    assert [v["id"] for v in history] == [old["id"], new["id"]], history
    assert history[0]["record"]["body"].endswith("Tuesday.")
    query = {"query": "Which weekday do we meet?", "top_k": 2}
    for name in ("search", "recall"):
        hits = tool(name, **query)
        assert hits["mode"] == "engine" and hits["records"][0]["id"] == new["id"], hits
        assert hits["records"][0]["body"] == update["body"], hits
        assert all(r["id"] != old["id"] for r in hits["records"]), hits
    request("DELETE", item, {"expected_id": new["id"]})
    request("GET", item, status=404)
    assert request("GET", item + "/history")["versions"][-1]["action"] == "retract"
    for result in (request("GET", "/memories"), request("POST", "/memories/search", query),
                   tool("search", **query), tool("recall", **query)):
        assert [r["key"] for r in result["records"]] == ["a"], result
    batch = request("POST", "/memories/apply", {"mutations": [
        {"op": "put", "key": "x", "id": "x1", "body": "The hallway is red.", "tags": ["room"]},
        {"op": "put", "key": "y", "id": "y1", "body": "The kitchen is yellow.", "tags": ["room"]},
    ]})
    assert [r["revision"] for r in batch["results"]] == [batch["revision"]] * 2
    edits = [{"op": "replace", "key": "x", "expected_id": "x1", "body": "The hallway is blue."},
             {"op": "retract", "key": "y", "expected_id": "y1"}]
    request("POST", "/memories/apply", {"mutations": [edits[0], dict(edits[1], expected_id="stale")]}, 409)
    assert [r["id"] for r in tool("list", tags=["room"])["records"]] == ["x1", "y1"]
    reply = tool("apply", mutations=edits)
    active = request("POST", "/memories/list", {"tags": ["room"]})["records"]
    assert [r["id"] for r in active] == [reply["results"][0]["id"]]
    assert tool("search", query="What color is the hallway?", tags=["room"])["records"][0]["body"] == edits[0]["body"]
    assert not tool("search", query="What color is the hallway?", namespace="new")["records"]
    print("Engine MCP + REST smoke passed (auth, pagination, versions, search, retraction, atomic writes)")


with tempfile.TemporaryDirectory() as home:
    env = {"PATH": "/usr/bin:/bin", "HOME": home, "TMPDIR": home,
           "MEMORYH_MODEL_DIR": os.environ["MEMORYH_MODEL_DIR"], "MEMORYH_MCP_TOKEN": "smoke"}
    cmd = [str(pathlib.Path(sys.argv[1]).resolve()), *sys.argv[2:], "--http", "127.0.0.1:0", "--namespace", "demo"]
    log = pathlib.Path(home, "server.log")
    with log.open("wb") as errors, subprocess.Popen(cmd, env=env, cwd=home, stderr=errors) as proc:
        try:
            deadline = time.monotonic() + 90
            while proc.poll() is None and time.monotonic() < deadline:
                ready = re.search(r"listening on http://127\.0\.0\.1:(\d+)/mcp", log.read_text())
                if ready:
                    exercise(int(ready[1]))
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("Engine did not start")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            print(log.read_text(), file=sys.stderr)
