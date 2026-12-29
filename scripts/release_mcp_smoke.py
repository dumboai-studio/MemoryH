"""Exercise the unpacked Store binary using only the Python standard library."""

import json
import pathlib
import subprocess
import sys
import tempfile


def exercise(binary, home, old_id=None):
    old = "Release sync is on Tuesday."
    new = "Release sync is on Thursday."
    key = "project.demo.release_sync"
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "TMPDIR": str(home)}
    with subprocess.Popen(
        [str(binary), "--dir", str(home / "store"), "--namespace", "demo"],
        cwd=home, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as proc:
        seq = 0

        def rpc(method, params=None, notification=False):
            nonlocal seq
            seq += 1
            message = {"jsonrpc": "2.0", "method": method, "params": params or {}}
            if not notification:
                message["id"] = seq
            proc.stdin.write(json.dumps(message) + "\n")
            proc.stdin.flush()
            if notification:
                return None
            response = json.loads(proc.stdout.readline())
            assert response["id"] == seq and "error" not in response, response
            return response["result"]

        def call(name, **arguments):
            result = rpc("tools/call", {"name": name, "arguments": arguments})
            assert not result.get("isError"), result
            return result.get("structuredContent") or json.loads(result["content"][0]["text"])

        try:
            rpc("initialize", {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "release-smoke", "version": "1"},
            })
            rpc("notifications/initialized", notification=True)
            names = {tool["name"] for tool in rpc("tools/list")["tools"]}
            assert {"memory_apply", "memory_list"} <= names and len(names) == 11
            if old_id is None:
                applied = call("memory_apply", mutations=[
                    {"op": "put", "key": "a", "body": "apple"},
                    {"op": "put", "key": "b", "body": "banana"},
                ])
                assert [v["revision"] for v in applied["results"]] == [applied["revision"]] * 2
                old_id = call("memory_remember", key=key, body=old)["id"]
                newer = call("memory_remember", key=key, body=new, expected_id=old_id)
                assert newer["id"] != old_id, newer
            assert call("memory_list", limit=1)["next_after"] == "a"
            assert call("memory_list", after="a", limit=1)["records"][0]["key"] == "b"
            hits = json.dumps(call("memory_search", query="Release sync", top_k=5))
            assert new in hits and old not in hits, hits
            historical = json.dumps(call("memory_get", id=old_id))
            assert old in historical, historical
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise
        assert proc.returncode == 0, proc.returncode
        return old_id


if __name__ == "__main__":
    binary = pathlib.Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as directory:
        home = pathlib.Path(directory).resolve()
        exercise(binary, home, exercise(binary, home))
    print("PASS: 11 tools, atomic writes and pagination, current search Thursday only, old ID Tuesday, restart persisted")
