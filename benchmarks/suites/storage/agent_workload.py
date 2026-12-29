"""Loopback benchmark. Seed with the same Python Store build for both servers.

Use --batch only on servers supporting POST /memories/apply. It changes the
number of commits for the import task, never the measured read workload.
"""
import argparse
import asyncio
from collections import Counter
from contextlib import contextmanager
import hashlib
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import re
import secrets
import selectors
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter as clock


def seed(directory, rows, layout):
    from memoryh_store import Store

    store = Store(str(directory))
    topics = ("deployment", "billing", "search", "mobile", "analytics", "inbox", "archive")
    actions = ("review", "investigate", "ship", "verify", "document")
    extra = ("", " after the patch", " for next week", " pending design review",
             " after the customer support team signs off on the fix")
    seals = {rows // 2, rows * 3 // 4} if layout == "mixed" else set()
    start = 0
    for stop in sorted({*range(1000, rows, 1000), rows, *seals}):
        batch, metadata = [], []
        for i in range(start, stop):
            project = topics[i % len(topics)]
            text = (f"Release meeting notes: {actions[(i // 7) % 5]} the {project} "
                    f"change for ticket{i}{extra[(i // 35) % 5]}.")
            batch.append((f"v{(i * 7919) % 100000007:08}", f"task.{i:08}", "notes", text, None))
            metadata.append({"namespace": "team" if i % 4 else "other",
                             "tags": [project, f"sprint{i % 29}"]})
        store.apply(batch, metadata=metadata)
        if stop in seals:
            store.compact_vectors()  # rotate and seal, no embeddings
        start = stop
    if layout == "sealed":
        store.compact_vectors()
    store.close()


def listening_port(proc):
    deadline = clock() + 120
    output = b""
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stderr, selectors.EVENT_READ)
        while selector.select(max(0, deadline - clock())):
            data = os.read(proc.stderr.fileno(), 4096)
            if not data:
                raise RuntimeError(f"server failed to start, exit {proc.wait(timeout=5)}")
            output = (output + data)[-8192:]
            if match := re.search(rb"listening on http://127.0.0.1:(\d+)/", output):
                return int(match[1])
            if clock() >= deadline:
                break
    raise TimeoutError("server did not start within 120 seconds")


@contextmanager
def serve(binary, directory, *, flags=(), environment=None):
    token = secrets.token_hex(16)
    if environment is None:
        environment = {"HOME": str(directory.parent), "PATH": os.environ["PATH"],
                       "TMPDIR": str(directory.parent)}
    env = dict(environment, MEMORYH_MCP_TOKEN=token)
    with subprocess.Popen([binary, "--dir", str(directory), "--http", "127.0.0.1:0",
                           "--namespace", "team", *flags], stderr=subprocess.PIPE, env=env) as proc:
        try:
            yield listening_port(proc), "Bearer " + token
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise


def measure(fn, samples):
    start = clock()
    warmup = fn(-1)
    warmup_us = round(1e6 * (clock() - start), 2)
    times, digest = [], hashlib.sha256()
    for i in range(samples):
        start = clock()
        reply = fn(i)
        times.append(round(1e6 * (clock() - start), 2))
        digest.update(json.dumps(reply, sort_keys=True).encode())
    ordered = sorted(times)
    return {"warmup_us": warmup_us,
            "warmup_sha256": hashlib.sha256(json.dumps(warmup, sort_keys=True).encode()).hexdigest(),
            "p50_us": ordered[(samples - 1) // 2], "p95_us": ordered[math.ceil(samples * .95) - 1],
            "samples_us": times, "sha256": digest.hexdigest()}


def page(i, rows):
    return f"/memories?limit=20&after=task.{(i * 9973) % (rows - 40):08}"


async def burst(port, auth, clients, rows):
    # Preconnect before starting the timer. No retries, one request per socket.
    sockets = []
    for i in range(0, clients, 32):
        sockets.extend(await asyncio.gather(*[asyncio.open_connection("127.0.0.1", port)
                                              for _ in range(i, min(i + 32, clients))]))
    requests = [(f"GET {page(i, rows)} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                 f"Authorization: {auth}\r\nConnection: close\r\n\r\n").encode() for i in range(clients)]
    start = clock()
    for (_, writer), req in zip(sockets, requests):
        writer.write(req)

    async def receive(i, reader, writer):
        data = await asyncio.wait_for(reader.read(), timeout=20)
        elapsed = (clock() - start) * 1000
        writer.close()
        head, body = data.split(b"\r\n\r\n", 1)
        status = int(head.split()[1])
        if status == 200:
            records = json.loads(body)["records"]
            after = (i * 9973) % (rows - 40)
            expected = [f"task.{j:08}" for j in range(after + 1, after + 40) if j % 4][:20]
            assert [r["key"] for r in records] == expected
        else:
            assert status == 503, status
        return status, round(elapsed, 2)

    results = await asyncio.gather(*(receive(i, *s) for i, s in enumerate(sockets)))
    return {"status": dict(Counter(status for status, _ in results)),
            "ok_1s": sum(s == 200 and ms <= 1000 for s, ms in results),
            "responses_ms": results}


def run(args, directory):
    seed(directory, args.rows, args.layout)
    with serve(args.binary, directory) as (port, auth):
        conn = HTTPConnection("127.0.0.1", port, timeout=30)

        def request(path, data=None):
            conn.request("GET" if data is None else "POST", path,
                         None if data is None else json.dumps(data),
                         {"Content-Type": "application/json", "Authorization": auth})
            response = conn.getresponse()
            raw = response.read()
            assert response.status in (200, 201), (response.status, raw)
            return json.loads(raw)

        def recall(i):
            reply = request("/mcp", {
                "jsonrpc": "2.0", "id": i, "method": "tools/call",
                "params": {"name": "memory_recall", "arguments": {
                    "query": f"release meeting ticket{(i * 137 % (args.rows // 4)) * 4 + 1}"}}})
            return reply["result"]["structuredContent"]

        def write(i):
            records = [{"key": f"import.{i}.{n}", "body": f"Release notes for imported issue {i}-{n}",
                        "id": f"imported.{i}.{n}"} for n in range(50)]
            if args.batch:
                result = request("/memories/apply", {"mutations": [dict(m, op="put") for m in records]})
                replies = result["results"]
                assert all(row["revision"] == result["revision"] for row in replies)
            else:
                replies = [request("/memories", m) for m in records]
            assert [row["id"] for row in replies] == [m["id"] for m in records]
            return [{k: v for k, v in row.items() if k != "revision"} for row in replies]

        timings = {}
        for label, fn in [
            ("list", lambda i: request(page(i, args.rows))),
            ("search", lambda i: request("/memories/search", {"query": "release meeting"})),
            ("tagged", lambda i: request("/memories/search", {
                "query": "release review", "tags": [f"sprint{i % 29}"]})),
            ("recall", recall),
            ("rare", lambda i: request("/memories/search", {"query": f"ticket{4 * i + 5}"})),
            ("get", lambda i: request(f"/memories/task.{4 * i + 5:08}")),
        ]:
            timings[label] = measure(fn, args.samples)
        bursts = [asyncio.run(burst(port, auth, args.clients, args.rows)) for _ in range(args.bursts)]
        # A new project in a large shared directory. Add it after all other
        # reads so the original 100k workload remains directly comparable.
        for i in reversed(range(5)):
            request("/memories", {"key": f"pilot.{i}", "id": f"pilot-{i}", "body": "pilot",
                                  "namespace": "pilot"})

        def small_list(_):
            page = request("/memories?namespace=pilot&limit=20")
            assert [r["key"] for r in page["records"]] == [f"pilot.{i}" for i in range(5)]
            assert page["next_after"] is None
            return page

        timings["small_list"] = measure(small_list, args.samples)
        timings["import50"] = measure(write, args.samples)
        conn.close()
    with serve(args.binary, directory) as (port, auth):
        conn = HTTPConnection("127.0.0.1", port, timeout=30)
        for n in range(50):
            key = f"import.{args.samples - 1}.{n}"
            row = request("/memories/" + key)["record"]
            assert (row["key"], row["id"], row["body"]) == (
                key, f"imported.{args.samples - 1}.{n}",
                f"Release notes for imported issue {args.samples - 1}-{n}")
        conn.close()
    with open(args.binary, "rb") as binary:
        digest = hashlib.file_digest(binary, "sha256").hexdigest()
    return {"rows": args.rows, "layout": args.layout, "clients": args.clients,
            "binary_sha256": digest, "verified_after_restart": 50,
            "calls_per_import": 1 if args.batch else 50, "timings": timings, "bursts": bursts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rows", type=int, default=100000)
    parser.add_argument("--layout", choices=["tail", "mixed", "sealed"], default="mixed")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--clients", type=int, default=192)
    parser.add_argument("--bursts", type=int, default=5)
    parser.add_argument("--batch", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so response assertions stay enabled")
    if args.rows < max(100, 4 * args.samples + 5) or min(args.samples, args.clients, args.bursts) < 1:
        parser.error("use positive counts and enough rows for the timed point reads")
    with TemporaryDirectory() as root:
        print(json.dumps(run(args, Path(root) / "notes")))
