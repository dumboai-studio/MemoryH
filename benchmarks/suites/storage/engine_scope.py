"""Loopback Engine latency for new and populated namespaces. Local ONNX only."""
import argparse
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_workload import measure, serve


def run(args, home):
    flags = ["--encoder-dir", args.encoder.resolve(), "--reranker-dir", args.reranker.resolve(),
             "--ort-lib", args.runtime.resolve(), "--threads", "4"]
    env = {"HOME": str(home), "PATH": "/usr/bin:/bin", "TMPDIR": str(home),
           "MEMORYH_DERIVED_VIEWS": "0", "MEMORYH_QUERY_PLANNING": "0"}
    with serve(args.binary.resolve(), home / "memories", flags=flags, environment=env) as (port, auth):
        conn = HTTPConnection("127.0.0.1", port, timeout=120)

        def post(path, body):
            conn.request("POST", path, json.dumps(body),
                         {"Content-Type": "application/json", "Authorization": auth})
            resp = conn.getresponse()
            result = json.loads(resp.read())
            if resp.status not in (200, 201):
                raise ValueError(f"{path} returned {resp.status}")
            return result

        for i, body in enumerate(("Release sync is on Thursday.", "The kitchen is green.")):
            key = f"note-{i}"
            post("/memories", {"id": key, "key": key, "body": body})

        def query(i, empty):
            question = f"What day is our release sync for project {i}?"
            reply = post("/memories/search", {"query": question, "top_k": 2,
                                               "namespace": f"new-{i}" if empty else "team"})
            if reply.get("mode") != "engine" or bool(reply["records"]) == empty:
                raise ValueError("unexpected retrieval mode or visibility")
            return reply

        try:
            return {"empty": measure(lambda i: query(i, True), args.samples),
                    "populated": measure(lambda i: query(i, False), args.samples)}
        finally:
            conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--reranker", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=20)
    options = parser.parse_args()
    if options.samples < 1:
        parser.error("use at least one sample")
    with TemporaryDirectory() as tmp:
        print(json.dumps(run(options, Path(tmp))))
