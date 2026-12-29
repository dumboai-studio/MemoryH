"""Model-free keyword regression on a local LongMemEval-S Cleaned JSON file.

'returns' are top-20 original records. No model, answering, grading or official
benchmark score. A pooled store deliberately mixes histories to stress ranking.
Use a fresh directory for seed. The workload and inputs stay local.
"""
import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import statistics
import sys
import tempfile
from time import perf_counter_ns

from memoryh_store import Store


def turns(history, order):
    pairs = zip(history["haystack_sessions"], history["haystack_dates"], strict=True)
    for j, (session, date) in enumerate(pairs):
        for i, row in enumerate(session):
            key = f"Q{order}_S{j}:{i}"
            yield key, key, date, row["role"] + ": " + row["content"], None


def digest(rows):
    return sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def query(db, text):
    start = perf_counter_ns()
    rows = db.retrieve([(text, None)], top_k=20, method="keywords")
    duration = (perf_counter_ns() - start) / 1000
    return {"us": duration, "ids": [r["id"] for r in rows], "records_sha256": digest(rows)}


def summarize(samples):
    times = [s["us"] for s in samples]
    return {"p50": statistics.median(times), "p95": sorted(times)[ceil(.95 * len(times)) - 1],
            "mean": statistics.mean(times), "sha": digest([s["ids"] for s in samples]),
            "records_sha256": digest([s["records_sha256"] for s in samples])}


def write_fixture(args, data):
    db = Store(str(args.path))
    count = 0
    for i, item in enumerate(data):
        batch = list(turns(item, i))[:args.size - count]
        db.apply(batch)
        count += len(batch)
        if count == args.size:
            break
    if count != args.size:
        raise ValueError(f"input contains only {count} records")
    if args.seal:
        db.compact_vectors()
    db.close()
    # Queries are separated so timed processes do not need to hold the full
    # corpus in RAM. The file is private input for subsequent local runs.
    questions = [item["question"] for item in data]
    plan = {"size": count, "questions": questions, "sealed": args.seal}
    with args.plan.open("x") as f:
        json.dump(plan, f)
    return {"mode": "seed", "n": count, "questions": len(questions), "plan_sha256": digest(plan)}


def bench(args):
    samples = []
    result = {"mode": args.mode}
    if args.mode == "pooled":
        plan = json.loads(args.file.read_bytes())
        result.update(n=plan["size"], plan_sha256=digest(plan))
        db = Store(str(args.path))
        for _ in range(args.passes):
            samples.append([query(db, question) for question in plan["questions"]])
        db.close()
    else:
        data = json.loads(args.file.read_bytes())
        if args.mode == "seed":
            return write_fixture(args, data)
        samples.append([])
        count = 0
        for i, item in enumerate(data):
            with tempfile.TemporaryDirectory() as path:
                db = Store(path)
                batch = list(turns(item, i))
                count += len(batch)
                db.apply(batch)
                samples[0].append(query(db, item["question"]))
                db.close()
        result.update(n=count, input_sha256=digest([item["question"] for item in data]))
    summaries = [summarize(rows) for rows in samples]
    expected = summaries[0]["records_sha256"]
    if any(s["records_sha256"] != expected for s in summaries):
        raise ValueError("record contents or order changed between passes")
    if args.expect:
        baseline = json.loads(args.expect.read_bytes())
        if any(baseline[k] != v for k, v in result.items()):
            raise ValueError("baseline setup does not match")
        reference = baseline["samples"][0]
        for i, (a, b) in enumerate(zip(reference, samples[0], strict=True)):
            if a["ids"] != b["ids"] or a["records_sha256"] != b["records_sha256"]:
                raise ValueError(f"record contents or order changed on query {i}")
    return {**result, "summary": summaries, "samples": samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="local corpus, or the seed plan in pooled mode")
    parser.add_argument("mode", choices=("individual", "seed", "pooled"))
    parser.add_argument("--path", type=Path, help="pooled store directory")
    parser.add_argument("--plan", type=Path, help="new local file for the questions in seed mode")
    parser.add_argument("--size", type=int, default=100000)
    parser.add_argument("--passes", type=int, default=1, help="full query sweeps in pooled mode")
    parser.add_argument("--seal", action="store_true", help="seal the tail after seeding")
    parser.add_argument("--expect", type=Path, help="compare every returned record with a baseline run")
    args = parser.parse_args()
    if args.mode == "seed" and (not args.path or args.path.exists() or not args.plan or args.plan.exists()):
        parser.error("seed requires a new --path and --plan")
    if args.mode == "pooled" and (not args.path or not args.path.is_dir()):
        parser.error("seed a store with --path first")
    if args.size <= 0 or args.passes <= 0 or (args.mode != "pooled" and args.passes != 1):
        parser.error("use positive counts and multiple passes only in pooled mode")
    result = bench(args)
    print({k: v for k, v in result.items() if k != "samples"}, file=sys.stderr)
    print(json.dumps(result))
