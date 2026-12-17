"""Replay only eligible checkpoint prefixes. Write paired RRF and reranked contexts."""
from __future__ import annotations
import argparse
import contextlib
import os
import tempfile
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without Python optimization; checkpoint assertions must remain enabled.")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--memroi", type=Path, required=True, help="patched MemROI checkout")
parser.add_argument("--engine", type=Path, required=True, help="patched MemoryH source checkout")
parser.add_argument("--assets-root", type=Path, help="MemoryH repository with prepared target/ assets (default: --engine)")
parser.add_argument("--worker", type=Path, help="instrumented locomo_runner binary")
parser.add_argument("--probes", type=int, default=24, choices=range(1, 25), metavar="1..24")
args = parser.parse_args()
memroi = args.memroi.resolve(strict=True)
engine = args.engine.resolve(strict=True)
assets = (args.assets_root or engine).resolve(strict=True)
binary = (args.worker or engine / "target/release/examples/locomo_runner").resolve(strict=True)
os.chdir(memroi)
sys.path.insert(0, str(memroi))
from harness.memoryh_store_backend import _body
from harness.session_action_baselines import compact_json, iso_utc, pack_complete_context, retrieval_query
from tools.run_session_baselines import build_jobs, load_config

# Only bundled local model roles; never use shell endpoint or credential overrides.
for key in list(os.environ):
    if key.startswith(("MEMORYH_", "OPENAI_", "ANTHROPIC_")) or key == "ONNX_RUNTIME_LIB":
        del os.environ[key]
suite = engine / "benchmarks/suites"
loader = importlib.util.spec_from_file_location("memoryh_native_runner", suite / "longmemeval/longmemeval-everos-retrieve.py")
runner = importlib.util.module_from_spec(loader)
loader.loader.exec_module(runner)
bench = runner.module("memroi_scann", suite / "scann/benchmark-scann.py")
runner.ROOT = assets
if runner.routing_manifest():
    raise ValueError("This recipe requires the bundled local roles, not a routing manifest.")
models = assets / "target/memoryh-models"
ggml = assets / "target/qwen-ggml-q8"
server = assets / "target/scann-eval/deps/llama/llama-server"
planner = models / "splitter" / bench.GGUF
for file in (server, planner, runner.scann_library(), *runner.ggml_assets(ggml, "qwen-embedding.gguf"),
             *runner.ggml_assets(ggml, "yuanbao.gguf"), models / "qwen/tokenizer.json",
             models / "yuanbao/tokenizer.json"):
    if not file.is_file():
        raise FileNotFoundError(file)
settings = dict(runner.DEFAULT_SETTINGS,
                MEMORYH_ENCODER_MPS_DIR=str(ggml),
                MEMORYH_YUANBAO_MPS_DIR=str(ggml))

@contextlib.contextmanager
def worker(folder):
    with (bench.local_splitter(server, planner, folder, slots=1, cache_prompt=True,
                               context_per_slot=4096, cache_mib=64) as address,
          tempfile.TemporaryDirectory(dir=folder) as tmp,
          (folder / "native.log").open("a") as log):
        assert address.startswith("127.0.0.1:")
        with runner.start_worker(binary, Path(tmp) / "initial", address, settings, log) as proc:
            assert runner.request(proc, {"op": "ready"}) == {"ready": True}
            yield proc, Path(tmp)

cfg = load_config("configs/offline-memoryh-full.json")
jobs, hashes, derived = build_jobs(cfg)
assert len(jobs) == 24 and not derived
assert hashes == {
    "corpus": "4b21a0b8230557002d8fcb71c45255cfcf109fb9de795e6e51477479cec9ba04",
    "sessions": "8a32d0621da1266498cfc23b55ec9f3891edda805840e0b97192418549d21c05",
    "rubric": "fbae9fdcc4425027ca88d22e2b09fbe6b097f1b1c7cd5cd29e6c1b6084580e63",
}
limit, budget = 8, 4096
out = Path("out/memoryh-engine-paired-retrieval")
out.mkdir(parents=True, exist_ok=True, mode=0o700)
nprobe = args.probes
outfile = out / ("smoke.jsonl" if nprobe < 24 else "paired.jsonl")
if outfile.exists():
    raise FileExistsError(outfile)
os.umask(0o077)

prior = {}
progress = dict()
fallbacks = []
def sha(value):
    return hashlib.sha256(compact_json(value).encode()).hexdigest()
def pack(ids, lookup):
    found = [lookup[i] for i in ids[:limit]]
    def chunk(number,row):
        i, when, body = row
        return f"M{number} [#{i}{' ' + when if when else ''}]: {body}"
    raw = [chunk(n,row) for n,row in enumerate(found,1)]
    _,_,truncated,omitted,selected = pack_complete_context(raw,budget,min_items=0)
    display = sorted(found[i] for i in selected)
    return dict(chunks=[chunk(n,row) for n,row in enumerate(display,1)], ids=ids[:limit],
                selected=[found[i][0] for i in selected], omitted=omitted, truncated=truncated)

with worker(out) as (proc, tmp), outfile.open("x") as f:
    for ith, job in enumerate(jobs[:nprobe],1):
        family = str(job["scenario_id"])
        messages = job["messages"]
        old = prior.get(family,[])
        new = [sha(dict(m)) for m in messages]
        if new[:len(old)] != old:
            raise ValueError("divergent or future-contaminated checkpoint")
        lookup, turns = {}, []
        for i,m in enumerate(messages):
            body = _body(m)
            if not body:
                continue
            stamp = m.get("timestamp")
            date = iso_utc(stamp) if isinstance(stamp,(int,float)) and not isinstance(stamp,bool) else ""
            rid = f"S0:{i}"
            lookup[rid] = (i,date,body)
            if i >= len(old):
                turns.append(dict(id=rid,text=body,date=date))
        request = runner.request
        st = tmp / ("family-"+sha(family))
        assert request(proc,{"op":"reset","dir":str(st)}) == {"reset":True}
        for i in range(0,len(turns),16):
            batch=turns[i:i+16]
            assert request(proc,{"op":"insert","turns":batch,"bulk":True}) == {"inserted":len(batch)}
        latest = max([row[1] for row in lookup.values() if row[1]] or ["2026-11-22"])
        query = retrieval_query(job["task"])
        result = request(proc,{"op":"search","question":query,"date":latest[:10],
                              "top_k":limit,"debug_recall":True})
        assert request(proc,{"op":"close"}) == {"closed":True}
        pair = result["profile"]["paired"]
        fallback = bool(pair.get("planner_fallback"))
        if fallback: fallbacks.append(job["probe_id"])
        fusion, fixed = pair["fusion"], pair["fixed"]
        if fallback:
            # This trace records the post-rerank fallback order for both arrays
            # and cannot serve as a true RRF-vs-fixed comparison.
            fusion = None
        assert set(fixed) <= lookup.keys()
        if fusion is not None: assert set(fusion)==set(fixed)
        product=[r["id"] for r in result["results"]]
        assert set(product) <= lookup.keys()
        row=dict(probe_id=job["probe_id"], scenario=family,prefix_hash=sha(new),query_hash=sha(query),
                 indexed=len(lookup), delta=len(turns), fallback=fallback,
                 rrf=pack(fusion,lookup) if fusion is not None else None,
                 fixed=pack(fixed,lookup),product=pack(product,lookup),
                 candidates=len(fixed),model_pairs=pair.get("first_pairs"))
        f.write(json.dumps(row,ensure_ascii=False)+"\n");f.flush()
        prior[family]=new
        print(f"{ith}/{nprobe} {row['probe_id']} candidates={row['candidates']} pairs={row['model_pairs']} fallback={fallback}",flush=True)
print(json.dumps({"probes":nprobe,"fallbacks":fallbacks,"source_hashes":hashes,"top_k":limit,"budget":budget}))

if fallbacks:
    raise SystemExit("Non-comparable planner fallback; do not score these contexts.")
