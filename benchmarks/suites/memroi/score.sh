#!/usr/bin/env bash
# Run both paired arms. Offline is the default; --live calls a paid API.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || (${2:-} != "" && ${2:-} != "--live") ]]; then
  printf 'Usage: %s PATCHED_MEMROI_CHECKOUT [--live]\n' "$0" >&2
  exit 2
fi
cd "$1"
umask 077
PYTHON=${PYTHON:-python3}
kind=offline
suffix=offline
if [[ ${2:-} == --live ]]; then
  : "${MEMROI_OPENAI_API_KEY:?Supply your own Responses-enabled API key}"
  kind=live
  suffix=sol
fi
# Refuse a partial rerun or overwriting an earlier arm; move prior outputs aside.
for mode in rrf rerank; do
  if [[ -e out/memoryh-engine-${mode}-${suffix} ]]; then
    echo "Output already exists. Use a clean MemROI output directory." >&2
    exit 2
  fi
done
"$PYTHON" - <<'PY'
from tools.run_session_baselines import load_config, build_jobs
from harness.memoryh_engine_cached import recall_engine
from harness.session_action_baselines import retrieval_query
for mode in ("rrf", "rerank"):
    jobs, *_ = build_jobs(load_config(f"configs/offline-memoryh-engine-{mode}.json"))
    if len(jobs) != 24:
        raise ValueError("Expected all 24 probes")
    for job in jobs:
        recall_engine(job, retrieval_query(job["task"]), f"memoryh_engine_{mode}", top_k=8, budget=4096)
PY
for mode in rrf rerank; do
  arm="memoryh_engine_${mode}"
  bundle="out/memoryh-engine-${mode}-${suffix}/${arm}"
  config="configs/${kind}-memoryh-engine-${mode}"
  if [[ $kind == live ]]; then config="${config}-sol"; fi
  "$PYTHON" tools/run_session_baselines.py --config "${config}.json"
  "$PYTHON" - "$bundle" <<'PY'
import json
from pathlib import Path
import sys
folder = Path(sys.argv[1])
rows = [json.loads(line) for line in (folder / "probes.jsonl").read_text().splitlines()]
metrics = json.loads((folder / "metrics.json").read_text())
if (len(rows) != 24 or len({r["probe_id"] for r in rows}) != 24
        or not all(r["status"] == "completed" for r in rows)
        or metrics["fields_total"] != 110 or metrics.get("judge", {}).get("errors", 0)):
    raise SystemExit("Incomplete or non-comparable MemROI run")
PY
  "$PYTHON" tools/audit_bundle.py "$bundle"
done
if [[ $kind == offline ]]; then echo 'Mock run: validation only, not an accuracy score.'; fi
