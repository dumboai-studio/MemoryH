"""Check workload parity and compare pooled latencies and timely responses.

Each input file is one complete run of agent_workload.py. Use separate invocations
for each store layout. Report secondary and control metrics even on a failed gate.
"""
import argparse
import json
from math import ceil, isfinite
from pathlib import Path


PRIMARY = ("list", "search", "recall", "import50")
METRICS = (*PRIMARY, "tagged", "rare", "get", "small_list")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def quantile(values, q):
    return sorted(values)[ceil(len(values) * q) - 1]


def verify(data):
    reference = data[0]

    def signature(run):
        return (run["layout"], run["rows"], run["clients"], len(run["bursts"]),
                len(run["timings"]["list"]["samples_us"]))

    layout, rows, clients, bursts, samples = signature(reference)
    require(min(rows, clients, bursts, samples) > 0, "empty run")
    for run in data:
        require(signature(run) == signature(reference), "layout, size or sample count changed")
        require(run["verified_after_restart"] == 50, "missing recovery check")
        require(run["calls_per_import"] in (1, 50), "invalid import method")
        for metric in METRICS:
            timing = run["timings"][metric]
            times = timing["samples_us"]
            require(isfinite(timing["warmup_us"]) and timing["warmup_us"] > 0,
                    f"invalid warm-up time for {metric}")
            require(len(times) == samples and all(isfinite(x) and x > 0 for x in times),
                    f"invalid timing samples for {metric}")
            require(timing["sha256"] == reference["timings"][metric]["sha256"],
                    f"response mismatch for {metric}")
            require(timing["warmup_sha256"] == reference["timings"][metric]["warmup_sha256"],
                    f"warm-up response mismatch for {metric}")
        for burst in run["bursts"]:
            replies = burst["responses_ms"]
            require(len(replies) == clients, "incomplete burst")
            require(all(code in (200, 503) and isfinite(ms) and ms >= 0 for code, ms in replies),
                    "invalid burst response")
            require(burst["ok_1s"] == sum(code == 200 and ms <= 1000 for code, ms in replies),
                    "timely response count mismatch")
    return {"layout": layout, "rows": rows, "clients": clients, "bursts_per_run": bursts,
            "samples_per_run": samples}


def compare(before, after):
    require(len(before) == len(after) > 0, "use equal nonempty sets of runs")
    result = verify(before + after)
    result["runs_per_build"] = len(before)
    for group in (before, after):
        require(len({r["binary_sha256"] for r in group}) == 1, "changed binary within a group")
        require(len({r["calls_per_import"] for r in group}) == 1, "inconsistent import methods")

    def compare_numbers(a, b, *, higher=False):
        numerator, denominator = (b, a) if higher else (a, b)
        require(denominator > 0, "undefined ratio, check baseline")
        return {"baseline": a, "candidate": b, "factor": numerator / denominator}

    for metric in METRICS:
        old, new = ([t for r in group for t in r["timings"][metric]["samples_us"]]
                    for group in (before, after))
        result[metric] = {label: compare_numbers(quantile(old, q), quantile(new, q))
                          for label, q in [("p50_us", .5), ("p95_us", .95)]}
    result["calls_per_import"] = compare_numbers(before[0]["calls_per_import"],
                                                  after[0]["calls_per_import"])
    result["burst_requests"] = result["clients"] * result["bursts_per_run"] * len(before)
    result["ok_1s"] = compare_numbers(
        *(sum(b["ok_1s"] for r in group for b in r["bursts"]) for group in (before, after)),
        higher=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--require", type=float, default=0,
                        help="minimum factor for list, search, recall, import50 P50, import calls "
                             "and correct responses within one second")
    args = parser.parse_args()
    if not isfinite(args.require) or args.require < 0:
        parser.error("--require must be finite and nonnegative")
    summary = compare(*([json.loads(f.read_text()) for f in files]
                        for files in (args.baseline, args.candidate)))
    factors = {name: summary[name]["p50_us"]["factor"] for name in PRIMARY}
    factors.update({name: summary[name]["factor"] for name in ("ok_1s", "calls_per_import")})
    failed = [name for name, gain in factors.items() if gain < args.require]
    print(json.dumps({**summary, "required_factor": args.require, "below_target": failed}, indent=2))
    if failed:
        raise SystemExit(1)
