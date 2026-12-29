"""Regression checks for the service workload comparison. No server needed."""
import unittest

from benchmarks.suites.storage.compare_agent_workload import METRICS, compare


def run(samples, *, candidate=False):
    replies = [[200, 1000], [200, 2] if candidate else [503, 1], [200, 1001]]
    return {
        "layout": "mixed", "rows": 1000, "clients": 3,
        "binary_sha256": "new" if candidate else "old",
        "verified_after_restart": 50, "calls_per_import": 1 if candidate else 50,
        "bursts": [{"responses_ms": replies, "ok_1s": 2 if candidate else 1}],
        "timings": {k: {"samples_us": samples.copy(), "sha256": k, "warmup_us": 50,
                        "warmup_sha256": "first-" + k} for k in METRICS},
    }


class CompareAgentWorkload(unittest.TestCase):
    def test_pool_samples_and_count_only_timely_successes(self):
        baseline = [run([50, 100]), run([20, 200])]
        candidate = [run([2, 20], candidate=True), run([5, 10], candidate=True)]
        result = compare(baseline, candidate)
        self.assertEqual(result["search"]["p50_us"], {"baseline": 50, "candidate": 5, "factor": 10})
        self.assertEqual(result["search"]["p95_us"]["baseline"], 200)
        self.assertEqual(result["ok_1s"], {"baseline": 2, "candidate": 4, "factor": 2})
        self.assertEqual(result["burst_requests"], 6)
        self.assertEqual(result["calls_per_import"]["factor"], 50)

    def test_changed_response_or_missing_recovery_fails_even_for_control(self):
        for field in ("sha256", "warmup_sha256"):
            candidate = run([1])
            candidate["timings"]["rare"][field] = "changed"
            with self.assertRaisesRegex(ValueError, "response mismatch"):
                compare([run([100])], [candidate])
        with self.assertRaisesRegex(ValueError, "recovery"):
            compare([run([100])], [dict(run([1]), verified_after_restart=49)])

    def test_incomplete_or_incomparable_runs_fail(self):
        invalid = run([1])
        invalid["bursts"][0]["ok_1s"] += 1
        short = run([1])
        short["bursts"][0]["responses_ms"].pop()
        for candidate in (invalid, short, run([float("nan")]), run([1, 2]),
                          dict(run([1]), layout="sealed"), dict(run([1]), rows=250)):
            with self.assertRaises(ValueError):
                compare([run([100])], [candidate])
        with self.assertRaisesRegex(ValueError, "changed binary"):
            compare([run([100]), run([100])], [run([1]), dict(run([1]), binary_sha256="changed")])
