"""Offline failure paths for hosted CI. No model, Metal or macOS imports."""
import json
import unittest
from results import AIR, http_queue, http_admission, lines, RELEASE, compare_requests, published, regressions, release_failures


class Gates(unittest.TestCase):
    def test_http_coverage_and_parity(self):
        path = AIR / "second-pass/http"
        queue = lines(path / "pressure.jsonl")
        admissions = lines(path / "admission.jsonl")
        metrics, checks = {}, {}
        http_queue(queue, metrics, checks)
        http_admission(admissions, metrics)
        self.assertIn("http.sampled.endColor", checks)
        self.assertIn("http.continuous.four.burstTPS", metrics)
        with self.assertRaises(ValueError):
            http_admission(admissions[:-1], metrics)
        with self.assertRaises(ValueError):
            http_queue(queue[:-1], metrics, checks)
        queue[0]["rows"][0]["digest"] = "mismatch"
        with self.assertRaises(ValueError):
            http_queue(queue, metrics, checks)

    def test_published_sources(self):
        ref = published()
        self.assertEqual(round(ref["metal.32k.sustained.rate"], 2), 92.73)
        self.assertEqual(round(ref["MetalEngine.text.decodeTPS"], 1), 103.7)
        self.assertEqual(round(ref["live.stableMS"]), 400)

    def test_quality_fails_by_identity_and_speed_is_advisory(self):
        ref = json.loads(RELEASE.read_bytes())
        sample = json.loads(RELEASE.read_bytes())
        sample["endurance"]["rate"] /= 3
        self.assertEqual(release_failures(sample, ref), [])
        sample["quality"]["native"]["failed"][0] = "asr-negation"
        sample["endurance"]["matchingReplies"] -= 1
        sample["long"]["code-review"]["sameIDs"] = False
        self.assertCountEqual(release_failures(sample, ref),
                              ["native.asr-negation", "endurance.token-parity", "long.code-review"])

    def test_missing_duplicate_and_truncated(self):
        row = dict(engine="MLX-VLM", group="long", block=0, name="test", text="ok", correct=True,
                   count=128, input=32585, firstTextMS=1, wall=2, cpuMJ=1, gpuMJ=2, dramMJ=3,
                   p95MB=1, processPeakMB=1, decodeTPS=10)
        def validate(rows):
            return compare_requests(rows, [("long",0,"MLX-VLM","test")],
                                    {"test":dict(limit=128, length=32585)}, False)
        self.assertTrue(validate([row])[1]["MLX-VLM.test"])
        for bad in ([], [row,row], [dict(row,input=4096)], [dict(row,count=127)], [dict(row,wall=float("nan"))]):
            with self.assertRaises(ValueError):
                validate(bad)

    def test_prior_improvement_is_protected(self):
        prev = dict(schema=1, run=dict(mode="full", workload="jobs", chip="M5", model="a", mlxModel="b"),
                    status="passed", checks={"ocr":True, "noise":False})
        self.assertEqual(regressions(dict(prev, checks={"noise":True}), prev), ["ocr"])
        with self.assertRaises(ValueError):
            regressions(dict(prev, run=dict(prev["run"],mode="smoke")), prev)

    def test_claim_drift(self):
        from published import ROOT, check_claims
        readme = (ROOT / "README.md").read_text()
        check_claims(readme)
        for old in ("326 tok/s", "93.4% shorter", "19–45% lower", "148 ms", "333.8 tokens/s", "1.40 s", "44.4% higher", "400 ms", "107.00 mJ",
                    "156×", "55×", "15.83 s", "67.7%", "52.0%", "58.3%", "43.4%"):
            with self.subTest(old=old), self.assertRaises(ValueError):
                check_claims(readme.replace(old, "999", 1))
