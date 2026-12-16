"""Offline failure paths for hosted CI. No model, Metal or macOS imports."""
import artifacts
from published import check_current
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from context_curve import read_curve
from results import public_breakdown, AIR, http_queue, http_admission, lines, RELEASE, compare_requests, published, regressions, release_failures


class Gates(unittest.TestCase):
    def test_published_runtime_drift(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            release = root / ".build/release"
            shader = "MetalEngine_MetalEngine.bundle/Shaders/test.metal"
            worker = release / "lfm3-check"
            for p in (worker, release / shader, root / "Sources/main.swift",
                      root / "agent/serve.py", root / "metal", root / "Package.swift"):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"original")
            meta = dict(worker=artifacts.digest(worker), runtimeSHA256=artifacts.runtime_digest(root),
                        shaders={shader: artifacts.digest(release / shader)})
            (root / "README.md").write_text("Documentation only")
            check_current(root, meta)
            for p in (worker, release / shader, root / "Sources/main.swift", root / "agent/serve.py"):
                p.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    check_current(root, meta)
                p.write_bytes(b"original")

    def test_artifact_drift(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shader = root / "MetalEngine_MetalEngine.bundle/Shaders/math.metal"
            shader.parent.mkdir(parents=True)
            files = [shader, root / "lfm3-check", root / "metal-engine"]
            for f in files:
                f.write_bytes(b"original")
            expected = artifacts.inventory(root)
            artifacts.verify(root, expected)
            for f in files:
                f.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    artifacts.verify(root, expected)
                f.write_bytes(b"original")
            shader.unlink()
            with self.assertRaises(ValueError):
                artifacts.verify(root, expected)

    def test_http_coverage_and_parity(self):
        path = AIR / "http"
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

    def test_context_curve_requires_complete_trials(self):
        source = AIR / "context.csv"
        rows = source.read_text().splitlines()
        self.assertEqual(sum(map(len, read_curve(source).values())), 24)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "context.csv"
            for invalid in (rows[:-1], rows[:-1] + [rows[1]], [r.replace(",128,", ",127,") for r in rows]):
                path.write_text("\n".join(invalid))
                with self.assertRaises(ValueError):
                    read_curve(path)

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
        from release_page import check_page
        readme = check_page(ROOT, (ROOT / "README.md").read_text())
        check_claims(readme)
        for old in ("all eight decode tests", "128 tokens on the 32K code prompt in 15.23 s", "Archived single-pass comparisons", "60% less", "64% less",
                    "1.96 s sooner", "2.80 s sooner", "20.43 s sooner", "| 2.34× | 1.43× | 1.44× |",
                    "| Decode at 32K | **97.5 tok/s", "| **1.06 s", "| **1.32 s", "| **1.89 GB",
                    "| **163.3 mJ", "| 1.42× | 1.83× | 1.55× |", "60.6 tok/s", "65.3 tok/s", "151% more", "2.05 GB", "37% less resident memory", "15/16", "7/11"):
            self.assertIn(old, readme)
            with self.subTest(old=old), self.assertRaises(ValueError):
                check_claims(readme.replace(old, "999", 1))

    def test_public_panel_rules(self):
        from public_cases import score
        for rule, target, good, bad in (
            ("choice", "A", "a.", "Answer A"),
            ("retrieve", ["23","50"], "50 and 23", "50, 123"),
            ("ocr", ["XY 17"], "code xy\n17", "xy 18"),
            ("detectable_format:json_format", {}, '{"s":1}', "{s:1}"),
            ("startend:quotation", {}, '"abc"', 'abc"'),
            ("punctuation:no_comma", {}, 'abc', 'a,b'),
            ("detectable_format:title", {}, '<<abc>>', '<< >>'),
            ("startend:end_checker", {"end_phrase":"yes"}, 'Yes', 'Yes.'),
            ("keywords:existence", {"keywords":["a", "b"]}, "B A", "a"),
            ("detectable_format:number_bullet_lists", {"num_bullets":1}, "- a", "- a\n- b"),
            ("detectable_content:number_placeholders", {"num_placeholders":2}, "[a][b]", "[a]"),
        ):
            with self.subTest(rule=rule):
                case = dict(rule=rule, target=target)
                self.assertTrue(score(case, good))
                self.assertFalse(score(case, bad))
                self.assertFalse(score(case, ""))

    def test_single_pass_coverage(self):
        from results import single_pass_reference
        from observations import load
        data = load()
        self.assertEqual(sum(map(len, data.values())), 278)
        ref = single_pass_reference()
        self.assertEqual(ref["MetalEngine.context.32585.decodeTPS"], 97.49)
        self.assertEqual(sum(k.startswith("public.") and k.endswith(".wall") for k in ref), 144)
        self.assertNotIn("Ollama.video-0.wall", ref)

    def test_public_ties_preserve_swapped_answers(self):
        names = ["first", "second", "neither"]
        checks = {e + "." + n: n == answer for e, answer in
                  (("MetalEngine", "first"), ("Ollama", "second"), ("MLX-VLM", "first")) for n in names}
        summary = public_breakdown(checks, names)
        self.assertIn("| Ollama | first | second |", summary)
        self.assertIn("**Missed by all three** neither", summary)
        checks["Ollama.unknown"] = checks.pop("Ollama.neither")
        with self.assertRaisesRegex(ValueError, "public case coverage"):
            public_breakdown(checks, names)

    def test_baseline_retains_live_metrics_after_retiring_prototypes(self):
        run = dict(mode="full", chip="M5", model="a", mlxModel="b", workload="c")
        previous = dict(run=run, schema=1, status="passed", checks={"ocr": True},
                        metrics={"probe.tile-search.final": 1, "prefill.unfused.ref.time": 2, "live.finishMS": 3})
        now = dict(run=run, schema=1, checks={"ocr": False}, metrics={"live.finishMS": 4})
        self.assertEqual(regressions(now, previous), ["ocr"])
        with self.assertRaisesRegex(ValueError, "live.finishMS"):
            regressions(dict(now, metrics={}), previous)
        previous["metrics"]["probe.second-pass/features.features.movie.repeat.first_ms"] = 100
        with self.assertRaisesRegex(ValueError, "movie.repeat"):
            regressions(now, previous)
