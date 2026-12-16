"""Offline invariants. Synthetic observations in this module are never benchmark evidence."""
from collections import Counter
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import tarfile
import unittest

from artifacts import digest
from bench_protocol import (ARMS, METAL, MLX, OLLAMA, PRIMARY, analyze, coverage, describe,
                            fingerprint, orders, paired, schedule, validate)
from candidate import ARCHIVE, STATIC, WORKER, inspect_package
from bench_protocol import stream_metrics, independent
from diagnostic_stats import speech_row, http_block
from publication import chart, highlights, summary, summarize
import video_panel


def sample():
    plan = schedule("smoke", {"text-code": "short", "text-control": "short"})
    plan["workload"] = fingerprint(plan)
    rows = []
    for job in plan["jobs"]:
        fixed = job["name"] == "text-code"
        for engine in job["order"]:
            row = dict(name=job["name"], block=job["block"], engine=engine,
                       mode="fixed" if fixed else "natural", input=29 if fixed else 25,
                       expectedInput=29 if fixed else None, limit=128 if fixed else 12,
                       count=128 if fixed else 1, correct=None if fixed else True, cached=None if engine==MLX else 0,
                       cachePolicy={MLX:"request-local", METAL:"reported", OLLAMA:"log"}[engine], warmupMS=2, startupWarmMS=3, teardownMS=.1,
                       wallMS=4 if engine == METAL else 8, firstMS=1, footprintMB=2,
                       rssMB=3, p95MB=1.9, sampledServerMB=2, sampleCount=1,
                       energyMJ=8, cpuMJ=2, gpuMJ=4, dramMJ=2)
            if fixed:
                marks = [1 + i*(.01 if engine == METAL else .02) for i in range(128)]
                row.update(mjPerToken=8/128, eventsMS=marks, **stream_metrics(marks,128))
            rows.append(row)
    return plan, rows


def mock_panel(tier):
    template = next(r for r in sample()[1] if r["name"] == "text-control")
    state = dict(ac=True, lowPower=0, thermal=0)
    rows = []
    for job in video_panel.panel_plan(tier)["jobs"]:
        name = job["name"]
        task = video_panel.CASES[name]
        for engine in job["order"]:
            row = dict(template, name=name, engine=engine, block=job["block"],
                       before=state, after=state, limit=task["limit"], cachePolicy="request-local", cached=None)
            del row["firstMS"]
            if engine == METAL:
                n = 20 if name in ("av-early", "av-late") else 4
                row["videoInfo"] = dict(hardwareDecoded=True, width=256, height=256, timestamps=list(range(n)),
                                        questionTokens=int("wave" in task),
                                        soundtrackTokens=[int(task.get("soundtrack", True))] * n)
            rows.append(row)
    return dict(cases=fingerprint(video_panel.CASES), files=dict.fromkeys(video_panel.FILES,"a"*64), trials=rows)


class ProtocolTests(unittest.TestCase):
    def test_native_av_panel(self):
        for tier, count in [("regression", 16), ("release", 80)]:
            panel = mock_panel(tier)
            self.assertEqual(len(panel["trials"]), count)
            self.assertEqual({r["name"] for r in panel["trials"] if r["engine"] == MLX}, {"av-muted"})
        result = {key: {} for key in ("metrics", "checks", "samples", "pairs")}
        panel = mock_panel("regression")
        missed = next(r for r in panel["trials"] if r["name"] == "av-late")
        missed["correct"] = False
        video_panel.include(result, panel, "regression")
        self.assertEqual(result["checks"]["av-late/MetalEngine"], {"passed": 1, "total": 2})
        self.assertEqual(result["metrics"]["av-late/MetalEngine/wallMS"]["n"], 2)
        self.assertEqual(result["metrics"]["av-late/MetalEngine/successfulWallMS"]["n"], 1)
        self.assertIn("av-muted/MLX-VLM/wallMS", result["pairs"])
        self.assertIn("av-late | MetalEngine | 1/2", "\n".join(video_panel.report(result)))
        for name, field, value in (("av-late","timestamps",[0]), ("av-order-hd","hardwareDecoded",False),
                                   ("av-muted","soundtrackTokens",[1]*4), ("av-spoken","questionTokens",0),
                                   ("av-transcript","soundtrackTokens",[0]*4)):
            bad = deepcopy(panel)
            row = next(r for r in bad["trials"] if r["name"] == name and r["engine"] == METAL)
            row["videoInfo"][field] = value
            with self.assertRaises(ValueError):
                video_panel.include(result, bad, "regression")
        panel["trials"].pop()
        with self.assertRaises(ValueError):
            video_panel.include(result, panel, "regression")

    def test_counterbalanced_schedule(self):
        for arms in (PRIMARY, tuple(ARMS), tuple(ARMS)[:4]):
            n = len(arms)
            count = n * (2 if n % 2 else 1)
            cycle = list(orders(arms, count, "replay"))
            self.assertEqual(cycle, list(orders(arms, count, "replay")))
            for column in zip(*cycle):
                self.assertEqual(Counter(column), Counter({e: count//n for e in arms}))
            adjacent = Counter(pair for row in cycle for pair in zip(row,row[1:]))
            self.assertEqual(adjacent, Counter({(a,b):count//n for a in arms for b in arms if a != b}))

    def test_coverage(self):
        for tier, count in [("smoke",15), ("regression",85), ("release",1880)]:
            jobs = schedule(tier, coverage(tier))["jobs"]
            self.assertEqual(sum(len(job["order"]) for job in jobs), count)
            for job in jobs:
                if job["group"] == "video":
                    self.assertEqual(set(job["order"]), {METAL, MLX})
                if job["name"] == "review-32585" and tier == "release":
                    self.assertEqual(set(job["order"]), set(ARMS))

    def test_bootstrap_matches_original_draws(self):
        from random import Random
        from statistics import median
        from bench_protocol import SEED, percentile
        def interval(samples):
            return [percentile(samples, p) for p in (.025, .975)]
        for n in (10, 11, 20):
            a = [1 + (i*7)%17 for i in range(n)]
            b = [1 + (i*9)%13 for i in range(n)]
            ratios = [x/y for x,y in zip(a,b)]
            rng = Random(SEED)
            expected = interval([median(rng.choices(ratios,k=n)) for _ in range(4000)])
            self.assertEqual(paired(dict(enumerate(a)),dict(enumerate(b)))["interval"],expected)
            for other in (b, b+[5]):
                rng = Random(SEED)
                expected = interval([median(rng.choices(a,k=n)) / median(rng.choices(other,k=len(other)))
                                     for _ in range(4000)])
                self.assertEqual(independent(a,other)["interval"],expected)

    @unittest.skipUnless(sys.platform == "darwin", "macOS transport and sampler")
    def test_local_stream_and_sampling(self):
        import os
        from unittest.mock import patch
        from harness_cost import responder, m, llama_cpp
        marks = []
        task = dict(prompt="Synthetic", limit=128, _visible=lambda:marks.append(True))
        with responder() as path, patch("subprocess.Popen",side_effect=AssertionError("external client")):
            result = llama_cpp.completion(path,"",task)
            self.assertEqual((result["count"],len(marks),result["cached"]),(128,128,0))
        with self.assertRaises(ValueError):
            m.server_tree(os.getpid(),False)
        with self.assertRaises(RuntimeError):
            m.collect.measure(os.getpid(),lambda:{},tree={os.getpid(),2147483647})
        checks = m.Conditions(True)
        for ac,mode in ((False,0),(True,1)):
            checks.probe = lambda: dict(ac=ac, lowPower=mode)
            with self.assertRaises(ValueError):
                checks.read()

    @unittest.skipUnless(sys.platform == "darwin", "M5 release prerequisites")
    def test_release_preflight(self):
        import os
        from unittest.mock import patch
        import measurement
        with TemporaryDirectory() as temp, patch.dict(os.environ, METALENGINE_GGUF=temp):
            root = Path(temp)
            for name in ("llama-server", "text.gguf", "media.gguf"):
                (root / name).write_bytes(name.encode())
            with patch("shutil.which", return_value=str(root / "llama-server")), patch.multiple(
                measurement.artifacts, GGUF=digest(root/"text.gguf"), PROJECTOR=digest(root/"media.gguf")
            ):
                self.assertEqual(measurement.llama_config().gguf, root/"text.gguf")
                (root/"media.gguf").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    measurement.llama_config()

            with patch.object(sys, "argv", ["suite.py", "release", temp]):
                import suite
            with patch.object(suite, "stage", side_effect=StopIteration) as stage, patch(
                "measurement.power_reader", return_value=lambda: dict(ac=True, lowPower=0, thermal=0)
            ):
                with self.assertRaises(StopIteration):
                    suite.measure_release()
                self.assertEqual(stage.call_args.args[0], "endurance")

    def test_invalid_measurements(self):
        plan, rows = sample()
        validate(plan, rows)
        for bad in (rows[:-1], rows[::-1], rows+rows[:1]):
            with self.assertRaises(ValueError):
                validate(plan, bad)
        for change in (dict(count=127), dict(input=28), dict(cached=1), dict(wallMS=float("nan")),
                       dict(firstMS=100), dict(correct=True), dict(energyMJ=9), dict(rssMB=0),
                       dict(sampleCount=0), dict(mode="natural")):
            bad = deepcopy(rows)
            next(r for r in bad if r["mode"]=="fixed").update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(plan, bad)
        with self.assertRaises(ValueError):
            validate(plan, [dict(r, correct=None) for r in rows])
        bad = [dict(r, before=dict(ac=True, lowPower=0, thermal=1), after=dict(ac=True, lowPower=0))
               for r in rows]
        with self.assertRaises(ValueError):
            validate(dict(plan, tier="release"), bad)

    def test_paired_direction_and_uncertainty(self):
        data = analyze(*sample())
        for metric in ("wallMS", "decodeTPS"):
            pair = data["pairs"][f"text-code/{OLLAMA}/{metric}"]
            self.assertEqual(pair, dict(n=1, ratio=2, interval=None, verdict="inconclusive",
                                        difference=-4 if metric=="wallMS" else 50000))
        a = dict.fromkeys(range(10), 1)
        for value, label in ((.5,"improvement"), (1,"equivalent"), (2,"regression")):
            self.assertEqual(paired(a,dict.fromkeys(a,value))["verdict"], label)
        with self.assertRaises(ValueError):
            paired(a,{0:1})
        self.assertIsNone(describe(range(39))["p95"])
        self.assertEqual(describe(range(1,41))["p95"], 38)
        # A missing token event on one engine must not silently shrink a pair.
        plan, rows = sample()
        next(r for r in rows if r["engine"]==MLX and r["mode"]=="fixed").pop("decodeTPS")
        with self.assertRaises(ValueError):
            analyze(plan, rows)

    def test_correctness_gates_and_rendering(self):
        plan, rows = sample()
        run = dict(commit="test", model="a", mlxModel="b", hardware="c", chip="M5", ramBytes=1,
                   packageSHA256="x", worker="y")
        prior = summarize(plan, run, rows, {}, {"old":True})
        prior["profiles"] = {e: ARMS[e] for e in PRIMARY}
        self.assertEqual(summary(prior), summary(json.loads(json.dumps(prior,sort_keys=True))))
        slow = [dict(r, wallMS=r["wallMS"]*2) for r in rows]
        self.assertEqual(summarize(plan, run, slow, {}, {"old":True}, prior)["status"], "passed")
        self.assertEqual(summarize(plan, run, rows, {}, {"old":False}, prior)["status"], "failed")
        with self.assertRaises(ValueError):
            summarize(plan, dict(run, chip="different"), rows, {}, {}, prior)
        with self.assertRaises(ValueError):
            summarize(plan, run, rows, {}, {}, dict(prior,status="failed"))
        next(r for r in rows if r["mode"]=="natural")["correct"] = False
        self.assertEqual(summarize(plan, run, rows, {}, {})["status"], "failed")

    def test_release_figures_share_observations(self):
        metrics = {f"review-32585/{e}/{k}":describe([v]*10) for e in ARMS for k,v in
                   (("wallMS",1250), ("firstMS",100), ("footprintMB",1800))}
        self.assertEqual(highlights(dict(metrics=metrics)).count("1.25 s"), len(ARMS))
        self.assertEqual(chart(dict(metrics=metrics)).count("1.25 s"), len(ARMS))
        metrics["review-32585/MetalEngine/firstMS"]["n"] = 9
        with self.assertRaises(ValueError):
            highlights(dict(metrics=metrics))

    def test_precision_pairs_and_regression_verdicts(self):
        plan, rows = sample()
        for job in plan["jobs"]:
            job["order"].append("MetalEngine-BF16")
        rows = [dict(next(r for r in rows if r["engine"] == (METAL if e=="MetalEngine-BF16" else e)
                          and r["name"] == job["name"]), engine=e)
                for job in plan["jobs"] for e in job["order"]]
        analysis = analyze(plan,rows)
        self.assertIn("text-code/MetalEngine vs MetalEngine-BF16/decodeTPS", analysis["precision"])
        for higher, label in [(True, "improvement"), (False, "regression")]:
            self.assertEqual(independent([5]*10,[10]*10,higher)["verdict"],label)
        self.assertEqual(independent([1]*10,[1]*10)["verdict"],"equivalent")
        self.assertEqual(independent([1]*3,[2]*3)["verdict"],"inconclusive")
        self.assertEqual(independent([0]*10,[2]*10)["verdict"],"inconclusive")

    def test_scoring_and_successful_latency(self):
        import runpy
        shape = runpy.run_path(str(Path(__file__).parents[1]/"m5-air/repro/grade.py"))["shapes"]
        for good in ("2; blue", "There are 2 shapes; the square is blue.", "Two shapes, blue."):
            self.assertTrue(shape(good))
        for bad in ("2; red", "3; blue", "2, the square is not blue", "2 blue or red"):
            self.assertFalse(shape(bad))
        plan, rows = sample()
        bad = next(r for r in rows if r["mode"]=="natural" and r["engine"]==METAL)
        bad["correct"] = False
        report = analyze(plan,rows)
        self.assertIn("text-control/MetalEngine/wallMS",report["metrics"])
        self.assertNotIn("text-control/MetalEngine/successfulWallMS",report["metrics"])
        self.assertIn("text-control/Ollama/successfulWallMS",report["metrics"])

    def test_stream_event_integrity(self):
        plan, rows = sample()
        for change in (dict(eventsMS=[]), dict(p95GapMS=1), dict(cachePolicy="unknown"),
                       dict(warmupMS=0), dict(startupWarmMS=1), dict(teardownMS=0), dict(eventsMS=[1]*128)):
            bad = deepcopy(rows)
            next(r for r in bad if r["mode"]=="fixed").update(change)
            with self.assertRaises(ValueError):
                validate(plan,bad)

    def test_speech_and_http_recomputation(self):
        sample = dict(marks=[.1,.2], sizes=[1440,1920], seconds=.3)
        self.assertAlmostEqual(speech_row(sample)["gapMS"],40)
        with self.assertRaises(ValueError):
            speech_row(dict(sample, sizes=[5]))
        row = dict(digest="abc", tokens=96, first_ms=1, total_ms=50, p95_ms=1, max_ms=2)
        arms = ["serial","continuous"]
        records = [dict(arm=a, case=c, rows=[row]*n, seconds=2, burst_tok_s=192)
                   for a in arms for c,n in (("four",4),("late",2))]
        self.assertEqual(http_block(records, arms)["http/continuous/four/fairness"],1)
        records[0]["seconds"] = 3
        with self.assertRaises(ValueError):
            http_block(records,arms)

    def test_reserved_panel_disjoint(self):
        from public_cases import disjoint
        dev = {"text":[dict(name="a",prompt="message")]}
        disjoint(dev, {"text":[dict(name="b",prompt="another")]})
        for bad in (dict(name="b",prompt="message"),dict(name="a",prompt="another")):
            with self.assertRaises(ValueError):
                disjoint(dev, {"text":[bad]})

    def test_diagnostic_regressions_and_recomputation(self):
        from diagnostic_stats import diagnostics
        from results import live
        from unittest.mock import patch
        from bench_protocol import TIERS, Tier
        records = [dict(clip=c, trial=i, drafts=[[50]], correct=True, delays_ms=[1]*n, finish_ms=22)
                   for c,n in zip(("fox396","negation","quiet","gapped"),(9,12,12,21)) for i in (1,2)]
        speech = {f"{a}/{i}":[dict(marks=[.1,.2],sizes=[1440,1920],seconds=.3)]
                  for a in ("native","ollama") for i in range(1,13)}
        data = dict(live=records, diagnosticMetrics=live(records), synthesis=dict(trials=speech),
                    endurance=[dict(tokens=90000,seconds=900,deliveredTPS=100,minutes=[100]*15,
                                    p95GapMS=11,gpuMJPerToken=83)])
        def report():
            result = dict(metrics={},samples={})
            with patch.dict(TIERS, release=Tier(1,1,1,1,1,1,1)):
                diagnostics(result, data, "release")
            return result
        first = report()
        self.assertEqual(first["samples"]["endurance/slowdown"],[0])
        self.assertEqual(first["samples"]["live/quiet/finishMS"],[22,22])
        speech["native/1"][0]["marks"][0] = .15
        self.assertNotEqual(report()["metrics"],first["metrics"])
        records[0]["correct"] = False
        with self.assertRaises(ValueError):
            report()

    def test_prior_includes_diagnostics(self):
        plan,rows = sample()
        run = dict(commit="old", model="a", mlxModel="b", hardware="c", chip="M5", ramBytes=1)
        metrics = {"live.finishMS":60, "metal.speech.firstMS":100}
        old = summarize(plan,run,rows,dict(diagnosticMetrics=dict(metrics)),{})
        metrics["metal.speech.firstMS"] *= 2
        now = summarize(plan,run,rows,dict(diagnosticMetrics=metrics),{},old)
        self.assertEqual(now["changes"]["diagnostic/metal.speech.firstMS"]["difference"],100)
        self.assertEqual(now["status"],"passed")
        self.assertEqual(summarize(plan,run,rows,{}, {},old)["status"],"failed")
        old["samples"]["diagnostic/live.finishMS"] = [1]
        with self.assertRaises(ValueError):
            summarize(plan,run,rows,{}, {},old)

    def test_generated_release_page_and_drift(self):
        from release_page import archive_id, check_page, historical, render, ROOT
        from publication import write
        from context_curve import EXCERPTS
        from bench_protocol import LLAMA, Q8
        page = historical((ROOT/"README.md").read_text())
        data = dict(tag="v1.2.3",snapshot="abc",http=210,live=130,sustained=90,speech=88,
                    review={e:{k:describe([100]*10) for k in ("wallMS","firstMS","footprintMB","rssMB",
                           "mjPerToken","decodeTPS")} for e in (*PRIMARY, LLAMA, Q8)},
                    media={k:{e:dict(wall=55,passed=2,total=10) for e in PRIMARY}
                           for k in ("shapes1024","mixed-amount","asr-negation")},
                    quality={k:dict.fromkeys(PRIMARY,23) for k in ("held","public")},
                    curve={e:dict.fromkeys(map(str,EXCERPTS),99) for e in (*PRIMARY,LLAMA)})
        generated, svg = render(page,data)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"evals/published"
            path.mkdir(parents=True)
            write(path/"manifest.json",dict(archive=archive_id(page),release=fingerprint(data),snapshot="abc"))
            write(path/"results.json",data)
            (path/"overview.svg").write_text(svg)
            self.assertEqual(check_page(root,generated), page)
            with self.assertRaises(ValueError):
                check_page(root,generated.replace("210.0 tok/s","610.0 tok/s"))
            (path/"overview.svg").write_text("stale")
            with self.assertRaises(ValueError):
                check_page(root,generated)

    def test_release_round_trip(self):
        """A reduced synthetic release crosses the same serialization boundary as Actions."""
        from unittest.mock import patch
        import publication as pub
        from bench_protocol import TIERS, Tier, FIXED, SEED, HEAD, CACHE, Q8
        from results import live
        import artifacts
        from release_page import ROOT, extract
        def trial(name, block, e):
            fixed = name in FIXED
            row = dict(next(r for r in sample()[1] if r["engine"]==METAL and (r["mode"]=="fixed")==fixed))
            local = e in (MLX,Q8,HEAD,CACHE) or e == METAL and not fixed and name != "text-control"
            state = dict(ac=True,lowPower=0,thermal=0)
            row.update(name=name, engine=e, block=block, before=state, after=state,
                       cachePolicy="request-local" if local else "log" if e==OLLAMA else "reported",
                       cached=None if local else 0)
            if fixed:
                row.update(input=FIXED[name],expectedInput=FIXED[name])
            if name.startswith("asr-"):
                row.update(wordError=dict(refWords=3,wordEdits=0))
            return row

        with TemporaryDirectory() as tmp, patch.dict(TIERS,release=Tier(1,1,1,1,1,1,1)):
            out = Path(tmp)
            package = out/"diagnostics"/ARCHIVE
            package.parent.mkdir()
            package.write_bytes(b"fixture")
            plan = schedule("release",coverage("release"))
            names = [f"OCRBench-{i:03}" for i in range(25)]
            plan.update(holdout=dict.fromkeys(names,"test"),inputs=dict.fromkeys(coverage("release"),"test"),
                        references=dict(public="test",reserve="test"))
            plan["workload"] = fingerprint(plan)
            pub.write(out/"plan.json",plan)
            pub.write(out/"completed.json",["package-and-controls","fidelity","calibration","paired-matrix",
                                            "concurrency","native-video","holdout","speech","endurance","verified"])
            rows = [trial(j["name"],j["block"],e) for j in plan["jobs"] for e in j["order"]]
            controls = {f"public.{e}.case{i}":True for e in PRIMARY for i in range(48)}
            controls["live.names"] = True
            listen = [dict(clip=c, trial=i, drafts=[[50]], correct=True, delays_ms=[1]*n, finish_ms=22)
                      for c,n in zip(("fox396","negation","quiet","gapped"),(9,12,12,21)) for i in (1,2)]
            client = dict(tokens=96,first_ms=3,total_ms=4,digest="a",p95_ms=1,max_ms=1)
            block = [dict(arm=a,case=c,seconds=2,burst_tok_s=192,rows=[client]*n)
                     for a in next(orders(["serial","continuous"],1,"queue")) for c,n in (("four",4),("late",2))]
            extra = dict(live=listen, diagnosticMetrics=live(listen), http=dict(trials=[block]),
                         nativeVideo=mock_panel("release"),
                         calibration=dict(idleMJPerSecond=1, memorySampler=[dict(count=128,wallMS=10,sampling=k)
                                           for k in (True,False,False,True)]),
                         holdout=[trial(n,0,e) for n,order in zip(names,orders(PRIMARY,len(names),SEED)) for e in order],
                         synthesis=dict(trials={f"{a}/{i}":[dict(marks=[.1],sizes=[1440],seconds=.2)]
                                              for i in range(1,13) for a in ("native","ollama")}),
                         endurance=[dict(tokens=90000,seconds=900,minutes=[100]*15,deliveredTPS=100,
                                         p95GapMS=11,gpuMJPerToken=83)],
                         replay=dict(steps=1,tape="tape",disagreements=[],predicted="test",promptIDs=dict.fromkeys(FIXED,"hash"),
                                     cross={e:dict(steps=1,errors=[[0,0]],forwardMS=[1],disagreements=[])
                                            for e in (MLX,Q8)}))
            run = dict(commit="revision",worker=digest(package),packageSHA256=digest(package),
                       harness=artifacts.harness_digest(ROOT),runtimeSHA256=artifacts.runtime_digest(ROOT),
                       candidate=True,dirty=False,chip="M5",model="a",mlxModel="b",hardware="c",ramBytes=1)
            prior = summarize(plan,dict(run,packageSHA256="old"),rows,extra,controls)
            with patch.object(pub,"inspect_package",return_value=package.read_bytes()):
                pub.finish(out,plan,run,rows,extra,controls,prior)
                pub.verify(out,package,"revision",prior)
                snap = json.loads((out/"snapshot.json").read_bytes())
                self.assertEqual(extract(snap,"v1.2.3")["quality"]["held"][METAL],25)
                self.assertIn("av-early/MetalEngine/wallMS", snap["changes"])
                # Previous v4 releases with no native panel remain valid baselines.
                old = deepcopy(prior)
                del old["extra"]["nativeVideo"]
                for field in ("metrics", "checks", "samples", "pairs"):
                    old[field] = {k:v for k,v in old[field].items() if not k.startswith("av-")}
                derived = summarize(plan,run,rows,extra,controls,old)
                self.assertEqual(derived["status"], "passed")
                self.assertNotIn("av-early/MetalEngine/wallMS", derived["changes"])
                altered = deepcopy(extra)
                altered["nativeVideo"]["files"]["early.mp4"] = "b"*64
                delta = summarize(plan,run,rows,altered,controls,prior)
                self.assertNotIn("av-early/MetalEngine/wallMS", delta["changes"])
                self.assertIn("av-late/MetalEngine/wallMS", delta["changes"])
                altered["nativeVideo"]["trials"][0]["correct"] = False
                self.assertEqual(summarize(plan,run,rows,altered,controls,prior)["status"], "failed")
                self.assertIn("speech/native/1/firstMS",snap["changes"])
                self.assertIn("http/continuous/four/burstTPS",snap["changes"])
                evidence = json.loads((out/"diagnostic-trials.json").read_bytes())
                evidence["extra"]["synthesis"]["trials"]["native/1"][0]["seconds"] *= 2
                pub.write(out/"diagnostic-trials.json",evidence)
                with self.assertRaisesRegex(ValueError,"Derived results"):
                    pub.verify(out,package,"revision",prior)

    def test_candidate_integrity_and_paths(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            archive = root / ARCHIVE
            sidecar = root / (ARCHIVE+".sha256")
            for f in STATIC:
                (root/f).parent.mkdir(parents=True, exist_ok=True)
                (root/f).write_bytes(b"contents")

            def bundle(extra=()):
                with tarfile.open(archive, "w:gz") as tf:
                    for name in (*STATIC, WORKER, *extra):
                        entry = tarfile.TarInfo("MetalEngine/" + name)
                        entry.size, entry.mode = 8, 0o755
                        tf.addfile(entry, BytesIO(b"contents"))
                sidecar.write_text(f"{digest(archive)}  {ARCHIVE}\n")
            bundle()
            self.assertEqual(inspect_package(archive,root), b"contents")
            sidecar.write_text("wrong")
            with self.assertRaises(ValueError):
                inspect_package(archive,root)
            for extra in ((WORKER,), ("../escape",), ("other",)):
                bundle(extra)
                with self.assertRaises(ValueError):
                    inspect_package(archive,root)
            bundle()
            (root/"metal").write_text("other")
            with self.assertRaises(ValueError):
                inspect_package(archive,root)
