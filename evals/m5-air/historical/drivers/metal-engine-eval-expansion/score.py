from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median
from decimal import Decimal, InvalidOperation
import importlib.util
import json
import re

work=Path(__file__).resolve().parent
repo=work.parent/"metal-engine"
spec=importlib.util.spec_from_file_location("archive",repo/"evals/long-context/run.py")
archive=importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)
checkpoint=archive.tokenizer()
cases={c["name"]: c for c in json.loads((work/"cases.json").read_text())}
long_cases={c["name"]: c for c in archive.fixtures()}
engines=("native","ollama")

def load(name):
    path=work/name
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")] if path.exists() else []

def words(value):
    return re.findall(r"[a-z0-9]+",value.lower())

def edits(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        curr=[i]
        for j,y in enumerate(b,1):
            curr.append(min(curr[-1]+1,prev[j]+1,prev[j-1]+(x != y)))
        prev=curr
    return prev[-1]

def grade(case,text):
    method=case["score"]
    expected=case["expect"]
    answer=text.strip()
    if method=="wer":
        ref=words(expected)
        hyp=words(answer)
        changes=edits(ref,hyp)
        return {"ok":changes==0,"wordEdits":changes,"refWords":len(ref)}
    if method=="abstain":
        normalized=" ".join(words(answer))
        return {"ok":normalized in {"","no speech","no speech detected","silence"}}
    if method=="number":
        try:
            if not re.fullmatch(r"[+-]?\s*\$?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d{1,2})?",answer):
                return {"ok":False}
            return {"ok":Decimal(re.sub(r"[\s$,]","",answer))==Decimal(expected)}
        except InvalidOperation:
            return {"ok":False}
    if method=="chartqa":
        def number(candidate):
            candidate=candidate.strip().removesuffix("%").strip()
            if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)",candidate):
                return None
            return Decimal(candidate)
        reference=number(expected)
        found=number(answer)
        if reference is not None and found is not None:
            exact=reference==found
            within=abs(reference-found)<=abs(reference)*Decimal("0.05")
            return {"ok":exact,"within5Percent":within}
        exact=answer.rstrip(".").casefold()==expected.casefold()
        return {"ok":exact,"within5Percent":exact}
    if method=="days":
        return {"ok":re.sub(r"\s+","",answer).casefold()==re.sub(r"\s+","",expected).casefold()}
    if method=="json":
        try:
            value=json.loads(answer)
        except ValueError:
            return {"ok":False}
        return {"ok":isinstance(value,dict) and type(value.get("retry")) is bool and value==json.loads(expected)}
    return {"ok":answer.strip("`'\"").casefold()==expected.casefold()}

def collect(prefix, catalog, archive_mode=False):
    result=defaultdict(list)
    for engine in engines:
        for row in load(f"{prefix}-{engine}.jsonl"):
            item=catalog[row["name"]]
            if row.get("status")=="error":
                outcome={"ok":False,"answer":row["error"]}
            else:
                text=row.get("text")
                if text is None:
                    text=archive.decode(row.get("generated",[]),checkpoint)
                grades={"ok":archive.passes(item,text)} if archive_mode else grade(item,text)
                outcome={"answer":text,**grades}
            result[row["name"],engine].append({**row,**outcome, "engine":engine})
    return result

media=collect("media",cases)
long_scores=collect("long",long_cases,archive_mode=True)
for filename,results in (("media-graded.jsonl",media),("long-graded.jsonl",long_scores)):
    (work/filename).write_text("".join(json.dumps(row)+"\n" for rows in results.values() for row in rows))

def verdict(result,name,engine):
    rows=result[name,engine]
    if not rows: return "pending"
    count=sum(r["ok"] for r in rows)
    return f"{count}/{len(rows)}"

def full(result,name,engine):
    return bool(result[name,engine]) and all(r["ok"] for r in result[name,engine])

def stats(result,name,engine,key):
    a=[r[key] for r in result[name,engine] if r.get(key) is not None]
    return median(a) if a else None

def fmt(val,decimals=0):
    return "—" if val is None else f"{val:.{decimals}f}"

def fmtpeak(val):
    return "—" if val is None else f"{val/1000:.2f}"

classifications=[
    ("Image reasoning and OCR",list(c["name"] for c in cases.values() if c["mode"]=="image" and c["score"]!="chartqa"),media),
    ("Public ChartQA sample",list(c["name"] for c in cases.values() if c["score"]=="chartqa"),media),
    ("Spoken question plus image",list(c["name"] for c in cases.values() if c["mode"]=="mixed"),media),
    ("Text retrieval and format",list(c["name"] for c in cases.values() if c["mode"]=="text"),media),
    ("Non-speech abstention",list(c["name"] for c in cases.values() if c["score"]=="abstain"),media),
    ("Long-context archive answers",list(long_cases),long_scores),
]

report=[
    "# Additional LFM3 Omni evaluation on MacBook Air M5",
    "",
    "No engine changes. Twenty new synthetic media and text cases, six human-authored ChartQA examples, plus seven archived long-context cases (six with a 32K budget and one with a 16K budget). The media runs use the same installed checkpoint in both engines, identical media bytes and greedy generation. The native engine uses the default BF16 head and FP32 persistent KV for the media tests. The 32K archive uses the native NVFP4 head and INT8 persistent KV; Ollama uses its configured defaults in both suites. First-token timing starts with in-memory compressed bytes for native (including decode) and includes local HTTP in Ollama. Audio tests exercise the built-in exact-silence policy in native. Peak memory is the native process or Ollama runner high-water mark.",
    "",
    "## Quality by category",
    "",
    "A case passes when every measured attempt meets the prewritten expected answer. Short audio transcription uses aggregate word error rate. Non-speech tests require empty output or explicit abstention.",
    "",
    "| Category | Native | Ollama | Cases |",
    "|---|---:|---:|---:|",
]
for label,names,data in classifications:
    counts=[sum(full(data,k,a) for k in names) for a in engines]
    attempted=[sum(bool(data[k,a]) for k in names) for a in engines]
    report.append(f"| {label} | {counts[0]}/{attempted[0]} | {counts[1]}/{attempted[1]} | {len(names)} |")

public=[k for k,c in cases.items() if c["score"]=="chartqa"]
for engine in engines:
    rows=[r for k in public for r in media[k,engine]]
    if rows:
        report.append(f"\n{engine} ChartQA sample within 5% on numerical answers, or exact on text answers: {sum(r.get('within5Percent',False) for r in rows)}/{len(rows)}.")
report += ["","The six public examples use fixed positions in the [human-authored test split](https://github.com/vis-nlp/ChartQA). This is a small check with its own one-line answer prompt. It does not estimate the full benchmark score."]

report += ["","## Speech transcripts","","| Case | Native edits / words | Ollama edits / words |","|---|---:|---:|"]
for n,c in cases.items():
    if c["score"]!="wer": continue
    cells=[]
    for engine in engines:
        rows=media[n,engine]
        cells.append(f"{sum(r.get('wordEdits',0) for r in rows)}/{sum(r.get('refWords',0) for r in rows)}" if rows else "—")
    report.append(f"| {n} | {cells[0]} | {cells[1]} |")
for engine in engines:
    rows=[r for n,c in cases.items() if c["score"]=="wer" for r in media[n,engine] if "wordEdits" in r]
    changes=sum(r["wordEdits"] for r in rows)
    total=sum(r["refWords"] for r in rows)
    if total:
        report.append(f"\n{engine} total {changes}/{total} word edits ({100*changes/total:.1f}%). This totals all measured repeats.")

report += ["","## Repeated performance cases","",
           "Times are warm medians of three runs per engine. A different input token count is shown instead of treating tokenization as an isolated performance comparison.",
           "", "| Case | Native / Ollama prompt tokens | Native / Ollama first token ms | Native / Ollama completion ms | Native / Ollama peak GB |",
           "|---|---:|---:|---:|---:|"]
def pair(data,name,keys,formatters):
    output=[]
    for key, formatter in zip(keys,formatters):
        values=[formatter(stats(data,name,e,key[e] if isinstance(key,dict) else key)) for e in engines]
        output.append(" / ".join(values))
    return " | ".join(output)

for n,c in cases.items():
    if c["repeats"]<=1: continue
    p=pair(media,n,[{"native":"input","ollama":"promptTokens"},"ttft","completion","peakMB"],[fmt,fmt,fmt,fmtpeak])
    report.append(f"| {n} | {p} |")

cache_events=[]
debug=work/"long-ollama.log"
if debug.exists():
    cache_events=[tuple(map(int,match.groups())) for match in re.finditer(
        r'msg="cache (?:hit|miss)" total=(\d+) matched=(\d+) cached=(\d+) left=(\d+)',debug.read_text())]
cache={}
for i,(name,fixture) in enumerate(long_cases.items()):
    pair_events=cache_events[1+i*2:3+i*2]
    if len(pair_events)==2:
        prefix_event, follow_event=pair_events
        prefix_tokens=len(fixture["prefix"])
        follow_tokens=prefix_tokens+len(fixture["nextTurn"])
        assert prefix_event[0]==prefix_tokens and follow_event[0]==follow_tokens,name
        cache[name]={"prefixCached":prefix_event[2],"followupCached":follow_event[2],"followupPrompt":follow_tokens}
(work/"long-cache.json").write_text(json.dumps(cache,indent=2)+"\n")

report += ["","## 16K and 32K archive details","",
           "Two replays from the same prepared prefix per native case and one Ollama request per case. Prefix times can include reuse from earlier prompts in the Ollama runner; see its two cache counts. One measured follow-up missed the cache and is kept as an observed miss. Decode speed is shown for the three workloads configured to generate 128 tokens.",
           "", "| Case | Native pass | Ollama pass | Native / Ollama prefix s | Native / Ollama follow-up first token ms | Ollama cached tokens, prefix / follow-up | Native / Ollama decode tok/s | Native / Ollama peak GB |",
           "|---|---|---|---:|---:|---:|---:|---:|"]
for n,c in long_cases.items():
    reused=cache.get(n,{})
    cells=[
        pair(long_scores,n,["prefixMS","ttftMS"],[lambda x: fmt(None if x is None else x/1000,2),fmt]),
        f"{reused['prefixCached']} / {reused['followupCached']}" if reused else "—",
        pair(long_scores,n,["decodeRate"],[lambda x: fmt(x,1)]) if c["limit"]>=96 else "—",
        pair(long_scores,n,["peakMB"],[fmtpeak]),
    ]
    report.append(f"| {n} | {verdict(long_scores,n,'native')} | {verdict(long_scores,n,'ollama')} | {' | '.join(cells)} |")

report += ["", "Both engines returned an unsupported routing code in the missing-evidence case and selected a superseded decision in the revision case. The JSON-only mid-window case had a 16K budget and failed on both engines. The first Ollama follow-up reprefilled the entire prompt after a cache miss; the remaining completed follow-ups reused their prepared prefixes.", ""]
report += ["","## Sample answers and individual checks","",
           "| Case | Expected | Native | Ollama | Native pass | Ollama pass |",
           "|---|---|---|---|---|---|"]
def cell(s):
    return str(s).strip().replace("|","&#124;").replace("\n"," ").replace("<","&lt;")[:240] or "∅"
for n,c in cases.items():
    examples=[cell(media[n,e][0]["answer"]) if media[n,e] else "pending" for e in engines]
    report.append(f"| {n} | {cell(c['expect'])} | {' | '.join(examples)} | {verdict(media,n,'native')} | {verdict(media,n,'ollama')} |")
diagnostics=load("previous-engine-replay.jsonl")
if diagnostics:
    report += ["", "## Replay on the saved pre-optimization engine", "",
               "For strict image and text cases that Ollama passed and the current engine missed, the saved prior engine ran the same input once. This is a targeted regression check."]
    for row in diagnostics:
        report.append(f"- {row['name']} returned `{row.get('answer','—')}` on the saved prior engine, `{row.get('currentAnswer','—')}` on the current engine, and `{row.get('ollamaAnswer','—')}` in Ollama.")
report += ["","Raw and graded JSONL, exact prompts, fixture generators, and byte hashes are in this directory. Native and Ollama trials ran serially on AC instead of competing for the same GPU."]
(work/"results.md").write_text("\n".join(report)+"\n")

performance=[("invoice-highlight","Highlighted serial"),("chart-series-order","Chart comparison"),
             ("mixed-amount","Spoken question + image"),("asr-negation","Speech transcription"),
             ("text-revision","2.6K-token retrieval")]
times=[stats(media,n,e,"ttft") for n,_ in performance for e in engines]
scale=max([x for x in times if x is not None] or [1])*1.06
sections=[]
for name,label in performance:
    bars=[]
    for eng,display in (("native","Custom"),("ollama","Ollama")):
        value=stats(media,name,eng,"ttft")
        if value is None: continue
        bars.append(f'<div class="item"><span>{display}</span><span class="track"><i class="{eng}" style="width:{value/scale*100:.2f}%"></i></span><span>{value:.0f} ms</span></div>')
    if len(bars)==2:
        sections.append(f"<section><h3>{escape(label)}</h3>{''.join(bars)}</section>")
(work/"latency.html").write_text("""<!doctype html><html lang="en"><head><meta charset="utf-8"><style>
body{margin:0;color:var(--foreground);font:14px var(--font-sans)}h2{font-size:16px;margin:4px 0 9px}h3{font-size:13px;margin:0 0 3px}
section{margin:0 0 10px}p{font-size:12px;color:var(--muted-foreground);margin:6px 0}.item{display:grid;grid-template-columns:56px minmax(0,1fr) 75px;gap:7px;align-items:center;font-size:12px;line-height:1.5;font-variant-numeric:tabular-nums}.track{height:7px;background:var(--secondary);border-radius:4px}.track i{display:block;height:7px;border-radius:4px}.native{background:var(--chart-1)}.ollama{background:var(--chart-3)}
</style></head><body><h2>Time to first token across the new workloads</h2>"""+"".join(sections)+
"""<p>M5 Air warm medians, three measurements per engine. Ollama includes localhost HTTP.</p></body></html>""")
