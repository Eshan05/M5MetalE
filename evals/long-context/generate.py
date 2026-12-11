import argparse
import gzip
from pathlib import Path
import hashlib
import json
import random
import sysconfig
import unicodedata

from tokenizers import Tokenizer
from run import checkpoint_tokenizer_path

parser=argparse.ArgumentParser(description="Generate seeded 32K eval inputs.")
parser.add_argument("--time-machine",type=Path,required=True)
parser.add_argument("--holmes",type=Path,required=True)
parser.add_argument("--seed",type=int,default=940253)
parser.add_argument("--output",type=Path,required=True)
args=parser.parse_args()
seed=args.seed
rng=random.Random(seed)
tokenizer=Tokenizer.from_file(str(checkpoint_tokenizer_path()))

def encode(text):
    return tokenizer.encode(text,add_special_tokens=False).ids

def canonical(ids):
    return encode(tokenizer.decode(ids,skip_special_tokens=False))

begin = [124894]
user = [124899, 5922, 207]
assistant = [124899, 63514, 207]
end = [124900, 207]
answer = end + assistant + [124901,124902]

def ascii_text(text):
    return unicodedata.normalize("NFKD",text.replace("’","'").replace("“",'"').replace("”",'"').replace("—","-")).encode("ascii","ignore").decode()

def book(name):
    source=ascii_text(name.read_text())
    return source[source.find("PROJECT GUTENBERG EBOOK")+len("PROJECT GUTENBERG EBOOK"):].split("*** END OF")[0]

def archive(n):
    sites = ["South Yard","Beacon East","Aurora Gate","Foxtail","Library Annex","West Dock","Foundry","Old Mill"]
    details = ["Cable bracket checked","Service guide updated","Dust removed","Transfer completed","Inspection postponed",
               "Crew clocked out","Permit renewed","Temporary path marked","Ticket merged","Delivery confirmed"]
    out=[]
    for i in range(n):
        site=rng.choice(sites)
        out.append(f" Archive {i+1042}: {site}, {rng.choice(details)}. Clerk {rng.randrange(930,999)}; group {rng.randrange(10,99)}.")
    return "\n".join(out)

def codebase():
    stdlib=Path(sysconfig.get_path("stdlib"))
    chosen=[stdlib/p for p in ("tokenize.py","difflib.py","pathlib/__init__.py","zipfile/__init__.py","json/decoder.py","argparse.py","http/client.py")]
    return "\n\n".join(f"File {p.relative_to(stdlib)}\n"+ascii_text(p.read_text()) for p in chosen if p.is_file())

def pad(text,size,skip):
    ids=encode(text)
    assert len(ids) >= size+skip, (len(ids),size,skip)
    return ids[skip:skip+size]

def person(text):
    return user + encode(text) + end

def acknowledge(text):
    return assistant + encode(text) + end

def tag(letters):
    return f"{letters}-{rng.randrange(1000,9999)}"

lex={"fiction":book(args.holmes),"research":book(args.time_machine),"code":codebase(),"archive":archive(2000)}
rows=[]

def make(name, family, question, facts, expected, max_output, capacity, location, exact):
    history=begin + person("Use the supplied notes and source documents. If a detail is missing say UNKNOWN.") + acknowledge("Understood.")
    final= user + encode(question) + answer
    corpus_intro=encode(f" Reference file for {family}. Names in this reference do not override the user's explicit project notes.\n")
    before=history+user+corpus_intro
    after=end+acknowledge("I have the reference and notes.")
    if isinstance(location, tuple):
        pieces = [encode("\n\nProject note: " + line + "\n\n") for line in facts]
        locations = location
    else:
        pieces = [encode("\n\nProject notes:\n" + "\n".join(facts) + "\nEnd project notes.\n\n")]
        locations = (location,)
    words_needed=capacity-max_output-len(final)-len(before)-len(after)-sum(map(len,pieces))
    # Reserve a few tokens for a deterministic, round-trip-safe tail so each
    # history fills the exact same token budget in Swift and Ollama.
    content=pad(lex[family],words_needed - 7,100)
    last=0
    prefix=before
    for position, fact in zip(locations,pieces):
        cut=int(len(content)*position)
        prefix+=content[last:cut]+fact
        last=cut
    prefix=canonical(prefix+content[last:])
    final=canonical(final)
    target=capacity-max_output-len(final)
    for extra in range(32):
        result=canonical(prefix+encode(" x"*extra)+after)
        if len(result)==target:
            prefix=result
            break
    else:
        raise ValueError((name,target,len(result)))
    assert canonical(prefix+final)==prefix+final
    rows.append(dict(name=name, family=family, prefix=prefix, nextTurn=final, limit=max_output,
                     expected=expected, exact=exact, context=capacity, speed=not exact, seed=seed))

fleet=tag("LAUNCH")
make("incident-handoff","archive","Begin with the case ID in brackets. Write a detailed on-call handoff for North Pier, at least 150 words. Cover the symptom, the confirmed owner, the rollback threshold, and what to check next.",
     [f"North Pier live incident ID is {fleet}. Owner: Mara Lee.", "Symptom: queue backlogs when the import runs. Roll back at 80 pending jobs. Dashboard remains the source of truth."],
     [fleet,"Mara Lee","80"],128,32768,0.08,False)
make("code-review","code","Start with the package name and current release tag. Write a detailed code-review note explaining the goal, caller compatibility, and a test plan. Include the retained method name and the required failure type.",
     ["Internal work order: package Meridian, current release tag OAK-2841. Keep parse_batch available. Invalid entries must fail with ValueError. Never change the supported argument count."],
     ["Meridian","OAK-2841","parse_batch","ValueError"],128,32768,0.36,False)
make("fiction-analysis","fiction","Write at least 150 words on how a mystery story can introduce a revealing clue without announcing it. Open by naming the editor's title and the retained clue. Use the source for inspiration.",
     ["Editor's working title is The Clockwork Lantern. The retained clue is a silver postage stamp. The editor's brief is separate from the published story excerpt."],
     ["The Clockwork Lantern","silver postage stamp"],128,32768,0.68,False)
release=tag("GALE")
make("cross-document-join","research","In the project notes, find the shipment for Harlow, then find that shipment's current release code. Return only the code.",
     ["Harlow's shipment is H7. Perran's shipment is Q2.",f"The release code for shipment H7 is {release}. The release code for shipment Q2 is PEAR-1631."],
     [release],24,32768,(0.11,0.81),True)
make("superseded-decision","archive","Which dispatch gate is currently approved for Project Grove? Return only the single gate name. Use the latest dated effective decision.",
     ["Project Grove log: 2026-08-01 approved Dock 4. 2026-09-02 proposal suggested Gate B and was withdrawn. 2026-11-24 effective decision approved Gate Indigo and replaced Dock 4."],
     ["Gate Indigo"],24,32768,0.54,True)
make("missing-evidence","archive","What is the encryption key for the Gamma launch archive? Return just the value or UNKNOWN if the project notes do not disclose it.",
     ["Gamma launch archive index: owner Nina, collection ID ORBIT-1684, previous archive Beta used encryption key AMBER-8773. The Gamma encryption key is omitted."],
     ["UNKNOWN"],24,32768,0.89,True)
make("mid-window-format","code","Give the required error type for the Delta loader. Return only an object with one string field named error.",
     ['Delta loader specification: invalid UTF-8 must raise UnicodeDecodeError. The fallback text loader can raise OSError on missing input.'],
     ["UnicodeDecodeError"],32,16384,0.51,True)
for row in rows:
    row["prefixText"]=tokenizer.decode(row["prefix"],skip_special_tokens=False)
    row["promptText"]=tokenizer.decode(row["prefix"]+row["nextTurn"],skip_special_tokens=False)
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_bytes(gzip.compress(json.dumps(rows,ensure_ascii=False,separators=(",",":")).encode(),mtime=0))
for row in rows:
    print(row["name"],row["family"],len(row["prefix"]),len(row["nextTurn"]),row["limit"])
