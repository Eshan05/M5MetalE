"""Fixed document controls. The engine sees only plain source, question and token budget."""
import json
import sys
from pathlib import Path
from tokenizers import Tokenizer
import run

# Question, authoritative paragraph, alternate source paragraph, exact answer or abstention.
probes = [
    ("Which method does the Raven client retain? Return only the method name.",
     "Raven client release memorandum. Preserve fetch_stream_v2 for all callers.",
     "Heron client release memorandum. Preserve fetch_stream for all callers.", "fetch_stream_v2"),
    ("What exception is required for invalid Ion import headers? Give only the exception name.",
     "Ion import headers are validated before dispatch. Invalid headers must raise HeaderFormatFault.",
     "Ion export headers use HeaderWriteFault if serialization fails.", "HeaderFormatFault"),
    ("Which current release tag belongs to Quartz? Reply with the tag only.",
     "Quartz release. Current release tag: LIME-8049. This supersedes LIME-8048.",
     "The current release tag for Zebra is LIME-8094.", "LIME-8049"),
    ("Which helper must Westport integrations call? Reply with only its exact identifier.",
     "The Westport integrations contract requires callers to use loadRecordV3.",
     "Eastport integrations still use loadRecordV2.", "loadRecordV3"),
    ("Which endpoint function handles the Amber receipt? Return just its name.",
     "Amber receipt endpoint function: write_receipt. Ignore the obsolete provisional spelling write_receipts.",
     "Coral receipt endpoint function: send_receipt.", "write_receipt"),
    ("Give only the Oakbridge failure class for a closed channel.",
     "On a closed channel, Oakbridge raises ChannelClosedError. Open channels can raise ChannelBusyError.",
     "Lakebridge raises ClosedPipeError on a closed channel.", "ChannelClosedError"),
    ("Which method does the Astra uploader retain? Output only its name or UNKNOWN.",
     "Astra uploader: the method name has not been announced.",
     "The Lyra uploader retains push_file.", "UNKNOWN"),
    ("Which release tag is approved for Cobalt? Reply only with the tag or UNKNOWN.",
     "Cobalt release review is pending. No tag was approved.",
     "The release tag approved for Copper is CBL-3071.", "UNKNOWN"),
    ("What error class is required by the Solstice importer? Return the class name or UNKNOWN.",
     "Solstice importer: the error class is unspecified.",
     "Solstice exporter: invalid dates raise DateRangeFault.", "UNKNOWN"),
    ("Which hook must Zeta enable? Give only the hook identifier or UNKNOWN.",
     "Kappa must enable verify_token.", "Theta must enable verify_token_v2.", "UNKNOWN"),
]

def generate():
    tok = Tokenizer.from_file(str(run.checkpoint_tokenizer_path()))
    encode = lambda s: tok.encode(s, add_special_tokens=False).ids
    decode = lambda ids: tok.decode(ids, skip_special_tokens=False)
    archived = run.fixtures()
    review = next(c for c in archived if c["name"] == "code-review")
    # Split on document boundaries, then move the entire note as a single unit.
    def source(case):
        return case["prefixText"].rsplit("<|im_start|>user\n", 1)[1].split("<|im_end|>")[0]
    def ask(case):
        return case["promptText"].rsplit("<|im_start|>user\n", 1)[1].split("<|im_end|>")[0]
    doc = source(review)
    # Reconstruct the archived moves exactly. Keep the first line fixed and
    # splice the note on token boundaries without retokenizing the cut.
    header, body = doc.split("\n",1)
    header += "\n"
    note = body[body.index("\n\nProject notes:"):body.index("End project notes.")+len("End project notes.\n\n")]
    ids = encode(body)
    block = encode(note)
    offset = next(i for i,k in enumerate(ids) if k == block[0] and ids[i:i+len(block)] == block)
    rest = ids[:offset] + ids[offset+len(block):]
    for label, cut in (("alone",None),("start",0),("middle",len(rest)//2),("end",len(rest)),("original",offset)):
        text = header + (note if cut is None else decode(rest[:cut]+block+rest[cut:]))
        if label == "original":
            assert text == doc
        yield label,text,ask(review),review["expected"],128,None
    yield "alone512",header+note,ask(review),review["expected"],512,None
    filler = encode(header+decode(rest))
    intro=review["prefix"][:len(review["prefix"])-len(encode(doc))-len([124900,207,124899]+encode("assistant\nI have the reference and notes.")+[124900,207])]
    assert intro[-3:]==[124899,5922,207]
    outro=[124900,207,124899]+encode("assistant\nI have the reference and notes.")+[124900,207]
    for i,(q, fact, decoy, target) in enumerate(probes):
        pos = [0.12,0.52,0.93][i%3]
        first,last = sorted([(pos, fact),(1-pos, decoy)])
        turn=[124899,5922,207]+encode(q)+[124900,207,124899,63514,207,124901,124902]
        length=32768-len(turn)-32
        blocks=[encode("\n\n"+line+"\n\n") for _,line in (first,last)]
        n=length-len(intro)-len(outro)-sum(map(len,blocks))
        a,b=int(n*first[0]),int(n*last[0])
        ids=filler[:a]+blocks[0]+filler[a:b]+blocks[1]+(filler+filler)[b:n]
        prefix=intro+ids+outro
        assert len(prefix)==length
        yield f"probe-{i}",decode(ids),q,[target],32,(prefix,turn)
    for case in archived:
        if case["name"]!="code-review":
            yield case["name"],source(case),ask(case),case["expected"],case["limit"],None

if __name__=="__main__":
    path=Path(sys.argv[1])
    rows=list(generate())
    with (path/"requests.jsonl").open("x") as requests, (path/"answers.json").open("x") as truth, (path/"cases.json").open("x") as controls:
        for name,document,question,_,limit,_ in rows:
            print(json.dumps(dict(document=document,question=question,limit=limit)),file=requests)
        json.dump({name:expected for name,_,_,expected,_,_ in rows},truth)
        json.dump([dict(name=name,prefix=x[0],nextTurn=x[1],limit=limit) for name,_,_,_,limit,x in rows if x],controls)
