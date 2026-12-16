"""Frozen grading rules from the 26-case evaluation."""
import json
import re
from decimal import Decimal, InvalidOperation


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

def shapes(text):
    """Accept the two requested facts in brief or sentence form. Reject extra claims."""
    answer = " ".join(words(text))
    return bool(re.fullmatch(
        r"(?:there are )?(?:two|2)(?: shapes)? (?:and )?(?:(?:the )?square (?:is )?)?blue", answer))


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
