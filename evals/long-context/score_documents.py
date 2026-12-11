"""Strict document scoring. Check requested identifiers independently of evidence hits."""
import json
from pathlib import Path
import re
import sys
import run


def contains(text, word):
    return bool(re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text))


def grade(name, expected, text, cases):
    if name.startswith("probe-"):
        return text.strip() == expected[0]
    if name in cases:
        return run.passes(cases[name], text)
    return (run.passes(cases["code-review"], text)
            and all(contains(text, word) for word in expected)
            and all(symbol in expected for symbol in re.findall(r"\b\w+_\w+\b", text)))


if __name__ == "__main__":
    truth = json.loads(Path(sys.argv[1]).read_text())
    rows = list(map(json.loads, Path(sys.argv[2]).read_text().splitlines()))
    cases = {case['name']:case for case in run.fixtures()}
    if len(rows) != len(truth):
        raise ValueError("Missing or extra replies")
    failed = []
    for (name, expected), row in zip(truth.items(), rows):
        evidence = "\n".join(row["evidence"])
        hits = "n/a" if expected == ["UNKNOWN"] else all(contains(evidence, w) for w in expected)
        passed = grade(name, expected, row["text"], cases)
        print(name, "retrieved", hits, "answered", passed, "attempts", row["attempts"])
        if not passed or hits is False:
            failed.append(name)
    if failed:
        sys.exit("Review failed document cases " + ", ".join(failed))
