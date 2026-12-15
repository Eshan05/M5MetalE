"""Reporting helpers for current clients and pinned token references."""
from collections import defaultdict
import json
import math
from pathlib import Path


def rows(name):
    path = Path(__file__).with_name(name + ".jsonl")
    return list(map(json.loads, path.read_bytes().splitlines()))


def percentile(values, p=.95):
    v = sorted(values)
    return v[math.ceil(p * len(v)) - 1]


def pairs(data, key, arm, left, right):
    groups = defaultdict(dict)
    for row in data:
        status = groups[tuple(row[k] for k in key)]
        assert row[arm] not in status
        status[row[arm]] = row
    return [(g[left], g[right]) for g in groups.values()]
