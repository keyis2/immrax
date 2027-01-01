#!/usr/bin/env python3
"""Check complete retained CPU logs against both native pytest collections."""
from collections import Counter
from pathlib import Path
import re
import sys


def collection(path, expected):
    lines = Path(path).read_text().splitlines()
    ids = [m[1] for line in lines if (m := re.search(r"(tests/test_\w+\.py::.+)$", line))]
    if len(ids) != expected or len(set(ids)) != expected:
        sys.exit(f"{path} expected {expected} unique collected tests")
    return set(ids)


def results(path, expected):
    log = Path(path).read_text()
    rows = re.findall(r"^(tests/test_\w+\.py::.+?) +(PASSED|FAILED|SKIPPED)\b", log, re.M)
    actual = dict(rows)
    duration = re.search(r"^Wall time ([0-9.]+) s$", log, re.M)
    if not duration or len(rows) != len(expected) or set(actual) != expected:
        sys.exit(f"{path} incomplete or inconsistent run, found {len(rows)} results")
    print(path, duration[1], "s")
    return actual


def main():
    if len(sys.argv) != 5:
        sys.exit("Usage: compare.py BASE.col RETAINED.col BASE.log RETAINED.log")
    base = collection(sys.argv[1], 376)
    retained = collection(sys.argv[2], 287)
    old, new = (results(path, retained) for path in sys.argv[3:])
    domains = {n for n in retained if n.startswith("tests/test_natural_domains.py::")}
    groups = {"common": retained & base, "moved/renamed": retained - base - domains,
              "new domain cases": domains}
    for label, ids in groups.items():
        print(label, len(ids), Counter((old[n], new[n]) for n in ids))
    for node in sorted(retained):
        if new[node] != "PASSED" or old[node] != "PASSED":
            print(old[node], new[node], node)
    if "FAILED" in new.values():
        sys.exit(1)


if __name__ == "__main__":
    main()
