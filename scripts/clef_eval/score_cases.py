"""Score caller-case runs (irc-lens lines/windows, /assess session) A vs B: top-1 vs gold.

Usage: python3 score_cases.py A.jsonl B.jsonl   (same set, same ids)
"""

import collections
import json
import sys


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path))}


def top(probs):
    return max(probs, key=probs.get)


a, b = load(sys.argv[1]), load(sys.argv[2])
errors = {k: sum("error" in r for r in run.values()) for k, run in (("A", a), ("B", b))}
by_src = collections.defaultdict(lambda: [0, 0, 0])  # questions, A right, B right
agree = total = 0
picks = {"A": collections.Counter(), "B": collections.Counter()}
flips = []
for rid in a:
    ra, rb = a[rid], b.get(rid)
    if rb is None or "error" in ra or "error" in rb:
        continue
    for q, pa in ra["probs"].items():
        pb = rb["probs"][q]
        ta, tb = top(pa), top(pb)
        picks["A"][ta] += 1
        picks["B"][tb] += 1
        total += 1
        agree += ta == tb
        gold = ra["gold"].get(q)
        if gold is not None:
            s = by_src[ra["source"]]
            s[0] += 1
            s[1] += ta == gold
            s[2] += tb == gold
        if ta != tb:
            flips.append((rid, ra["source"], q, gold, ta, round(pa[ta], 3), tb, round(pb[tb], 3)))

scored = [sum(v[i] for v in by_src.values()) for i in range(3)]
print(f"errors A={errors['A']} B={errors['B']}")
print(f"scored {scored[0]}: A {scored[1]}/{scored[0]}  B {scored[2]}/{scored[0]}")
print(f"top-1 agreement {agree}/{total}")
for src, (n, ra_, rb_) in sorted(by_src.items()):
    print(f"  {src:32s} {n:3d}  A {ra_:3d}  B {rb_:3d}")
print("picks A", dict(picks["A"]))
print("picks B", dict(picks["B"]))
for f in flips:
    print("  flip", *f)
