"""A/B report beside compare.py: Brier, ECE, mean |dp|, paired latency by input length.

    python3 ab_report.py REFERENCE.jsonl RUN.jsonl [RUN.jsonl ...]

Used for the 2026-12-18 BF16 vs NVFP4 A/B
(docs/evidence/2026-12-18-ab-nemotron-decision-8b-nvfp4-orin.txt). Latency is
paired: each record's run latency over the same record's reference latency,
bucketed by input tokens (<=1024, 1025-4096, >4096). Stdlib only.
"""

import json
import statistics
import sys


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path)) if "error" not in r}


def brier(probs, gold):
    return sum((p - (1.0 if o == gold else 0.0)) ** 2 for o, p in probs.items())


def ece(pairs, bins=10):
    buckets = [[] for _ in range(bins)]
    for conf, hit in pairs:
        buckets[min(int(conf * bins), bins - 1)].append((conf, hit))
    n = len(pairs)
    return sum(
        len(b) / n * abs(statistics.mean(c for c, _ in b) - statistics.mean(h for _, h in b))
        for b in buckets
        if b
    )


def stats(run, ref=None):
    br, pairs, dps = [], [], []
    for rid, row in run.items():
        for q, probs in row["probs"].items():
            gold = row["gold"].get(q)
            if gold is None:
                continue
            br.append(brier(probs, gold))
            top = max(probs, key=probs.get)
            pairs.append((probs[top], top == gold))
            if ref and rid in ref and q in ref[rid]["probs"]:
                rp = ref[rid]["probs"][q]
                dps.append(statistics.mean(abs(probs[o] - rp.get(o, 0.0)) for o in probs))
    out = {"brier": round(statistics.mean(br), 4), "ece": round(ece(pairs), 4)}
    if dps:
        out["mean_abs_prob_diff_vs_ref"] = round(statistics.mean(dps), 4)
    return out


def paired_latency(run, ref):
    buckets = {"<=1024": [], "1025-4096": [], ">4096": []}
    for rid, row in run.items():
        if rid not in ref:
            continue
        t = row["input_tokens"]
        key = "<=1024" if t <= 1024 else "1025-4096" if t <= 4096 else ">4096"
        buckets[key].append((ref[rid]["latency_ms"], row["latency_ms"]))
    return {
        k: {
            "records": len(v),
            "ref_median_ms": round(statistics.median(a for a, _ in v), 1),
            "run_median_ms": round(statistics.median(b for _, b in v), 1),
            "median_ratio_run_over_ref": round(statistics.median(b / a for a, b in v), 3),
        }
        for k, v in buckets.items()
        if v
    }


if __name__ == "__main__":
    ref = load(sys.argv[1])
    report = {sys.argv[1]: stats(ref)}
    for path in sys.argv[2:]:
        run = load(path)
        report[path] = {**stats(run, ref), "latency": paired_latency(run, ref)}
    print(json.dumps(report, indent=1))
