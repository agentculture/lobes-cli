"""Judge a decider adapter with the committed ADAPTER_RULES (lobes/decider_adapter.py).

    uv run python scripts/clef_lora/judge.py RUN_DIR [--out report.json] [--scope-requests DIR]

RUN_DIR holds run_eval.sh's outputs: run-<set>__base.jsonl and run-<set>__adapter.jsonl for
every set in REQUIRED_SETS, plus FRESH_SET (A5) once fresh real windows exist; without it, an
adapter that passes A1-A4 is held, not accepted. The verdict comes from the rules; this script only prints it.

--scope-requests DIR (from 2026-12-20, prompt-context re-run): DIR holds the request files
(<set>__base.jsonl, as sent); the threat-window sets are scored only on windows whose request
fires an irc-lens fixed rule (lobes.decider_adapter.scope_to_rule_firing). Without it, every
window counts, as for irc-v1 .. irc-v7 and V1-V3.

--adapter-requests DIR (A3-b, a request change only): DIR holds the changed request files
(<set>__adapter.jsonl); A3 counts only the caller sets whose request file differs byte for byte
from --scope-requests' <set>__base.jsonl. Without it, A3 counts every caller set (an adapter).
With both flags, a window set whose changed requests fire rules on different windows than the base
requests is refused: one scope cannot judge both arms. The report's ``scope_kept`` says how many
questions scoping kept in each window set.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lobes.decider_adapter import (  # noqa: E402
    CALLER_SETS,
    FRESH_SET,
    REQUIRED_SETS,
    WINDOW_SETS,
    judge,
    rule_firing_ids,
    scope_counts,
    scope_to_rule_firing,
    touched_sets,
)
from lobes.decider_calibration import load_run  # noqa: E402


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--out")
    ap.add_argument("--scope-requests")
    ap.add_argument("--adapter-requests")
    a = ap.parse_args(argv)
    d = Path(a.run_dir)
    base, adapter = {}, {}
    for name in (*REQUIRED_SETS, FRESH_SET):
        for arm, into in (("base", base), ("adapter", adapter)):
            path = d / f"run-{name}__{arm}.jsonl"
            if path.exists():
                into[name] = load_run(path)
    if a.adapter_requests and not a.scope_requests:
        raise SystemExit("--adapter-requests needs --scope-requests (the base request files)")
    kept = None
    if a.scope_requests:
        firing = {}
        for name in WINDOW_SETS:
            path = Path(a.scope_requests) / f"{name}__base.jsonl"
            if name in base and not path.exists():
                raise SystemExit(f"missing request file {path}")
            if path.exists():
                firing[name] = rule_firing_ids(_rows(path))
        if a.adapter_requests:
            differ = []
            for name in firing:
                path = Path(a.adapter_requests) / f"{name}__adapter.jsonl"
                if path.exists() and rule_firing_ids(_rows(path)) != firing[name]:
                    differ.append(name)
            if differ:
                raise SystemExit(
                    f"the changed requests fire rules on different windows than the base in {differ}; "
                    "one scope cannot judge both arms"
                )
        before = base
        base = scope_to_rule_firing(base, firing)
        adapter = scope_to_rule_firing(adapter, firing)
        kept = scope_counts(before, base)
        print(
            "scope: rule-firing windows kept "
            + ", ".join(f"{k} {v['kept']}/{v['of']}" for k, v in kept.items())
        )
    a3_sets = None
    if a.adapter_requests:
        b_req = {n: (Path(a.scope_requests) / f"{n}__base.jsonl").read_bytes() for n in CALLER_SETS}
        c_req = {
            n: (Path(a.adapter_requests) / f"{n}__adapter.jsonl").read_bytes() for n in CALLER_SETS
        }
        a3_sets = touched_sets(b_req, c_req)
        print("A3 counts touched caller sets: " + ", ".join(a3_sets))
    report = judge(base, adapter, a3_sets=a3_sets)
    if kept is not None:
        report["scope"] = "irc-lens rule-firing windows"
        report["scope_kept"] = kept
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for name, c in report.get("sets", {}).items():
        print(
            f"{name:17s} base {c['base_right']:3d}/{c['questions']:<3d} adapter {c['adapter_right']:3d}/"
            f"{c['questions']:<3d} fixed {len(c['fixed'])} newly wrong {len(c['newly_wrong'])}"
        )
    for name, c in report.get("checks", {}).items():
        detail = {k: v for k, v in c.items() if k != "passes"}
        state = {True: "pass", False: "FAIL", None: "pending"}[c["passes"]]
        print(f"{name}: {state} {detail}")
    print(f"VERDICT: {report['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
