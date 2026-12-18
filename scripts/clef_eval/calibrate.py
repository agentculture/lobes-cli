"""Fit and judge decider calibration from labelled runs (step 2 of the Decision-8B plan).

    uv run python scripts/clef_eval/calibrate.py \\
        --fit nvfp4-gw-calibration.jsonl --eval nvfp4-gw-probe.jsonl \\
        --case irc-windows=nvfp4-gw-irc-windows.jsonl --case irc-lines=nvfp4-gw-irc-lines.jsonl \\
        --out calibration-report.json

``--fit`` and ``--eval`` are run_probe.py outputs on DISJOINT labelled sets (the
calibration set and the probe set from scripts/clef_sets). ``--case`` files are
caller case runs (irc-lens); they are scored, never fitted on. The verdicts come
from ``lobes.decider_calibration.RULES``; this script only prints them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lobes.decider_calibration import decide, load_run  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fit", required=True, help="run to fit temperatures on")
    ap.add_argument("--eval", required=True, help="disjoint run to judge them on")
    ap.add_argument("--case", action="append", default=[], help="NAME=run.jsonl caller case set")
    ap.add_argument("--out", help="write the full JSON report here")
    a = ap.parse_args(argv)

    cases = {}
    for spec in a.case:
        name, _, path = spec.partition("=")
        cases[name] = load_run(path)
    report = decide(load_run(a.fit), load_run(a.eval), cases)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

    g = report["global"]
    print(f"fit {report['fit_questions']} questions, eval {report['eval_questions']}")
    print(f"R1 global: fitted t={g['fitted_temperature']} -> {g['verdict']}")
    print(f"   eval uncalibrated {g['eval_uncalibrated']}")
    print(f"   eval calibrated   {g['eval_calibrated']}")
    for dom, d in report["domains"].items():
        own = d.get("eval_own", {}).get("nll", "-")
        dflt = d.get("eval_default", {}).get("nll", "-")
        print(
            f"R2 {dom:16s} fit {d['fit_questions']:3d} eval {d['eval_questions']:3d} "
            f"t_fit={d.get('fitted_temperature', '-')!s:7s}{'*' if d.get('fit_at_bound') else ' '} "
            f"nll default {dflt} own {own} "
            f"-> {d['verdict']} (t={d['adopted_temperature']})"
        )
    print("   (* = fit pinned to the search range: degenerate, judged on eval anyway)")
    print(f"   eval with every adopted temperature {report['eval_adopted']}")
    ab = report["abstention"]
    verdict = "adopt" if ab["adopted"] else "do not adopt"
    print(f"R3 abstain below {ab['threshold']}: eval {ab['eval']} -> {verdict}")
    for name, c in report["cases"].items():
        print(
            f"R4 {name}: {c['wrong']} wrong of {c['questions']}, "
            f"{c['wrong_abstained']} abstained, {c['right_abstained']} right answers withheld "
            f"-> {c['verdict']}"
        )
    live = report["live"]
    for name, c in live["temperature_by_case"].items():
        b, a = c["as_served"], c["with_temperature"]
        print(
            f"G1 {name}: ECE {b['ece']} -> {a['ece']}, Brier {b['brier']} -> {a['brier']}, "
            f"NLL {b['nll']} -> {a['nll']} -> {'pass' if c['passes'] else 'fail'}"
        )
    for name, c in live["threshold_by_case"].items():
        print(
            f"G2 {name}: withholds {c['right_withheld_share']:.0%} of right answers -> "
            f"{'pass' if c['passes'] else 'fail'}"
        )
    print(f"LIVE: {live['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
