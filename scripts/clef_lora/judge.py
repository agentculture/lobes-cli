"""Judge a decider adapter with the committed ADAPTER_RULES (lobes/decider_adapter.py).

    uv run python scripts/clef_lora/judge.py RUN_DIR [--out report.json]

RUN_DIR holds run_eval.sh's outputs: run-<set>__base.jsonl and run-<set>__adapter.jsonl for
every set in REQUIRED_SETS, plus FRESH_SET (A5) once fresh real windows exist; without it, an
adapter that passes A1-A4 is held, not accepted. The verdict comes from the rules; this script only prints it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lobes.decider_adapter import FRESH_SET, REQUIRED_SETS, judge  # noqa: E402
from lobes.decider_calibration import load_run  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    d = Path(a.run_dir)
    base, adapter = {}, {}
    for name in (*REQUIRED_SETS, FRESH_SET):
        for arm, into in (("base", base), ("adapter", adapter)):
            path = d / f"run-{name}__{arm}.jsonl"
            if path.exists():
                into[name] = load_run(path)
    report = judge(base, adapter)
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
