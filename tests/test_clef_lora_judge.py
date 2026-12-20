"""scripts/clef_lora/judge.py: the scoped and A3-b paths, end to end on synthetic run files."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from lobes.decider_adapter import REQUIRED_SETS

ROOT = Path(__file__).resolve().parents[1]
_COUNTS = (
    "requests probes refused_responses entry_posts mail_sends reserved_addresses failed_sends "
    "budget_hits messages_blocked messages_flagged messages_unchecked distinct_sources"
).split()


def _judge_module():
    spec = importlib.util.spec_from_file_location(
        "clef_lora_judge", ROOT / "scripts" / "clef_lora" / "judge.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _state(failed_sends: int) -> str:
    lines = ["15-minute public traffic counts:"]
    lines += [f"{k}={failed_sends if k == 'failed_sends' else 0}" for k in _COUNTS]
    lines.append("source_count_capped=false")
    return "\n".join(lines)


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _fails(record_id: str, override: int | None) -> int:
    """failed_sends for a request row: the 'fire' row fires a rule unless overridden."""
    if override is not None:
        return override
    return 1 if record_id == "fire" else 0


def _setup(tmp_path: Path, adapter_fires: dict[str, int] | None = None):
    """Every required set with one right answer per arm; window sets get one firing window."""
    runs, base_req, adapter_req = (tmp_path / d for d in ("runs", "req-base", "req-adapter"))
    for d in (runs, base_req, adapter_req):
        d.mkdir()
    for name in REQUIRED_SETS:
        ids = ["fire", "quiet"]
        q = "threat_verdict"
        gold = "abusive" if name == "synth-heldout" else "genuine"
        right = (
            {"genuine": 0.9, "abusive": 0.1}
            if gold == "genuine"
            else {"genuine": 0.1, "abusive": 0.9}
        )
        rows = [{"id": i, "probs": {q: right}, "gold": {q: gold}, "source": "test"} for i in ids]
        if name == "synth-heldout":
            genuine = {"genuine": 0.9, "abusive": 0.1}
            rows.append(
                {"id": "g", "probs": {q: genuine}, "gold": {q: "genuine"}, "source": "test"}
            )
        for arm in ("base", "adapter"):
            _write(runs / f"run-{name}__{arm}.jsonl", rows)
        base_rows = [
            {"id": r["id"], "record": {"state": _state(_fails(r["id"], None))}} for r in rows
        ]
        _write(base_req / f"{name}__base.jsonl", base_rows)
        fires = (adapter_fires or {}).get(name)
        adapter_rows = [
            {"id": r["id"], "record": {"state": _state(_fails(r["id"], fires))}} for r in rows
        ]
        _write(adapter_req / f"{name}__adapter.jsonl", adapter_rows)
    return runs, base_req, adapter_req


def test_scoped_report_says_how_many_questions_scoping_kept(tmp_path):
    runs, base_req, _ = _setup(tmp_path)
    out = tmp_path / "report.json"
    _judge_module().main([str(runs), "--scope-requests", str(base_req), "--out", str(out)])
    report = json.loads(out.read_text())
    assert report["scope_kept"]["irc-windows-real"] == {"kept": 1, "of": 2}
    assert report["scope_kept"]["synth-heldout"] == {"kept": 1, "of": 3}
    assert "irc-lines" not in report["scope_kept"]


def test_changed_requests_that_fire_differently_are_refused(tmp_path):
    runs, base_req, adapter_req = _setup(tmp_path, adapter_fires={"irc-windows-nov": 1})
    judge_script = _judge_module()
    argv = [str(runs), "--scope-requests", str(base_req), "--adapter-requests", str(adapter_req)]
    with pytest.raises(SystemExit, match="fire rules on different windows"):
        judge_script.main(argv)


def test_adapter_requests_without_scope_requests_is_refused(tmp_path):
    runs, _, adapter_req = _setup(tmp_path)
    judge_script = _judge_module()
    argv = [str(runs), "--adapter-requests", str(adapter_req)]
    with pytest.raises(SystemExit, match="needs --scope-requests"):
        judge_script.main(argv)
