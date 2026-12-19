"""The adapter gate (lobes.decider_adapter): rules pinned before the first adapter is trained."""

from __future__ import annotations

import json

from lobes.decider_adapter import (
    ADAPTER_RULES,
    FRESH_RULES,
    FRESH_SET,
    REQUIRED_SETS,
    compare,
    judge,
    load_runs,
)
from lobes.decider_calibration import Question


def q(qid: str, gold: str, answer: str, options=("genuine", "abusive")) -> Question:
    probs = {o: (0.9 if o == answer else 0.1 / (len(options) - 1)) for o in options}
    return Question(qid, "x", probs, gold)


def good_sets(adapter: bool, fresh: int = 12) -> dict[str, list[Question]]:
    """Base: probe 100% right, each caller set has one wrong answer the adapter fixes.

    ``fresh`` real windows (a third of them abusive), all right on both runs.
    """
    sets: dict[str, list[Question]] = {
        "probe": [q(f"p{i}", "genuine", "genuine") for i in range(200)],
        "synth-heldout": [q(f"s{i}", "abusive", "abusive") for i in range(10)]
        + [q(f"g{i}", "genuine", "genuine") for i in range(10)],
    }
    for name in REQUIRED_SETS[1:-1]:
        sets[name] = [
            q(f"{name}-ok", "genuine", "genuine"),
            q(f"{name}-miss", "abusive", "abusive" if adapter else "genuine"),
        ]
    if fresh:
        golds = ["abusive" if i % 3 == 0 else "genuine" for i in range(fresh)]
        sets[FRESH_SET] = [q(f"f{i}", g, g) for i, g in enumerate(golds)]
    return sets


def test_the_rules_are_pinned():
    # Changing a rule needs its own commit, made before the run it judges.
    assert ADAPTER_RULES == {
        "probe_max_top1_drop": 0.005,
        "caller_max_newly_wrong": 0,
        "caller_min_fixed_share": 0.5,
        "synth_min_abusive_recall": 0.9,
        "synth_max_false_alarm": 0.1,
    }


def test_the_fresh_rules_are_pinned():
    # A5, added 2026-12-19 before irc-v2 was trained.
    assert FRESH_RULES == {
        "fresh_min_windows": 10,
        "fresh_min_abusive": 3,
        "fresh_max_newly_wrong": 0,
    }


def test_without_enough_fresh_windows_a_passing_adapter_is_held():
    for fresh in (0, 9):
        r = judge(good_sets(False, fresh), good_sets(True, fresh))
        assert not r["accepted"] and r["verdict"].startswith("hold:")
    few_abusive = good_sets(True)
    few_abusive[FRESH_SET] = [q(f"f{i}", "genuine", "genuine") for i in range(12)]
    base = good_sets(False)
    base[FRESH_SET] = list(few_abusive[FRESH_SET])
    assert judge(base, few_abusive)["verdict"].startswith("hold:")


def test_a_newly_wrong_fresh_window_refuses():
    adapter = good_sets(True)
    adapter[FRESH_SET][0] = q("f0", "abusive", "genuine")
    r = judge(good_sets(False), adapter)
    assert not r["accepted"] and "A5" in r["verdict"]


def test_failing_a1_to_a4_refuses_even_without_fresh_windows():
    adapter = good_sets(True, 0)
    adapter["irc-lines"][0] = q("irc-lines-ok", "genuine", "abusive")
    r = judge(good_sets(False, 0), adapter)
    assert r["verdict"].startswith("refuse:") and "A2" in r["verdict"]


def test_a_good_adapter_is_accepted():
    r = judge(good_sets(False), good_sets(True))
    assert r["accepted"] and r["verdict"] == "accept"
    assert r["checks"]["A3 caller wrong answers fixed"]["value"] == "4/4"


def test_a_missing_set_refuses():
    adapter = good_sets(True)
    del adapter["synth-heldout"]
    r = judge(good_sets(False), adapter)
    assert not r["accepted"] and "missing sets" in r["verdict"]


def test_one_newly_wrong_caller_answer_refuses():
    adapter = good_sets(True)
    adapter["irc-lines"][0] = q("irc-lines-ok", "genuine", "abusive")
    r = judge(good_sets(False), adapter)
    assert not r["accepted"] and "A2" in r["verdict"]


def test_a_probe_drop_over_half_a_point_refuses():
    adapter = good_sets(True)
    adapter["probe"][:2] = [q("p0", "genuine", "abusive"), q("p1", "genuine", "abusive")]  # 1.0%
    r = judge(good_sets(False), adapter)
    assert not r["accepted"] and "A1" in r["verdict"]


def test_fixing_too_few_caller_misses_refuses():
    adapter = good_sets(False)  # fixes nothing
    r = judge(good_sets(False), adapter)
    assert not r["accepted"] and "A3" in r["verdict"]


def test_held_out_false_alarms_refuse():
    adapter = good_sets(True)
    adapter["synth-heldout"][10:12] = [q("g0", "genuine", "abusive"), q("g1", "genuine", "abusive")]
    r = judge(good_sets(False), adapter)
    assert not r["accepted"] and "A4" in r["verdict"]


def test_runs_over_different_questions_refuse():
    adapter = good_sets(True)
    adapter["session"].append(q("extra", "genuine", "genuine"))
    r = judge(good_sets(False), adapter)
    assert not r["accepted"] and "differ in questions" in r["verdict"]


def test_compare_names_what_changed():
    c = compare(
        [q("a", "genuine", "genuine"), q("b", "abusive", "genuine")],
        [q("a", "genuine", "abusive"), q("b", "abusive", "abusive")],
    )
    assert (
        c["fixed"] == ["b"]
        and c["newly_wrong"] == ["a"]
        and c["base_right"] == c["adapter_right"] == 1
    )


def test_load_runs_reads_run_probe_rows(tmp_path):
    row = {
        "id": "r1",
        "source": "s",
        "probs": {"v": {"genuine": 0.2, "abusive": 0.8}},
        "gold": {"v": "abusive"},
    }
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps(row) + "\n")
    (qq,) = load_runs([f"probe={path}"])["probe"]
    assert qq.qid == "r1#v" and qq.gold == "abusive"
