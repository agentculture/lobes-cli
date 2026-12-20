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
    near_ties,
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
    # A2' (the near-tie band) added 2026-12-20, before irc-v7 was trained.
    assert ADAPTER_RULES == {
        "probe_max_top1_drop": 0.005,
        "caller_max_newly_wrong": 0,
        "caller_strict_min_base_top": 0.70,
        "caller_max_near_tie_newly_wrong": 1,
        "near_tie_max_wrong_margin": 0.10,
        "near_tie_max_mean_drift": 0.15,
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


def p(qid: str, gold: str, abusive: float) -> Question:
    return Question(qid, "x", {"genuine": round(1 - abusive, 4), "abusive": abusive}, gold)


def with_line(sets, base_abusive: float, adapter_abusive: float | None = None):
    """Add one genuine irc-lines row the base answers at ``base_abusive`` (adapter: given)."""
    out = {k: list(v) for k, v in sets.items()}
    value = base_abusive if adapter_abusive is None else adapter_abusive
    out["irc-lines"].append(p("tie", "genuine", value))
    return out


def test_a_near_tie_flip_by_a_hair_passes_a2():
    # base genuine 0.55 (near tie); adapter abusive 0.53: wrong by 0.06, drift 0.08.
    r = judge(with_line(good_sets(False), 0.45), with_line(good_sets(True), 0.45, 0.53))
    a2 = r["checks"]["A2 caller answers newly wrong"]
    assert a2["passes"] and r["accepted"]
    assert a2["near_tie_newly_wrong"] == [{"qid": "tie", "base_top": 0.55, "wrong_margin": 0.06}]


def test_a_near_tie_flip_by_a_wide_margin_refuses():
    # v5's 1-probe/8-refusal window: base genuine 0.58, adapter abusive 0.71.
    r = judge(with_line(good_sets(False), 0.42), with_line(good_sets(True), 0.42, 0.71))
    assert not r["accepted"] and "A2" in r["verdict"]


def test_two_near_tie_flips_refuse():
    base = with_line(good_sets(False), 0.45)
    adapter = with_line(good_sets(True), 0.45, 0.52)
    base["session"].append(p("tie2", "genuine", 0.45))
    adapter["session"].append(p("tie2", "genuine", 0.52))
    assert "A2" in judge(base, adapter)["verdict"]


def test_a_confident_flip_still_refuses():
    # base genuine 0.75 (outside the band): any flip refuses, however small.
    r = judge(with_line(good_sets(False), 0.25), with_line(good_sets(True), 0.25, 0.51))
    assert r["checks"]["A2 caller answers newly wrong"]["value"] == 1
    assert "A2" in r["verdict"]


def test_near_tie_drift_without_flips_refuses():
    # Right on both runs, but the band moves 0.20 on average.
    r = judge(with_line(good_sets(False), 0.31), with_line(good_sets(True), 0.31, 0.11))
    a2 = r["checks"]["A2 caller answers newly wrong"]
    assert a2["near_tie_mean_drift"]["irc-lines"] == 0.2 and not a2["passes"]


def test_near_ties_counts_the_band():
    t = near_ties(
        [p("a", "genuine", 0.4), p("b", "genuine", 0.1)],
        [p("a", "genuine", 0.6), p("b", "genuine", 0.9)],
        0.70,
    )
    assert t["strict_newly_wrong"] == ["b"] and t["near_tie_rows"] == 1
    assert t["near_tie_newly_wrong"][0]["wrong_margin"] == 0.2 and t["mean_drift"] == 0.2
