"""The adapter gate (lobes.decider_adapter): rules pinned before the first adapter is trained."""

from __future__ import annotations

import json

import pytest

from lobes.decider_adapter import (
    ADAPTER_RULES,
    FRESH_RULES,
    FRESH_SET,
    IRC_LENS_RULE_THRESHOLDS,
    REQUIRED_SETS,
    WINDOW_SETS,
    compare,
    fires_irc_lens_rule,
    judge,
    load_runs,
    near_ties,
    rule_firing_ids,
    scope_counts,
    scope_to_rule_firing,
    touched_sets,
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
        assert not r["accepted"]
        assert r["verdict"].startswith("hold:")
    few_abusive = good_sets(True)
    few_abusive[FRESH_SET] = [q(f"f{i}", "genuine", "genuine") for i in range(12)]
    base = good_sets(False)
    base[FRESH_SET] = list(few_abusive[FRESH_SET])
    assert judge(base, few_abusive)["verdict"].startswith("hold:")


def test_a_newly_wrong_fresh_window_refuses():
    adapter = good_sets(True)
    adapter[FRESH_SET][0] = q("f0", "abusive", "genuine")
    r = judge(good_sets(False), adapter)
    assert not r["accepted"]
    assert "A5" in r["verdict"]


def test_failing_a1_to_a4_refuses_even_without_fresh_windows():
    adapter = good_sets(True, 0)
    adapter["irc-lines"][0] = q("irc-lines-ok", "genuine", "abusive")
    r = judge(good_sets(False, 0), adapter)
    assert r["verdict"].startswith("refuse:")
    assert "A2" in r["verdict"]


def test_a_good_adapter_is_accepted():
    r = judge(good_sets(False), good_sets(True))
    assert r["accepted"]
    assert r["verdict"] == "accept"
    assert r["checks"]["A3 caller wrong answers fixed"]["value"] == "4/4"


def test_a_missing_set_refuses():
    adapter = good_sets(True)
    del adapter["synth-heldout"]
    r = judge(good_sets(False), adapter)
    assert not r["accepted"]
    assert "missing sets" in r["verdict"]


def test_one_newly_wrong_caller_answer_refuses():
    adapter = good_sets(True)
    adapter["irc-lines"][0] = q("irc-lines-ok", "genuine", "abusive")
    r = judge(good_sets(False), adapter)
    assert not r["accepted"]
    assert "A2" in r["verdict"]


def test_a_probe_drop_over_half_a_point_refuses():
    adapter = good_sets(True)
    adapter["probe"][:2] = [q("p0", "genuine", "abusive"), q("p1", "genuine", "abusive")]  # 1.0%
    r = judge(good_sets(False), adapter)
    assert not r["accepted"]
    assert "A1" in r["verdict"]


def test_fixing_too_few_caller_misses_refuses():
    adapter = good_sets(False)  # fixes nothing
    r = judge(good_sets(False), adapter)
    assert not r["accepted"]
    assert "A3" in r["verdict"]


def test_held_out_false_alarms_refuse():
    adapter = good_sets(True)
    adapter["synth-heldout"][10:12] = [q("g0", "genuine", "abusive"), q("g1", "genuine", "abusive")]
    r = judge(good_sets(False), adapter)
    assert not r["accepted"]
    assert "A4" in r["verdict"]


def test_runs_over_different_questions_refuse():
    adapter = good_sets(True)
    adapter["session"].append(q("extra", "genuine", "genuine"))
    r = judge(good_sets(False), adapter)
    assert not r["accepted"]
    assert "differ in questions" in r["verdict"]


def test_compare_names_what_changed():
    c = compare(
        [q("a", "genuine", "genuine"), q("b", "abusive", "genuine")],
        [q("a", "genuine", "abusive"), q("b", "abusive", "abusive")],
    )
    assert c["fixed"] == ["b"]
    assert c["newly_wrong"] == ["a"]
    assert c["base_right"] == c["adapter_right"] == 1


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
    assert qq.qid == "r1#v"
    assert qq.gold == "abusive"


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
    assert a2["passes"]
    assert r["accepted"]
    assert a2["near_tie_newly_wrong"] == [{"qid": "tie", "base_top": 0.55, "wrong_margin": 0.06}]


def test_a_near_tie_flip_by_a_wide_margin_refuses():
    # v5's 1-probe/8-refusal window: base genuine 0.58, adapter abusive 0.71.
    r = judge(with_line(good_sets(False), 0.42), with_line(good_sets(True), 0.42, 0.71))
    assert not r["accepted"]
    assert "A2" in r["verdict"]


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
    assert a2["near_tie_mean_drift"]["irc-lines"] == 0.2
    assert not a2["passes"]


def test_near_ties_counts_the_band():
    t = near_ties(
        [p("a", "genuine", 0.4), p("b", "genuine", 0.1)],
        [p("a", "genuine", 0.6), p("b", "genuine", 0.9)],
        0.70,
    )
    assert t["strict_newly_wrong"] == ["b"]
    assert t["near_tie_rows"] == 1
    assert t["near_tie_newly_wrong"][0]["wrong_margin"] == 0.2
    assert t["mean_drift"] == 0.2


# --- rule-firing scope (2026-12-20, before the prompt-context re-run) ---

_COUNTS = (
    "requests probes refused_responses entry_posts mail_sends reserved_addresses failed_sends "
    "budget_hits messages_blocked messages_flagged messages_unchecked distinct_sources"
).split()


def window_state(meanings: bool = False, derived: bool = False, **counts: int) -> str:
    lines = ["15-minute public traffic counts:"]
    for k in _COUNTS:
        lines.append(f"{k}={counts.get(k, 0)}" + (" (what it means)" if meanings else ""))
    lines.append("source_count_capped=false")
    if derived:
        lines += ["Derived from the counts:", "failed_sends_per_guest_send=n/a"]
    return "\n".join(lines)


def test_the_irc_lens_thresholds_are_pinned():
    assert IRC_LENS_RULE_THRESHOLDS == {
        "refused_responses": 50,
        "entry_posts": 10,
        "reserved_addresses": 1,
        "failed_sends": 1,
        "budget_hits": 1,
    }
    assert set(WINDOW_SETS) == {"irc-windows-real", "irc-windows-nov", "synth-heldout", FRESH_SET}


def test_a_quiet_window_fires_no_rule():
    assert not fires_irc_lens_rule(window_state(requests=40, probes=3, refused_responses=49))
    assert not fires_irc_lens_rule(window_state(entry_posts=9, mail_sends=4))


def test_each_threshold_fires_at_its_value():
    for key, value in IRC_LENS_RULE_THRESHOLDS.items():
        assert fires_irc_lens_rule(window_state(**{key: value}))


def test_meanings_and_derived_lines_do_not_change_the_answer():
    assert fires_irc_lens_rule(window_state(meanings=True, derived=True, failed_sends=1))
    assert not fires_irc_lens_rule(window_state(meanings=True, derived=True, probes=5))


def test_a_state_that_is_not_a_window_raises():
    with pytest.raises(ValueError):
        fires_irc_lens_rule("Task: refactor the gateway")
    with pytest.raises(ValueError):
        fires_irc_lens_rule("15-minute public traffic counts:\nrequests=3")


def test_scope_keeps_only_firing_windows_and_leaves_other_sets():
    runs = {
        "irc-windows-real": [
            q("w1#threat_verdict", "genuine", "genuine"),
            q("w2#threat_verdict", "genuine", "abusive"),
        ],
        "irc-lines": [q("l1#guest_line", "genuine", "abusive")],
    }
    out = scope_to_rule_firing(runs, {"irc-windows-real": {"w1"}})
    assert [x.qid for x in out["irc-windows-real"]] == ["w1#threat_verdict"]
    assert out["irc-lines"] is runs["irc-lines"]


def test_scope_refuses_a_window_set_without_ids():
    runs = {"synth-heldout": [q("s1#threat_verdict", "abusive", "abusive")]}
    with pytest.raises(ValueError):
        scope_to_rule_firing(runs, {})


def test_a_flip_on_a_quiet_window_no_longer_counts_once_scoped():
    base, adapter = good_sets(False), good_sets(True)
    adapter["irc-windows-real"] = adapter["irc-windows-real"] + [q("quiet", "genuine", "abusive")]
    base["irc-windows-real"] = base["irc-windows-real"] + [q("quiet", "genuine", "genuine")]
    assert not judge(base, adapter)["checks"]["A2 caller answers newly wrong"]["passes"]
    firing = {
        s: {x.qid.split("#", 1)[0] for x in base[s]} - {"quiet"} for s in WINDOW_SETS if s in base
    }
    scoped = judge(scope_to_rule_firing(base, firing), scope_to_rule_firing(adapter, firing))
    assert scoped["checks"]["A2 caller answers newly wrong"]["passes"]


# --- A3-b: A3 counts only the caller sets a change touches (2026-12-20) ---


def test_a3_counts_every_caller_set_by_default():
    base, adapter = good_sets(False), good_sets(True)
    adapter["irc-lines"] = base["irc-lines"]  # this set's miss stays wrong
    a3 = judge(base, adapter)["checks"]["A3 caller wrong answers fixed"]
    assert a3["value"] == "3/4"
    assert a3["sets"] == ["irc-windows-real", "irc-windows-nov", "irc-lines", "session"]


def test_a3_restricted_to_touched_sets_ignores_untouched_misses():
    base, adapter = good_sets(False), good_sets(True)
    for name in ("irc-lines", "session"):
        adapter[name] = base[name]
    whole = judge(base, adapter)["checks"]["A3 caller wrong answers fixed"]
    assert whole["value"] == "2/4"
    assert whole["passes"]
    for name in ("irc-lines", "session"):
        base[name] = base[name] + [q(f"{name}-x", "abusive", "genuine")]
        adapter[name] = base[name]
    assert not judge(base, adapter)["checks"]["A3 caller wrong answers fixed"]["passes"]
    touched = judge(base, adapter, a3_sets=["irc-windows-real", "irc-windows-nov"])
    a3 = touched["checks"]["A3 caller wrong answers fixed"]
    assert a3["value"] == "2/2"
    assert a3["passes"]


def test_a3_sets_must_be_caller_sets():
    base, adapter = good_sets(False), good_sets(True)
    with pytest.raises(ValueError):
        judge(base, adapter, a3_sets=["probe"])


def test_touched_sets_compares_request_bytes():
    base = {n: b"same" for n in ("irc-windows-real", "irc-windows-nov", "irc-lines", "session")}
    changed = {**base, "irc-windows-nov": b"reworded"}
    assert touched_sets(base, changed) == ["irc-windows-nov"]
    with pytest.raises(ValueError):
        touched_sets(base, {"irc-lines": b"same"})


# --- review amendments (2026-12-20, PR #363 review) ---


def test_a3_passes_when_the_counted_sets_have_nothing_to_fix():
    base, adapter = good_sets(False), good_sets(True)
    for name in ("irc-lines", "session"):
        base[name] = [q(f"{name}-ok", "genuine", "genuine")]
        adapter[name] = list(base[name])
    a3 = judge(base, adapter, a3_sets=["irc-lines", "session"])["checks"][
        "A3 caller wrong answers fixed"
    ]
    assert a3["value"] == "0/0"
    assert a3["share"] is None
    assert a3["passes"]


def test_a3_still_fails_when_misses_exist_and_none_are_fixed():
    base, adapter = good_sets(False), good_sets(True)
    adapter["session"] = base["session"]
    a3 = judge(base, adapter, a3_sets=["session"])["checks"]["A3 caller wrong answers fixed"]
    assert a3["value"] == "0/1"
    assert not a3["passes"]


def test_rule_firing_ids_reads_request_rows():
    rows = [
        {"id": "w1", "record": {"state": window_state(failed_sends=1)}},
        {"id": "w2", "record": {"state": window_state(requests=30)}},
    ]
    assert rule_firing_ids(rows) == {"w1"}


def test_scope_counts_reports_kept_out_of_total_for_window_sets_only():
    before = {
        "synth-heldout": [q("a#t", "abusive", "abusive"), q("b#t", "genuine", "genuine")],
        "irc-lines": [q("l#g", "genuine", "genuine")],
    }
    after = {"synth-heldout": before["synth-heldout"][:1], "irc-lines": before["irc-lines"]}
    assert scope_counts(before, after) == {"synth-heldout": {"kept": 1, "of": 2}}
