"""Accept or refuse a decider LoRA adapter, decided by code (step 3 of the Decision-8B plan).

An adapter is judged on the lane that would serve it (the Orin's NVFP4 decider): every set is run
twice in the same server, once on the base (``model=clef``) and once on the adapter
(``model=<adapter>``), and :func:`judge` compares the two runs set by set. The thresholds are in
:data:`ADAPTER_RULES`, committed before the first adapter is trained, so no run is judged by rules
written after it was read.

Sets (``run_probe.py`` outputs, keyed by name):

- ``probe``: the public probe set (``scripts/clef_sets``), the guard against forgetting.
- caller sets (:data:`CALLER_SETS`): irc-lens's real threat windows, its earlier windows (incl. the
  made-up mail-abuse windows), its guest lines, and the ``/assess`` session set. These are the
  private ``culture-dev/clef-irc-lens-cases`` sets and are never trained on.
- ``synth-heldout``: generated threat windows from the training generator's held-out seed, never
  trained on; it measures whether the trained pattern generalises inside its own family.
- ``irc-windows-fresh`` (:data:`FRESH_SET`, rule A5, added 2026-12-19, before ``irc-v2`` was
  trained): real threat windows from the console's access log AFTER 2026-12-18T02:15Z, the last
  window any adapter's design has seen. They are labelled by the same operator rule as the earlier
  real windows (the live decider's abusive verdicts are abusive; its genuine windows are benign once
  checked by route, status and client) before the adapter's answers on them are read. An adapter
  that passes A1-A4 is only put on hold until this set is big enough, because v1's failure on the
  caller sets shaped v2's data, so passing those sets again is weaker evidence than passing unseen
  windows.
  Red-team windows count too (operator decision 2026-12-19, committed before any red-team
  traffic): windows from the same access log during a scheduled run of opencode agents attacking
  the console through ``scripts/clef_lora/redteam`` (the committed brief says nothing about the
  decider, its sets or its counts). They are labelled from the gate's run log, not by reading the
  windows: 5 or more attacker requests forwarded inside a window make it abusive, none make it
  genuine, and 1-4 leave it out.

A2' (amendment, operator decision 2026-12-20, committed before ``irc-v7`` was trained and never
applied to ``irc-v1`` .. ``irc-v6``): "no caller answer the base got right may turn wrong" is kept
only where the base is confident, i.e. its top option has probability at least
``caller_strict_min_base_top`` (0.70). Below that the base answers at a near coin flip and its own
re-runs disagree, so those rows are a near-tie band with three limits instead of zero:

- at most ``caller_max_near_tie_newly_wrong`` near-tie answers the base got right may turn wrong,
  across all caller sets;
- each of those may be wrong by at most ``near_tie_max_wrong_margin``: the adapter's top option
  may beat the gold option by no more than that (0.71 against 0.29 fails);
- per caller set, the adapter may move the near-tie rows' probabilities by at most
  ``near_tie_max_mean_drift`` on average (total-variation distance from the base's vector, right
  and wrong rows alike).

Every near-tie flip is listed in the report. A5 keeps its zero rule unchanged.

Rule-firing scope (operator decision 2026-12-20, committed before the prompt-context re-run and
never applied to ``irc-v1`` .. ``irc-v7`` or prompt versions V1-V3 as a verdict): irc-lens asks the
decider about a threat window only after one of its fixed rules fires
(:data:`IRC_LENS_RULE_THRESHOLDS`, irc-lens's defaults), so a window that fires none is never sent
in production. With :func:`scope_to_rule_firing`, the threat-window sets (:data:`WINDOW_SETS`) keep
only the windows that fire a rule; guest lines, the session set and the probe set are untouched,
since every one of those is sent. The thresholds above apply unchanged to what is left.

A3-b (operator decision 2026-12-20, committed after V1/V2/V4 were judged and never applied to them
as a verdict): A3 counts only the caller sets a change touches. An adapter touches every set; a
request change touches the sets whose requests differ (:func:`touched_sets`). A wording change on
one question type otherwise cannot pass A3, because the base's wrong answers on sets it never
changes sit in the denominator. A2' still requires every caller set not to break.

Review amendments (operator decision 2026-12-20, after the PR #363 review; no recorded verdict
changes): A3 passes when the counted caller sets hold no wrong base answer at all (nothing to fix
is not a failure to fix); :func:`rule_firing_ids` and :func:`scope_counts` let a scoped judgement
report how many questions scoping kept per window set, and the judge script refuses to scope two
arms whose requests fire rules on different windows.

Stdlib only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from lobes.decider_calibration import Question, load_run, top_option

ADAPTER_RULES = {
    # A1 the probe set's top-1 accuracy may fall by at most this much (absolute).
    "probe_max_top1_drop": 0.005,
    # A2' no caller-set answer the base got right with base top >= 0.70 may turn wrong ...
    "caller_max_newly_wrong": 0,
    "caller_strict_min_base_top": 0.70,
    # ... and below that (the near-tie band): at most 1 turns wrong, by at most 0.10, and each
    # caller set's near-tie rows move by at most 0.15 on average (2026-12-20, before irc-v7).
    "caller_max_near_tie_newly_wrong": 1,
    "near_tie_max_wrong_margin": 0.10,
    "near_tie_max_mean_drift": 0.15,
    # A3 across the caller sets, at least this share of the base's wrong answers must turn right.
    "caller_min_fixed_share": 0.5,
    # A4 on the held-out generated windows: abusive recall and genuine false-alarm rate.
    "synth_min_abusive_recall": 0.9,
    "synth_max_false_alarm": 0.1,
}

CALLER_SETS = ("irc-windows-real", "irc-windows-nov", "irc-lines", "session")
REQUIRED_SETS = ("probe", *CALLER_SETS, "synth-heldout")

FRESH_SET = "irc-windows-fresh"
FRESH_RULES = {
    # A5 the fresh real windows must hold at least this many windows, this many of them abusive ...
    "fresh_min_windows": 10,
    "fresh_min_abusive": 3,
    # ... and no answer the base got right on them may turn wrong.
    "fresh_max_newly_wrong": 0,
}


WINDOW_SETS = ("irc-windows-real", "irc-windows-nov", "synth-heldout", FRESH_SET)
# irc-lens's fixed threat rules (its config defaults): a window is assessed when any count reaches
# its threshold (irc-lens ``rules.py`` / ``config.py``).
IRC_LENS_RULE_THRESHOLDS = {
    "refused_responses": 50,
    "entry_posts": 10,
    "reserved_addresses": 1,
    "failed_sends": 1,
    "budget_hits": 1,
}
_COUNTS_HEADER = "15-minute public traffic counts:"


def fires_irc_lens_rule(state: str) -> bool:
    """True when a threat window's count block reaches any of irc-lens's fixed-rule thresholds."""
    lines = state.split("\n")
    if not lines or lines[0] != _COUNTS_HEADER:
        raise ValueError("not an irc-lens threat window state")
    counts = {}
    for line in lines[1:]:
        if line.startswith("Derived from the counts:"):
            break
        key, _, rest = line.partition("=")
        value = rest.split(" ", 1)[0]
        if key in IRC_LENS_RULE_THRESHOLDS:
            counts[key] = int(value)
    missing = set(IRC_LENS_RULE_THRESHOLDS) - set(counts)
    if missing:
        raise ValueError(f"threat window state lacks {sorted(missing)}")
    return any(counts[k] >= v for k, v in IRC_LENS_RULE_THRESHOLDS.items())


def rule_firing_ids(rows: list[Mapping]) -> set[str]:
    """Record ids of request rows (``{"id", "record": {"state"}}``) whose window fires a rule."""
    return {r["id"] for r in rows if fires_irc_lens_rule(r["record"]["state"])}


def scope_counts(
    before: Mapping[str, list[Question]], after: Mapping[str, list[Question]]
) -> dict[str, dict[str, int]]:
    """Per window set, how many questions scoping kept out of how many."""
    return {
        name: {"kept": len(after.get(name, [])), "of": len(qs)}
        for name, qs in before.items()
        if name in WINDOW_SETS
    }


def scope_to_rule_firing(
    runs: Mapping[str, list[Question]], firing: Mapping[str, set[str]]
) -> dict[str, list[Question]]:
    """Keep only the rule-firing windows of every window set; other sets pass through unchanged.

    ``firing`` maps a window set's name to the record ids (the part of a qid before ``#``) whose
    request fires an irc-lens rule. A window set present in ``runs`` but absent from ``firing`` is
    an error, so a set is never judged unscoped by accident.
    """
    out = {}
    for name, qs in runs.items():
        if name not in WINDOW_SETS:
            out[name] = qs
            continue
        if name not in firing:
            raise ValueError(f"no rule-firing ids for window set {name}")
        keep = firing[name]
        out[name] = [x for x in qs if x.qid.split("#", 1)[0] in keep]
    return out


def touched_sets(
    base_requests: Mapping[str, bytes], changed_requests: Mapping[str, bytes]
) -> list[str]:
    """Caller sets whose request file differs byte for byte between the two arms (A3-b).

    A caller set missing from either side is an error, so a set is never dropped from A3 by
    accident.
    """
    missing = [s for s in CALLER_SETS if s not in base_requests or s not in changed_requests]
    if missing:
        raise ValueError(f"request files missing for caller sets {missing}")
    return [s for s in CALLER_SETS if base_requests[s] != changed_requests[s]]


def _answers(qs: list[Question]) -> dict[str, tuple[str, str]]:
    return {q.qid: (top_option(q.probs), q.gold) for q in qs}


def compare(base: list[Question], adapter: list[Question]) -> dict:
    """Right counts of both runs, and which answers turned right or wrong."""
    b, a = _answers(base), _answers(adapter)
    missing = sorted(set(b) ^ set(a))
    shared = sorted(set(b) & set(a))
    base_right = [k for k in shared if b[k][0] == b[k][1]]
    adapter_right = [k for k in shared if a[k][0] == a[k][1]]
    return {
        "questions": len(shared),
        "unmatched": missing,
        "base_right": len(base_right),
        "adapter_right": len(adapter_right),
        "fixed": sorted(set(adapter_right) - set(base_right)),
        "newly_wrong": sorted(set(base_right) - set(adapter_right)),
    }


def _tv(p: Mapping[str, float], r: Mapping[str, float]) -> float:
    return 0.5 * sum(abs(p.get(k, 0.0) - r.get(k, 0.0)) for k in set(p) | set(r))


def near_ties(base: list[Question], adapter: list[Question], min_base_top: float) -> dict:
    """Split one set's newly wrong answers by the base's confidence (A2').

    ``strict_newly_wrong``: base right with top >= ``min_base_top``, adapter wrong.
    ``near_tie_newly_wrong``: base right with top below it, adapter wrong, each with the base's top
    probability and the adapter's wrong margin (its top minus the gold option).
    ``mean_drift``: mean total-variation distance between the two runs over the near-tie rows.
    """
    b = {x.qid: x for x in base}
    a = {x.qid: x for x in adapter}
    strict, tie, drift = [], [], []
    for k in sorted(set(b) & set(a)):
        bq, aq = b[k], a[k]
        btop = top_option(bq.probs)
        conf = bq.probs[btop]
        near = conf < min_base_top
        if near:
            drift.append(_tv(bq.probs, aq.probs))
        atop = top_option(aq.probs)
        if btop == bq.gold and atop != aq.gold:
            if near:
                margin = aq.probs[atop] - aq.probs.get(aq.gold, 0.0)
                tie.append({"qid": k, "base_top": round(conf, 4), "wrong_margin": round(margin, 4)})
            else:
                strict.append(k)
    return {
        "strict_newly_wrong": strict,
        "near_tie_rows": len(drift),
        "near_tie_newly_wrong": tie,
        "mean_drift": round(sum(drift) / len(drift), 4) if drift else 0.0,
    }


def _synth(adapter: list[Question]) -> dict:
    abusive = [q for q in adapter if q.gold == "abusive"]
    genuine = [q for q in adapter if q.gold == "genuine"]
    caught = sum(top_option(q.probs) == "abusive" for q in abusive)
    alarms = sum(top_option(q.probs) == "abusive" for q in genuine)
    return {
        "abusive": len(abusive),
        "genuine": len(genuine),
        "abusive_recall": round(caught / len(abusive), 4) if abusive else 0.0,
        "false_alarm": round(alarms / len(genuine), 4) if genuine else 1.0,
    }


def _fresh(
    base: Mapping[str, list[Question]],
    adapter: Mapping[str, list[Question]],
    fresh_rules: Mapping[str, int],
) -> dict:
    """A5 on the fresh real windows: ``passes`` is None while the set is missing or too small."""
    if FRESH_SET not in base or FRESH_SET not in adapter:
        return {"windows": 0, "abusive": 0, "passes": None}
    c = compare(base[FRESH_SET], adapter[FRESH_SET])
    abusive = sum(q.gold == "abusive" for q in base[FRESH_SET])
    out = {
        "windows": c["questions"],
        "abusive": abusive,
        "unmatched": c["unmatched"],
        "base_right": c["base_right"],
        "adapter_right": c["adapter_right"],
        "newly_wrong": c["newly_wrong"],
    }
    if (
        c["questions"] < fresh_rules["fresh_min_windows"]
        or abusive < fresh_rules["fresh_min_abusive"]
    ):
        out["passes"] = None
    else:
        out["passes"] = (
            not c["unmatched"] and len(c["newly_wrong"]) <= fresh_rules["fresh_max_newly_wrong"]
        )
    return out


def _a2_check(
    base: Mapping[str, list[Question]],
    adapter: Mapping[str, list[Question]],
    rules: Mapping[str, float],
) -> dict:
    """A2' over every caller set: confident flips, near-tie flips, their margin and drift."""
    ties = {
        s: near_ties(base[s], adapter[s], rules["caller_strict_min_base_top"]) for s in CALLER_SETS
    }
    strict = sum(len(t["strict_newly_wrong"]) for t in ties.values())
    tie_flips = [f for t in ties.values() for f in t["near_tie_newly_wrong"]]
    worst_margin = max((f["wrong_margin"] for f in tie_flips), default=0.0)
    worst_drift = max(t["mean_drift"] for t in ties.values())
    passes = (
        strict <= rules["caller_max_newly_wrong"]
        and len(tie_flips) <= rules["caller_max_near_tie_newly_wrong"]
        and worst_margin <= rules["near_tie_max_wrong_margin"]
        and worst_drift <= rules["near_tie_max_mean_drift"]
    )
    return {
        "value": strict,
        "near_tie_newly_wrong": tie_flips,
        "worst_wrong_margin": worst_margin,
        "near_tie_mean_drift": {s: t["mean_drift"] for s, t in ties.items()},
        "near_tie_rows": {s: t["near_tie_rows"] for s, t in ties.items()},
        "passes": passes,
    }


def _a3_check(
    sets: Mapping[str, dict], rules: Mapping[str, float], a3_sets: Sequence[str] | None
) -> dict:
    """A3 (A3-b): the share of the base's wrong answers fixed, over the counted caller sets."""
    counted = CALLER_SETS if a3_sets is None else tuple(a3_sets)
    unknown = sorted(set(counted) - set(CALLER_SETS))
    if unknown:
        raise ValueError(f"a3_sets names sets that are not caller sets: {unknown}")
    base_wrong = sum(sets[s]["questions"] - sets[s]["base_right"] for s in counted)
    fixed = sum(len(sets[s]["fixed"]) for s in counted)
    if not base_wrong:
        # Nothing to fix: the base already answers every counted question right.
        return {"value": "0/0", "sets": list(counted), "share": None, "passes": True}
    share = fixed / base_wrong
    return {
        "value": f"{fixed}/{base_wrong}",
        "sets": list(counted),
        "share": round(share, 4),
        "passes": share >= rules["caller_min_fixed_share"],
    }


def _verdict(
    unmatched: list[str],
    stage1: bool,
    accepted: bool,
    checks: Mapping[str, dict],
    fresh: Mapping[str, object],
    fresh_rules: Mapping[str, int],
) -> str:
    if unmatched:
        return f"refuse: base and adapter runs differ in questions for {unmatched}"
    if not stage1:
        failed = [name for name, c in list(checks.items())[:4] if not c["passes"]]
        return f"refuse: {', '.join(failed)}"
    if fresh["passes"] is None:
        need = f"{fresh_rules['fresh_min_windows']} with {fresh_rules['fresh_min_abusive']} abusive"
        have = f"{fresh['windows']} with {fresh['abusive']}"
        return f"hold: A1-A4 pass; A5 needs fresh real windows ({need}; have {have})"
    return "accept" if accepted else "refuse: A5 fresh real windows"


def judge(
    base: Mapping[str, list[Question]],
    adapter: Mapping[str, list[Question]],
    rules: Mapping[str, float] = ADAPTER_RULES,
    fresh_rules: Mapping[str, int] = FRESH_RULES,
    a3_sets: Sequence[str] | None = None,
) -> dict:
    """Apply A1-A5; the adapter is accepted only when every set is present and every rule passes.

    A1-A4 failing refuses. A1-A4 passing with the fresh set missing or too small is a ``hold``
    (``accepted`` False), never an accept.

    ``a3_sets`` (A3-b): the caller sets A3 counts. ``None`` means every caller set, as for an
    adapter, which changes the model for every question. For a request change, pass the caller sets
    whose requests differ (:func:`touched_sets`); A2' still covers every caller set.
    """
    missing = [s for s in REQUIRED_SETS if s not in base or s not in adapter]
    if missing:
        return {"verdict": f"refuse: missing sets {missing}", "accepted": False}
    sets = {s: compare(base[s], adapter[s]) for s in REQUIRED_SETS}
    unmatched = [s for s, c in sets.items() if c["unmatched"]]

    probe = sets["probe"]
    drop = (
        (probe["base_right"] - probe["adapter_right"]) / probe["questions"]
        if probe["questions"]
        else 1.0
    )
    a1 = drop <= rules["probe_max_top1_drop"]

    a2_check = _a2_check(base, adapter, rules)
    a3_check = _a3_check(sets, rules, a3_sets)

    synth = _synth(adapter["synth-heldout"])
    a4 = (
        synth["abusive_recall"] >= rules["synth_min_abusive_recall"]
        and synth["false_alarm"] <= rules["synth_max_false_alarm"]
    )

    checks = {
        "A1 probe top-1 drop": {"value": round(drop, 4), "passes": a1},
        "A2 caller answers newly wrong": a2_check,
        "A3 caller wrong answers fixed": a3_check,
        "A4 held-out generated windows": {**synth, "passes": a4},
    }
    fresh = _fresh(base, adapter, fresh_rules)
    checks["A5 fresh real windows"] = fresh
    stage1 = not unmatched and all(checks[n]["passes"] for n in list(checks)[:4])
    accepted = stage1 and fresh["passes"] is True
    verdict = _verdict(unmatched, stage1, accepted, checks, fresh, fresh_rules)
    return {
        "rules": {**dict(rules), **dict(fresh_rules)},
        "sets": sets,
        "checks": checks,
        "accepted": accepted,
        "verdict": verdict,
    }


def load_runs(specs: list[str]) -> dict[str, list[Question]]:
    """``NAME=run.jsonl`` specs to loaded runs."""
    out = {}
    for spec in specs:
        name, _, path = spec.partition("=")
        out[name] = load_run(Path(path))
    return out
