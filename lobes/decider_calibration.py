"""Per-domain temperature calibration for decider probabilities, decided by code.

A decider answers every question with one probability per option. This module
fits a temperature on one labelled run (the *fit* run, e.g. the calibration
set), measures it on another (the *eval* run, e.g. the probe set), and applies
the pre-registered rules in :data:`RULES` to say what to adopt. Nobody picks a
temperature or a threshold by eye: re-running the same inputs gives the same
verdict.

Temperature scaling: with probabilities ``p`` (the softmax of the model's
option scores), ``temper(p, t)`` is ``p ** (1/t)`` renormalised, which equals
the softmax of the scores divided by ``t``. ``t > 1`` softens an overconfident
model, ``t < 1`` sharpens an underconfident one. It never changes which option
is on top, so accuracy is unchanged by construction; only the confidence the
callers threshold on moves.

Inputs are the JSONL rows ``scripts/clef_eval/run_probe.py`` writes:
``{"id", "source", "probs": {question: {option: p}}, "gold": {question: option}}``
(rows with an ``"error"`` key are skipped). A question's *domain* is the first
``/``-separated part of the row's ``source`` (``boolq``, ``incident``,
``irc-window``).

Stdlib only; no network.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

# Pre-registered decision rules (written 2026-12-18, BEFORE the fit run's
# results were seen). Change a value only in a commit of its own, with the
# reason, and re-run: the verdict must come from these numbers, not from a
# reading of the results.
RULES: dict[str, float] = {
    # R1 a global temperature is adopted when, on the eval run, it cuts the
    # mean NLL by at least this fraction ...
    "global_min_nll_gain": 0.02,
    # ... lowers ECE, and does not raise the Brier score by more than this.
    "global_max_brier_rise": 0.001,
    # R2 a domain gets its own temperature (instead of the R1 outcome) when it
    # has enough fit and eval questions and its own temperature cuts that
    # domain's eval NLL by at least this fraction over the R1 outcome.
    "domain_min_fit_questions": 30,
    "domain_min_eval_questions": 20,
    "domain_min_nll_gain": 0.05,
    # R3 an abstention threshold is the lowest top-option confidence at which
    # the fit run's answered questions reach this accuracy ...
    "abstain_target_accuracy": 0.95,
    # ... and it is adopted when the eval run, at that threshold, keeps at
    # least this accuracy and still answers at least this share of questions.
    "abstain_min_eval_accuracy": 0.93,
    "abstain_min_eval_coverage": 0.60,
    # LIVE GATE, added 2026-12-18 AFTER the first run's results were read (its
    # first real judgment is the next run). R1-R4 judge the probe set; nothing
    # reaches a live lane unless it also helps the callers:
    #   G1 the temperature a live request would get (one per lane: live requests
    #      carry no probe domain) must pass R1's own test on EVERY caller set;
    #   G2 the threshold may withhold at most this share of any caller set's
    #      correct answers (and needs G1 when it was fitted on tempered scores).
    "live_max_right_withheld": 0.10,
}

ECE_BINS = 10
_EPS = 1e-12
_BETA_LO, _BETA_HI = 0.02, 50.0  # inverse temperature search range (t 0.02..50)


@dataclass(frozen=True)
class Question:
    """One labelled question: its domain, the option probabilities, the gold option."""

    qid: str
    domain: str
    probs: Mapping[str, float]
    gold: str


def domain_of(source: str) -> str:
    """``boolq`` -> ``boolq``; ``irc-window/real/genuine`` -> ``irc-window``."""
    return (source or "unknown").split("/", 1)[0]


def load_run(path: str | Path) -> list[Question]:
    """Every labelled question in a run_probe.py output file.

    Questions without a gold answer, or whose gold is not one of the options,
    are skipped (they cannot be scored)."""
    out: list[Question] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if "error" in row:
                continue
            for q, probs in row["probs"].items():
                gold = row.get("gold", {}).get(q)
                if gold is None or gold not in probs:
                    continue
                out.append(
                    Question(f"{row['id']}#{q}", domain_of(row.get("source", "")), probs, gold)
                )
    return out


def temper(probs: Mapping[str, float], t: float) -> dict[str, float]:
    """``probs ** (1/t)``, renormalised (temperature ``t`` on the option scores)."""
    if t <= 0:
        raise ValueError("temperature must be > 0")
    beta = 1.0 / t
    logs = {k: beta * math.log(max(v, _EPS)) for k, v in probs.items()}
    top = max(logs.values())
    exps = {k: math.exp(v - top) for k, v in logs.items()}
    z = sum(exps.values())
    return {k: v / z for k, v in exps.items()}


def top_option(probs: Mapping[str, float]) -> str:
    return max(probs, key=lambda k: (probs[k], k))


def nll(qs: Iterable[Question], t: float = 1.0) -> float:
    qs = list(qs)
    return sum(-math.log(max(temper(q.probs, t)[q.gold], _EPS)) for q in qs) / len(qs)


def brier(qs: Iterable[Question], t: float = 1.0) -> float:
    """Squared error summed over a question's options, averaged over questions."""
    qs = list(qs)
    total = 0.0
    for q in qs:
        p = temper(q.probs, t)
        total += sum((v - (1.0 if k == q.gold else 0.0)) ** 2 for k, v in p.items())
    return total / len(qs)


def ece(qs: Iterable[Question], t: float = 1.0, bins: int = ECE_BINS) -> float:
    """Expected calibration error of the top option, equal-width confidence bins."""
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    n = 0
    for q in qs:
        p = temper(q.probs, t)
        top = top_option(p)
        conf = p[top]
        buckets[min(int(conf * bins), bins - 1)].append((conf, top == q.gold))
        n += 1
    return sum(
        len(b) / n * abs(sum(c for c, _ in b) / len(b) - sum(h for _, h in b) / len(b))
        for b in buckets
        if b
    )


def accuracy(qs: Iterable[Question]) -> float:
    qs = list(qs)
    return sum(top_option(q.probs) == q.gold for q in qs) / len(qs)


def fit_temperature(qs: Iterable[Question]) -> float:
    """The temperature minimising mean NLL (golden-section search on 1/t).

    NLL is convex in 1/t for softmax scores, so the search finds the minimum.
    """
    qs = list(qs)
    lo, hi = math.log(_BETA_LO), math.log(_BETA_HI)
    phi = (math.sqrt(5) - 1) / 2

    def f(log_beta: float) -> float:
        return nll(qs, 1.0 / math.exp(log_beta))

    a, b = lo, hi
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(80):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = f(d)
    return round(1.0 / math.exp((a + b) / 2), 4)


def fit_at_bound(t: float) -> bool:
    """True when a fitted temperature sits at the edge of the search range."""
    return t <= round(1 / _BETA_HI, 4) * 1.01 or t >= round(1 / _BETA_LO, 4) * 0.99


def metrics(qs: Iterable[Question], t: float = 1.0) -> dict[str, float]:
    qs = list(qs)
    return {
        "questions": len(qs),
        "accuracy": round(accuracy(qs), 4),
        "nll": round(nll(qs, t), 4),
        "brier": round(brier(qs, t), 4),
        "ece": round(ece(qs, t), 4),
    }


def choose_threshold(qs: Iterable[Question], t: float, target: float) -> float | None:
    """Lowest top-option confidence at which answered questions reach ``target`` accuracy.

    Questions are answered when their (tempered) top confidence is >= the
    threshold. ``None`` when no threshold reaches the target."""
    scored = sorted(
        ((temper(q.probs, t)[top_option(q.probs)], top_option(q.probs) == q.gold) for q in qs),
        reverse=True,
    )
    best = None
    hits = 0
    for i, (conf, hit) in enumerate(scored, start=1):
        hits += hit
        # Only cut between distinct confidences, so ties are answered together.
        if i < len(scored) and scored[i][0] == conf:
            continue
        if hits / i >= target:
            best = conf
    return None if best is None else round(best, 4)


def selective(qs: Iterable[Question], t: float, threshold: float) -> dict[str, float]:
    """Coverage and accuracy when only questions at or above ``threshold`` are answered."""
    qs = list(qs)
    answered = [q for q in qs if temper(q.probs, t)[top_option(q.probs)] >= threshold]
    acc = sum(top_option(q.probs) == q.gold for q in answered) / len(answered) if answered else 0.0
    return {
        "coverage": round(len(answered) / len(qs), 4),
        "accuracy": round(acc, 4),
        "answered": len(answered),
    }


def _by_domain(qs: Iterable[Question]) -> dict[str, list[Question]]:
    out: dict[str, list[Question]] = defaultdict(list)
    for q in qs:
        out[q.domain].append(q)
    return dict(out)


def decide(
    fit: list[Question],
    evaluate: list[Question],
    cases: Mapping[str, list[Question]] | None = None,
    rules: Mapping[str, float] = RULES,
) -> dict:
    """Apply R1-R4 and return the full report, verdicts included.

    ``cases`` are caller case sets (e.g. irc-lens threat windows); they are
    never fitted on, only scored with the adopted temperature and threshold.
    """
    # R1: one temperature for everything.
    t_global = fit_temperature(fit)
    base, cal = metrics(evaluate, 1.0), metrics(evaluate, t_global)
    r1 = (
        cal["nll"] <= base["nll"] * (1 - rules["global_min_nll_gain"])
        and cal["ece"] < base["ece"]
        and cal["brier"] <= base["brier"] + rules["global_max_brier_rise"]
    )
    t_default = t_global if r1 else 1.0

    # R2: per-domain temperatures where a domain earns its own.
    fit_d, eval_d = _by_domain(fit), _by_domain(evaluate)
    domains: dict[str, dict] = {}
    for dom in sorted(set(fit_d) | set(eval_d)):
        f_qs, e_qs = fit_d.get(dom, []), eval_d.get(dom, [])
        entry: dict = {"fit_questions": len(f_qs), "eval_questions": len(e_qs)}
        t_dom = None
        if len(f_qs) >= rules["domain_min_fit_questions"]:
            t_dom = fit_temperature(f_qs)
            entry["fitted_temperature"] = t_dom
            # A fit pinned to the search range (e.g. a domain the fit run got
            # 100% right) is degenerate; R2 still judges it on the eval run.
            entry["fit_at_bound"] = fit_at_bound(t_dom)
        if e_qs:
            entry["eval_uncalibrated"] = metrics(e_qs, 1.0)
            entry["eval_default"] = metrics(e_qs, t_default)
            if t_dom is not None:
                entry["eval_own"] = metrics(e_qs, t_dom)
        own = (
            t_dom is not None
            and len(e_qs) >= rules["domain_min_eval_questions"]
            and entry["eval_own"]["nll"]
            <= entry["eval_default"]["nll"] * (1 - rules["domain_min_nll_gain"])
        )
        entry["adopted_temperature"] = t_dom if own else t_default
        entry["verdict"] = "own temperature" if own else "default temperature"
        domains[dom] = entry

    def t_for(q: Question) -> float:
        return domains.get(q.domain, {}).get("adopted_temperature", t_default)

    # R3: one abstention threshold on the calibrated confidences.
    def tempered(qs: list[Question]) -> list[Question]:
        return [Question(q.qid, q.domain, temper(q.probs, t_for(q)), q.gold) for q in qs]

    fit_cal, eval_cal = tempered(fit), tempered(evaluate)
    tau = choose_threshold(fit_cal, 1.0, rules["abstain_target_accuracy"])
    r3_eval = selective(eval_cal, 1.0, tau) if tau is not None else None
    r3 = bool(
        r3_eval
        and r3_eval["accuracy"] >= rules["abstain_min_eval_accuracy"]
        and r3_eval["coverage"] >= rules["abstain_min_eval_coverage"]
    )

    # R4: do the adopted temperature and threshold close the callers' gaps?
    case_reports: dict[str, dict] = {}
    for name, qs in (cases or {}).items():
        wrong = []
        right_abstained = 0
        right = 0
        for q in tempered(qs):
            top = top_option(q.probs)
            right += top == q.gold
            if top == q.gold and r3 and tau is not None and q.probs[top] < tau:
                right_abstained += 1  # the cost: a correct answer withheld
            if top != q.gold:
                conf = q.probs[top]
                wrong.append(
                    {
                        "id": q.qid,
                        "gold": q.gold,
                        "answer": top,
                        "confidence": round(conf, 4),
                        "abstains": bool(r3 and tau is not None and conf < tau),
                    }
                )
        caught = sum(w["abstains"] for w in wrong)
        if not wrong:
            verdict = "no wrong answers"
        elif caught == len(wrong):
            verdict = "closed by abstention"
        elif caught:
            verdict = "partly closed by abstention; the rest needs training (step 3)"
        else:
            verdict = "not closed by calibration; needs training (step 3)"
        case_reports[name] = {
            "questions": len(qs),
            "wrong": len(wrong),
            "wrong_abstained": caught,
            "right_abstained": right_abstained,
            "right": right,
            "verdict": verdict,
            "wrong_answers": wrong,
        }

    live = live_gate(t_default, r3, case_reports, cases or {}, rules)

    return {
        "rules": dict(rules),
        "fit_questions": len(fit),
        "eval_questions": len(evaluate),
        "global": {
            "fitted_temperature": t_global,
            "eval_uncalibrated": base,
            "eval_calibrated": cal,
            "adopted": r1,
            "verdict": f"adopt t={t_global}" if r1 else "keep t=1 (gain below R1)",
        },
        "domains": domains,
        # Every adopted temperature applied at once (R1 + R2) on the eval run.
        "eval_adopted": metrics(eval_cal, 1.0),
        "abstention": {
            "threshold": tau,
            "fit_target_accuracy": rules["abstain_target_accuracy"],
            "eval": r3_eval,
            "adopted": r3,
        },
        "cases": case_reports,
        "live": live,
    }


def _passes_r1(before: Mapping[str, float], after: Mapping[str, float], rules: Mapping) -> bool:
    return (
        after["nll"] <= before["nll"] * (1 - rules["global_min_nll_gain"])
        and after["ece"] < before["ece"]
        and after["brier"] <= before["brier"] + rules["global_max_brier_rise"]
    )


def live_gate(
    t_live: float,
    threshold_adopted: bool,
    case_reports: Mapping[str, dict],
    cases: Mapping[str, list[Question]],
    rules: Mapping[str, float] = RULES,
) -> dict:
    """G1/G2: may the adopted temperature and threshold reach a live lane?

    No caller evidence means no: an empty case set never passes."""
    scored = {name: qs for name, qs in cases.items() if qs}
    temperature: dict[str, dict] = {}
    for name, qs in scored.items():
        before, after = metrics(qs, 1.0), metrics(qs, t_live)
        temperature[name] = {
            "as_served": before,
            "with_temperature": after,
            "passes": _passes_r1(before, after, rules),
        }
    g1 = bool(scored) and t_live != 1.0 and all(c["passes"] for c in temperature.values())

    withheld: dict[str, dict] = {}
    for name in scored:
        rep = case_reports[name]
        share = rep["right_abstained"] / rep["right"] if rep["right"] else 0.0
        withheld[name] = {
            "right_withheld_share": round(share, 4),
            "passes": share <= rules["live_max_right_withheld"],
        }
    g2 = (
        threshold_adopted
        and bool(scored)
        and all(c["passes"] for c in withheld.values())
        and (g1 or t_live == 1.0)
    )

    if not scored:
        verdict = "nothing goes live: no caller cases to judge on"
    elif t_live == 1.0 and not threshold_adopted:
        verdict = "nothing to apply"
    else:
        parts = [
            f"temperature t={t_live} " + ("goes live" if g1 else "stays off"),
            "threshold " + ("goes live" if g2 else "stays off"),
        ]
        verdict = "; ".join(parts)
    return {
        "temperature": t_live,
        "temperature_live": g1,
        "temperature_by_case": temperature,
        "threshold_live": g2,
        "threshold_by_case": withheld,
        "verdict": verdict,
    }
