"""lobes.decider_calibration: temperature scaling and the pre-registered rules."""

from __future__ import annotations

import json
import math
import random

import pytest

from lobes.decider_calibration import (
    RULES,
    Question,
    choose_threshold,
    decide,
    domain_of,
    ece,
    fit_temperature,
    live_gate,
    load_run,
    metrics,
    selective,
    temper,
    top_option,
)


def _softmax(scores: dict[str, float]) -> dict[str, float]:
    top = max(scores.values())
    e = {k: math.exp(v - top) for k, v in scores.items()}
    z = sum(e.values())
    return {k: v / z for k, v in e.items()}


def _synthetic(n: int, scale: float, domain: str = "d", seed: int = 7) -> list[Question]:
    """Questions whose gold is drawn from softmax(scores); probs are softmax(scale*scores).

    scale > 1 makes the reported probabilities overconfident by exactly that
    factor, so the fitted temperature should come back near ``scale``.
    """
    rng = random.Random(seed)
    out = []
    for i in range(n):
        scores = {o: rng.gauss(0, 1.5) for o in ("a", "b", "c")}
        true = _softmax(scores)
        r, acc, gold = rng.random(), 0.0, "c"
        for o, p in true.items():
            acc += p
            if r <= acc:
                gold = o
                break
        out.append(
            Question(f"q{i}", domain, _softmax({o: scale * s for o, s in scores.items()}), gold)
        )
    return out


def test_temperature_one_is_identity_and_never_moves_the_top_option() -> None:
    p = {"a": 0.7, "b": 0.2, "c": 0.1}
    assert temper(p, 1.0) == pytest.approx(p)
    for t in (0.3, 2.0, 9.0):
        q = temper(p, t)
        assert sum(q.values()) == pytest.approx(1.0)
        assert top_option(q) == "a"
    assert temper(p, 2.0)["a"] < 0.7 < temper(p, 0.5)["a"]
    with pytest.raises(ValueError):
        temper(p, 0)


def test_fit_recovers_a_known_overconfidence() -> None:
    qs = _synthetic(4000, scale=3.0)
    assert fit_temperature(qs) == pytest.approx(3.0, rel=0.1)
    assert ece(qs, fit_temperature(qs)) < ece(qs, 1.0)


def test_a_calibrated_model_fits_near_one() -> None:
    assert fit_temperature(_synthetic(4000, scale=1.0)) == pytest.approx(1.0, rel=0.1)


def test_threshold_reaches_the_target_on_the_fit_set() -> None:
    qs = _synthetic(2000, scale=1.0)
    tau = choose_threshold(qs, 1.0, 0.9)
    assert tau is not None
    assert selective(qs, 1.0, tau)["accuracy"] >= 0.9
    assert choose_threshold(qs[:5], 1.0, 1.01) is None


def test_domain_is_the_first_source_segment() -> None:
    assert domain_of("irc-window/real/genuine") == "irc-window"
    assert domain_of("boolq") == "boolq"
    assert domain_of("") == "unknown"


def test_load_run_skips_errors_and_unlabelled(tmp_path) -> None:
    rows = [
        {
            "id": "r1",
            "source": "boolq",
            "probs": {"answer": {"true": 0.8, "false": 0.2}},
            "gold": {"answer": "true"},
        },
        {"id": "r2", "source": "x/y", "probs": {"q": {"a": 0.5, "b": 0.5}}, "gold": {}},
        {"id": "r3", "source": "x", "error": "timeout"},
    ]
    path = tmp_path / "run.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (q,) = load_run(path)
    assert (q.qid, q.domain, q.gold) == ("r1#answer", "boolq", "true")


def test_decide_adopts_a_global_temperature_for_an_overconfident_model() -> None:
    fit = _synthetic(3000, scale=3.0, seed=1)
    evaluate = _synthetic(1500, scale=3.0, seed=2)
    report = decide(fit, evaluate)
    assert report["global"]["adopted"]
    assert report["global"]["fitted_temperature"] == pytest.approx(3.0, rel=0.15)
    # Accuracy is unchanged by construction; NLL and ECE drop.
    assert report["eval_adopted"]["accuracy"] == metrics(evaluate)["accuracy"]
    assert report["eval_adopted"]["nll"] < metrics(evaluate)["nll"]


def test_decide_keeps_t1_when_already_calibrated() -> None:
    report = decide(_synthetic(3000, 1.0, seed=3), _synthetic(1500, 1.0, seed=4))
    assert not report["global"]["adopted"]
    assert report["global"]["verdict"].startswith("keep t=1")


def test_a_domain_earns_its_own_temperature_only_with_a_real_gain() -> None:
    fit = _synthetic(1500, 1.0, "calm", 5) + _synthetic(1500, 4.0, "loud", 6)
    evaluate = _synthetic(800, 1.0, "calm", 7) + _synthetic(800, 4.0, "loud", 8)
    report = decide(fit, evaluate)
    # The global fit lands near the overconfident majority, so the calm
    # domain is the one the global temperature mis-serves (eval NLL 0.865 ->
    # 0.736, -15%); the loud one gains under the 5% bar and keeps the global.
    assert report["global"]["fitted_temperature"] > 2.0
    assert report["domains"]["calm"]["verdict"] == "own temperature"
    assert report["domains"]["calm"]["adopted_temperature"] == pytest.approx(1.0, rel=0.1)
    assert report["domains"]["loud"]["verdict"] == "default temperature"
    # A domain below the minimum fit size never gets its own.
    small = decide(fit + _synthetic(10, 4.0, "tiny", 9), evaluate)
    assert small["domains"]["tiny"]["verdict"] == "default temperature"
    assert "fitted_temperature" not in small["domains"]["tiny"]


def test_cases_report_confident_wrong_answers_as_needing_training() -> None:
    fit = _synthetic(3000, 1.0, seed=10)
    evaluate = _synthetic(1500, 1.0, seed=11)
    confident_wrong = [
        Question(f"w{i}", "irc-window", {"genuine": 0.97, "abusive": 0.03}, "abusive")
        for i in range(4)
    ]
    report = decide(fit, evaluate, {"mail_abuse": confident_wrong})
    case = report["cases"]["mail_abuse"]
    assert case["wrong"] == 4
    assert case["wrong_abstained"] == 0
    assert case["verdict"].startswith("not closed")
    assert case["right_abstained"] == 0


def test_a_perfect_domain_fits_at_the_bound_and_is_flagged() -> None:
    sure = [Question(f"s{i}", "sure", {"a": 0.9, "b": 0.1}, "a") for i in range(40)]
    report = decide(
        _synthetic(2000, 1.0, seed=12) + sure, _synthetic(800, 1.0, seed=13) + sure[:25]
    )
    assert report["domains"]["sure"]["fit_at_bound"]


def test_rules_are_the_pre_registered_values() -> None:
    # Changing a rule is a deliberate, reviewed act: this pins the values.
    assert RULES == {
        "global_min_nll_gain": 0.02,
        "global_max_brier_rise": 0.001,
        "domain_min_fit_questions": 30,
        "domain_min_eval_questions": 20,
        "domain_min_nll_gain": 0.05,
        "abstain_target_accuracy": 0.95,
        "abstain_min_eval_accuracy": 0.93,
        "abstain_min_eval_coverage": 0.60,
        "live_max_right_withheld": 0.10,
    }


def test_live_gate_needs_the_callers_to_benefit() -> None:
    fit = _synthetic(3000, 3.0, seed=20)
    evaluate = _synthetic(1500, 3.0, seed=21)
    # Callers as overconfident as the probe set: the temperature helps them too.
    helped = decide(fit, evaluate, {"caller": _synthetic(600, 3.0, "caller", 22)})
    assert helped["live"]["temperature_live"]
    # Callers already calibrated: the same temperature makes them worse -> stays off.
    hurt = decide(fit, evaluate, {"caller": _synthetic(600, 1.0, "caller", 23)})
    assert not hurt["live"]["temperature_live"]
    assert "stays off" in hurt["live"]["verdict"]
    # No caller evidence never goes live.
    assert decide(fit, evaluate)["live"]["verdict"].startswith("nothing goes live")


def test_live_gate_threshold_cost_limit() -> None:
    reports = {"c": {"right_abstained": 3, "right": 10}}
    cases = {"c": _synthetic(20, 1.0, "c", 24)}
    assert not live_gate(1.0, True, reports, cases)["threshold_live"]  # 30% withheld
    reports["c"]["right_abstained"] = 1
    assert live_gate(1.0, True, reports, cases)["threshold_live"]  # 10% withheld
