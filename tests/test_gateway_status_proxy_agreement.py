"""``proxied`` on ``/status`` agrees with the real forwarder (review of issue #349).

``proxied`` must name only request spellings this gateway would really forward
to a mesh member. Each case below builds ONE snapshot, reads ``proxied`` the
way ``GET /status`` does (:func:`lobes.gateway.server._status_proxied`), then
sends the same spellings through :func:`lobes.gateway.server.handle_post` and
records whether a member origin was dialled. The two must agree:

* the plain role is listed exactly when a plain request is forwarded;
* every listed spelling is forwarded.

(A member that agrees with the plain pool is also reachable as
``{role}-{member}``; ``proxied`` does not repeat those, so "listed implies
forwarded" is the direction checked for member spellings.)
"""

from __future__ import annotations

import json

import pytest

from lobes.gateway import server as S
from lobes.gateway._config import build_config
from lobes.gateway._mesh_routing import build_snapshot
from lobes.gateway._replicas import ReplicaState
from tests.test_mesh_naming import _ann, _FakeRoster, _fp, _replica_fp, _role
from tests.test_mesh_routing_wiring import _FakeUpstream

_NAME_A = "nameA"
_NAME_B = "nameB"
_NVFP4 = "NVFP4"
_FP8 = "FP8"
_A = "http://a"
_B = "http://b"
_CORTEX = "cortex"
_OK_BODY = b'{"choices": [{"text": "ok"}]}'
_PROXY_ONLY = {"PRIMARY_FEASIBLE": "false"}


def _snapshot(fps: dict[str, object], *, announce: bool = True):
    """Members ``nameA``/``nameB`` verified for cortex with the given fingerprints."""
    origins = {_NAME_A: _A, _NAME_B: _B}
    roster = _FakeRoster([(name, origins[name], 1.0) for name in fps])
    announcements = (
        {
            origins[name]: _ann(name, origins[name], {_CORTEX: _role(_CORTEX, fingerprint=fp)})
            for name, fp in fps.items()
        }
        if announce
        else {}
    )
    return build_snapshot(
        roster,
        announcements=announcements,
        verified_roles={origins[name]: frozenset({_CORTEX}) for name in fps},
    )


def _no_replicas(_name):
    return ()


def _local_cortex(fingerprint):
    """A replica snapshot in which THIS box hosts cortex with *fingerprint*.

    The local replica reads NOT ready, so the pool has to pick a mesh member
    whenever one is a candidate at all: the test then sees eligibility, not
    which candidate one idle request happens to prefer (an idle local replica
    wins a single request even when the member is in the pool).
    """
    local = ReplicaState(
        origin="http://primary:8000",
        local=True,
        ready=False,
        busy=False,
        health="ok",
        running=0,
        waiting=0,
        fingerprint=fingerprint,
        compatible=True,
        reason="",
        last_seen=1.0,
    )

    def snapshot(name):
        return (local,) if name == "primary" else ()

    return snapshot


def _forwarded(monkeypatch, table, cfg, snap, replica_snapshot, model: str) -> bool:
    """Did a POST for *model* dial a member origin?"""
    dialled: list[str] = []

    def fake_open(backend, path, body, headers, *, connect_timeout, read_timeout, **_kw):
        dialled.append(str(getattr(backend, "base_url", backend)))
        return _FakeUpstream(200, _OK_BODY)

    monkeypatch.setattr(S, "open_upstream", fake_open)
    S.handle_post(
        table,
        cfg,
        "/v1/chat/completions",
        [("Authorization", "Bearer sk-caller")],
        json.dumps({"model": model, "messages": []}).encode(),
        fake_open,
        replica_snapshot=replica_snapshot,
        mesh_snapshot=snap,
    )
    return any(url.startswith((_A, _B)) for url in dialled)


_CASES = {
    "one member, plain": (_PROXY_ONLY, {_NAME_A: _fp()}, True, None),
    "two members disagree: only suffixed": (
        _PROXY_ONLY,
        {_NAME_A: _fp(quantization=_NVFP4), _NAME_B: _fp(quantization=_FP8)},
        True,
        None,
    ),
    "private role: no announced fingerprint": (_PROXY_ONLY, {_NAME_A: _fp()}, False, None),
    "members with unknown fields": (
        _PROXY_ONLY,
        {_NAME_A: _fp(quantization=""), _NAME_B: _fp(quantization="")},
        True,
        None,
    ),
    "member disagrees with the local fingerprint": (
        {},
        {_NAME_A: _fp(quantization=_NVFP4)},
        True,
        _replica_fp(quantization=_FP8),
    ),
    "member agrees with the local fingerprint": (
        {},
        {_NAME_A: _fp(quantization=_NVFP4)},
        True,
        _replica_fp(quantization=_NVFP4),
    ),
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_proxied_and_the_forwarder_agree(monkeypatch, case: str) -> None:
    env, fps, announce, local_fp = _CASES[case]
    table, cfg = build_config(env)
    snap = _snapshot(fps, announce=announce)
    replicas = _no_replicas if local_fp is None else _local_cortex(local_fp)
    listed = S._status_proxied(table, snap, replicas)
    plain_forwarded = _forwarded(monkeypatch, table, cfg, snap, replicas, _CORTEX)
    assert (_CORTEX in listed) == plain_forwarded
    unforwarded = [
        name for name in listed if not _forwarded(monkeypatch, table, cfg, snap, replicas, name)
    ]
    assert unforwarded == []


def test_the_bad_states_list_no_plain_role() -> None:
    """The states the review reproduced: the plain name must not be listed."""
    table, _cfg = build_config(_PROXY_ONLY)
    snap = _snapshot({_NAME_A: _fp(quantization=_NVFP4), _NAME_B: _fp(quantization=_FP8)})
    assert S._status_proxied(table, snap, _no_replicas) == ("cortex-nameA", "cortex-nameB")


# --- decider domains ---------------------------------------------------------


def _decider_snapshot(fps: dict[str, object]):
    origins = {_NAME_A: _A, _NAME_B: _B}
    key = "decider:triage"
    roster = _FakeRoster([(name, origins[name], 1.0) for name in fps])
    announcements = {
        origins[name]: _ann(name, origins[name], {key: _role(key, fingerprint=fp)})
        for name, fp in fps.items()
    }
    return build_snapshot(
        roster,
        announcements=announcements,
        verified_roles={origins[name]: frozenset({key}) for name in fps},
    )


def test_a_decider_domain_one_member_serves_is_listed_by_its_key() -> None:
    table, _cfg = build_config(_PROXY_ONLY)
    assert S._status_proxied(table, _decider_snapshot({_NAME_A: _fp()}), None) == (
        "decider:triage",
    )


def test_a_decider_domain_in_conflict_is_not_listed() -> None:
    """Disagreeing members are a 409 conflict, never a forward."""
    table, _cfg = build_config(_PROXY_ONLY)
    snap = _decider_snapshot({_NAME_A: _fp(quantization=_NVFP4), _NAME_B: _fp(quantization=_FP8)})
    assert S._status_proxied(table, snap, None) == ()
