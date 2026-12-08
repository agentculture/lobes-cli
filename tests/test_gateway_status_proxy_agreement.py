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
_GENERAL = "decider:general"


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


# --- lanes and decider domains through their real request paths ----------


@pytest.fixture
def mesh_key(monkeypatch):
    monkeypatch.setenv("LOBES_MESH_KEY", "sk-mesh-join-key")
    monkeypatch.setenv("LOBES_MESH_NAME", "spark")


def _embed(monkeypatch, table, cfg, snap, *, local_status: int = 200) -> list[str]:
    """POST the lane; the local lane answers *local_status*. Returns the URLs dialled."""
    from tests.test_mesh_lanes import LANE

    dialled: list[str] = []

    def fake_open(backend, path, body, headers, *, connect_timeout, read_timeout, **_kw):
        url = str(getattr(backend, "base_url", backend))
        dialled.append(url)
        status = local_status if "lane:" in url else 200
        return _FakeUpstream(status, b'{"data": [{"embedding": [0.1]}]}')

    monkeypatch.setattr(S, "open_upstream", fake_open)
    S.handle_post(
        table,
        cfg,
        "/v1/embeddings",
        [("Authorization", "Bearer sk-caller")],
        json.dumps({"model": LANE.name, "input": "hi"}).encode(),
        fake_open,
        replica_snapshot=_no_replicas,
        mesh_snapshot=snap,
    )
    return dialled


def _other_checkpoint_snapshot():
    """The member announces the lane NAME but serves another checkpoint."""
    import dataclasses

    from lobes.gateway._mesh_routing import RoutingSnapshot
    from tests.test_mesh_lanes import LANE, ORIN, _orin_snapshot

    snap = _orin_snapshot()
    ann = dict(snap.announcements)[ORIN]
    info = ann.roles[LANE.name]
    wrong = dataclasses.replace(
        info, fingerprint=dataclasses.replace(info.fingerprint, served_id="someone/other-embedder")
    )
    ann = dataclasses.replace(ann, roles={**ann.roles, LANE.name: wrong})
    return RoutingSnapshot(members=snap.members, announcements=((ORIN, ann),))


def test_a_lane_not_hosted_here_is_listed_and_forwarded(monkeypatch, mesh_key) -> None:
    from tests.test_mesh_lanes import LANE, ORIN, _orin_snapshot

    table, cfg = build_config(_PROXY_ONLY)
    snap = _orin_snapshot()
    assert LANE.name in S._status_proxied(table, snap, _no_replicas)
    assert any(url.startswith(ORIN) for url in _embed(monkeypatch, table, cfg, snap))


def test_a_hosted_lane_fails_over_to_a_member_and_is_listed(monkeypatch, mesh_key) -> None:
    """The review's case: the local lane answers 502, the member serves the request."""
    from tests.test_mesh_lanes import LANE, ORIN, _lane_env, _orin_snapshot

    table, cfg = build_config({**_lane_env(), **_PROXY_ONLY})
    snap = _orin_snapshot()
    dialled = _embed(monkeypatch, table, cfg, snap, local_status=502)
    assert any(url.startswith(ORIN) for url in dialled)
    assert LANE.name in S._status_proxied(table, snap, _no_replicas)


def test_a_hosted_lane_member_on_another_checkpoint_is_not_listed() -> None:
    from tests.test_mesh_lanes import LANE, _lane_env

    table, _cfg = build_config({**_lane_env(), **_PROXY_ONLY})
    assert LANE.name not in S._status_proxied(table, _other_checkpoint_snapshot(), _no_replicas)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "known gap, to be filed: the pool of a hosted lane places members with "
        "compute_role_placement, which has no checkpoint gate, so a failed local "
        "lane fails over to a member serving ANOTHER checkpoint under the lane's name"
    ),
)
def test_a_hosted_lane_never_fails_over_to_another_checkpoint(monkeypatch, mesh_key) -> None:
    from tests.test_mesh_lanes import ORIN, _lane_env

    table, cfg = build_config({**_lane_env(), **_PROXY_ONLY})
    dialled = _embed(monkeypatch, table, cfg, _other_checkpoint_snapshot(), local_status=502)
    assert not any(url.startswith(ORIN) for url in dialled)


def test_a_decider_domain_is_listed_exactly_when_systemone_forwards_it(mesh_key) -> None:
    from tests.test_gateway_decider_mesh import _a_and_b, _Recorder, _systemone

    table, cfg = build_config({})
    snap = _a_and_b()
    listed = S._status_proxied(table, snap, None)
    for domain in (_GENERAL, "decider:triage"):
        rec = _Recorder()
        resp = _systemone(table, cfg, rec, snap, domain=domain)
        assert (domain in listed) == (resp.status == 200 and len(rec.calls) == 1)


def test_a_decider_domain_in_conflict_is_refused_and_not_listed(mesh_key) -> None:
    from tests.test_gateway_decider_mesh import (
        _ORIN_ENV,
        ORIN,
        SPARK2,
        STRANDS,
        _member,
        _Recorder,
        _snapshot,
        _systemone,
    )

    clashing = {
        "DECIDER_DOMAINS": "general=http://decider-general:8000",
        "DECIDER_DOMAIN_MODELS": f"general={STRANDS}",
    }
    snap = _snapshot(_member("orin", ORIN, _ORIN_ENV), _member("spark2", SPARK2, clashing))
    table, cfg = build_config({})
    rec = _Recorder()
    resp = _systemone(table, cfg, rec, snap, domain=_GENERAL)
    assert resp.status == 409
    assert _GENERAL not in S._status_proxied(table, snap, None)
