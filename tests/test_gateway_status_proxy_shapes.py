"""``proxied`` against the real request path, for every role on every built-in shape (#349).

A review of issue #349's fix found ``proxied`` listing a role because a mesh
member served it, while a request for that role on this box answered 404: the
listing did not apply the forwarder's own gate (the role must resolve to a
backend declared infeasible here, or be hosted here and pooled). These tests
walk every role that takes a plain request, on every built-in deployment
shape and profile, bare and with the compose template's default wiring, and
hold the listing to what ``handle_post`` really does:

* a listed role is dialled at the member, either at once or when the local
  backend answers 502 (a hosted role fails over), so ``admit`` is never true
  on a name nothing serves;
* a role dialled at the member at once is listed, so a proxy-only gateway is
  not held for capacity it has.

A hosted role that fails over to a member on ANOTHER checkpoint is forwarded
but deliberately not listed (the pool has no checkpoint gate; reported
separately), so "fails over" does not have to imply "listed".
"""

from __future__ import annotations

import json

import pytest

from lobes.gateway import server as S
from lobes.gateway._config import build_config
from lobes.gateway._mesh_routing import build_snapshot
from lobes.profiles.loader import resolve_profile
from lobes.profiles.shape_render import shape_env
from lobes.profiles.shapes import builtin_shape_names, resolve_shape
from lobes.roles import MEMBER_LANE_EXCLUDED_ROLES, ROLE_BACKEND
from tests.test_mesh_naming import _ann, _FakeRoster, _fp, _role
from tests.test_mesh_routing_wiring import _FakeUpstream

_MEMBER = "http://member-a"
_PROFILES = ("orin", "thor", "spark")
_PATHS = {"embedder": "/v1/embeddings", "reranker": "/v1/rerank"}
_CHAT = "/v1/chat/completions"
# What the compose template's gateway service wires by default.
_COMPOSE_DEFAULTS = {
    "MULTIMODAL_BASE_URL": "http://vllm-multimodal:8000",
    "HAND_BASE_URL": "http://vllm-hand:8000",
    "EMBED_URL": "http://vllm-embed:8000",
    "RERANK_URL": "http://vllm-rerank:8000",
}
_ROLES = tuple(r for r in ROLE_BACKEND if r not in MEMBER_LANE_EXCLUDED_ROLES)


def _envs() -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = [
        ("no env", {}),
        ("primary infeasible", {"PRIMARY_FEASIBLE": "false"}),
        (
            "primary infeasible, muse feasible",
            {"PRIMARY_FEASIBLE": "false", "MUSE_FEASIBLE": "true"},
        ),
    ]
    for shape in builtin_shape_names():
        for profile in _PROFILES:
            try:
                env = shape_env(resolve_shape(shape), resolve_profile(profile))
            except Exception:  # noqa: BLE001 - a shape a profile cannot render is not a case
                continue
            out.append((f"{shape}/{profile}", dict(env)))
            out.append((f"{shape}/{profile}+compose", {**_COMPOSE_DEFAULTS, **env}))
    return out


_ENVS = _envs()


def test_every_shape_and_profile_is_walked() -> None:
    """A shape a profile cannot render is skipped in ``_envs``; none is today."""
    rendered = len(_ENVS) - 3
    assert rendered == 2 * len(builtin_shape_names()) * len(_PROFILES)


def _snapshot(role: str, served_id: str | None):
    """One member verified for *role*, announcing *served_id* (its default when ``None``)."""
    fingerprint = _fp() if served_id is None else _fp(served_id=served_id)
    roster = _FakeRoster([("nameA", _MEMBER, 1.0)])
    announcements = {_MEMBER: _ann("nameA", _MEMBER, {role: _role(role, fingerprint=fingerprint)})}
    return build_snapshot(
        roster, announcements=announcements, verified_roles={_MEMBER: frozenset({role})}
    )


def _dials_member(table, cfg, snap, role: str, *, local_status: int) -> bool:
    """Does a plain POST for *role* reach the member when local backends answer *local_status*?"""
    dialled: list[str] = []

    def fake_open(backend, path, body, headers, **_kw):
        url = str(getattr(backend, "base_url", backend))
        dialled.append(url)
        return _FakeUpstream(200 if url.startswith(_MEMBER) else local_status, b'{"ok": 1}')

    body = {"model": role, "messages": [], "input": "x", "query": "q", "documents": ["a"]}
    S.handle_post(
        table,
        cfg,
        _PATHS.get(role, _CHAT),
        [("Authorization", "Bearer sk-caller")],
        json.dumps(body).encode(),
        fake_open,
        replica_snapshot=None,
        mesh_snapshot=snap,
    )
    return any(url.startswith(_MEMBER) for url in dialled)


def _local_checkpoint(table, role: str) -> str | None:
    backend = ROLE_BACKEND[role]
    return next((b.served_name for b in table.backends if b.name == backend), None)


def _cases(table, role: str):
    """The member's checkpoint: its default, and this box's own for the role when wired."""
    yield None
    local = _local_checkpoint(table, role)
    if local is not None:
        yield local


@pytest.mark.parametrize("label,env", _ENVS, ids=[label for label, _ in _ENVS])
def test_a_listed_role_is_really_forwarded(label: str, env: dict) -> None:
    table, cfg = build_config(env)
    unserved = []
    uncounted = []
    for role in _ROLES:
        for served_id in _cases(table, role):
            snap = _snapshot(role, served_id)
            listed = role in S._status_proxied(table, snap, None)
            at_once = _dials_member(table, cfg, snap, role, local_status=200)
            on_failure = _dials_member(table, cfg, snap, role, local_status=502)
            if listed and not (at_once or on_failure):
                unserved.append((role, served_id))
            if at_once and not listed:
                uncounted.append((role, served_id))
    assert unserved == [], f"{label}: listed in proxied, but no request reaches the member"
    assert uncounted == [], f"{label}: forwarded to the member at once, but not listed"


def test_the_walk_is_not_vacuous() -> None:
    """Across the shapes, some role is listed and some member-served role is not."""
    listed = unlisted = 0
    for _label, env in _ENVS:
        table, _cfg = build_config(env)
        for role in _ROLES:
            if role in S._status_proxied(table, _snapshot(role, None), None):
                listed += 1
            else:
                unlisted += 1
    assert listed > 20
    assert unlisted > 20


def test_a_role_that_is_only_unwired_is_not_listed() -> None:
    """The reviewed case: muse is feasible but not wired; a request for it answers 404."""
    table, cfg = build_config({"PRIMARY_FEASIBLE": "false", "MUSE_FEASIBLE": "true"})
    snap = _snapshot("muse", None)
    assert "muse" not in S._status_proxied(table, snap, None)
    assert not _dials_member(table, cfg, snap, "muse", local_status=200)


def test_a_hosted_role_counts_only_a_member_on_its_own_checkpoint() -> None:
    """Hosted cortex: a member on another checkpoint is not this role's capacity."""
    table, _cfg = build_config({})
    own = _local_checkpoint(table, "cortex")
    assert own is not None
    assert "cortex" in S._status_proxied(table, _snapshot("cortex", own), None)
    assert "cortex" not in S._status_proxied(table, _snapshot("cortex", "other/checkpoint"), None)
