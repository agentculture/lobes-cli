"""The contract-test MATRIX for the reference deployment shapes (mesh-brain t4, issue #112).

One systematic, DATA-DRIVEN enumeration of every (built-in shape, dropped core
role) cell — derived from the shipped shape TOMLs' ``hosts`` lists themselves
(:func:`lobes.profiles.shapes.builtin_shape_names`), so a future built-in shape
is covered automatically the moment its TOML lands. Today the cells are:

* ``spark-lobe``  drops ``senses``            (the Gemma gear lives on a peer);
* ``thor-lobe``   drops ``cortex``            (the Qwen primary lives on a peer);
* ``thor-muse``   drops BOTH heavies (``cortex`` AND ``senses``) — its generate
  lane is the opt-in 31B ``muse`` lobe;
* ``orin-small``  drops BOTH heavies (``cortex`` AND ``senses``) — its generate
  lane is the opt-in 4B ``minor`` gear;
* ``spark-innereye`` drops ``cortex`` only (the Qwen primary lives on a peer)
  and hosts the ``innereye`` ComfyUI tenant. Since issue #82's t9 wired the
  gateway's ``INNEREYE_BASE_URL`` reader and the ``/v1/render`` facade behind
  it, that tenant is genuinely reachable: its cells assert hosted, declared in
  the env, ``feasible: true`` — and still ABSENT from ``/v1/models``, because
  it is PATH-routed, not an id a caller may name in a ``model`` field (see
  ``_PATH_ROUTED_ROLES``, and ``_HOSTED_BUT_UNWIRED_ROLES``, now empty);
* ``machine-as-brain`` drops no DEFAULT role; since the opt-in core ``muse``
  lobe landed it contributes exactly one cell (``muse`` — like every shape
  that doesn't host it), while its default path stays regression-pinned by the
  golden suites (see below).

For EVERY cell, the honesty contract shipped by #110/#113-t5 and extended by
mesh-brain t3 is asserted in full:

1. **capabilities** — the gateway payload (``GET /capabilities``) and the CLI's
   offline registry (``lobes capabilities``) BOTH flag the dropped role
   ``feasible: false`` (present and marked, never hidden);
2. **GET /v1/models** — the dropped role's model id is omitted, even with every
   wired backend reporting ready;
3. **requests** — EVERY alias that maps to the dropped role (its role-identity
   name, its capability tier, and the back-compat synonym — derived from
   :data:`lobes.catalog.TIER_ROLE`, never hand-listed) 404s ``role_infeasible``
   without dialing any backend. RETIRED (t14): the operator-declared
   ``<PREFIX>_PEER_ORIGIN`` env knob this used to check no longer feeds the
   referral at all — ``build_config`` never populates ``table.peer_origins``
   from it any more, and the two ``peers=True`` cells below now assert the
   knob is INERT (no ``hosted_by`` anywhere) rather than that it works. The
   mesh RoutingSnapshot (t13) is the referral source now — see
   ``tests/test_peer_referral.py`` for that mechanism, proven directly
   against ``S._feasibility_response``/``S._mesh_referral_origin`` rather
   than through this whole-shape-env matrix (a verified mesh member is
   PLACED by the peer-only pool before a referral 404 is ever built, so no
   cell here can observe a mesh referral end to end through ``handle_post``).

The per-shape suites that predate this matrix (``tests/test_dropped_lobe_honesty.py``
for spark-lobe/thor-lobe, ``tests/test_peer_referral.py`` for spark-lobe's
referrals) stay as-is; this module's job is that no cell — orin-small's two
drops especially — is covered only by analogy.

**The machine-as-brain default-path regression** rides on the golden suites
(all run unconditionally in CI's ``test`` job — ``.github/workflows/tests.yml``
runs the full pytest suite):

* ``tests/test_shape_goldens.py::test_machine_as_brain_is_byte_identical_to_profile_golden``
  byte-diffs the identity shape against the pre-shape per-card goldens;
* ``tests/test_profile_goldens.py`` byte-diffs ``tests/goldens/<card>.env`` +
  ``template-defaults.env``;
* ``tests/test_shape_goldens.py::test_shape_golden_byte_for_byte`` byte-diffs
  every (shape, card) golden under ``tests/goldens/shapes/``;
* ``tests/test_init_shape.py::test_bare_init_env_equals_explicit_machine_as_brain_shape``
  pins the bare-init path to the identity shape.

This module adds the one golden-adjacent guard those suites cannot express:
the t1 full-native reclaim VALUES pinned as explicit assertions against the
golden FILES (not just golden-file equality), so a future golden regeneration
cannot silently lower them.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from lobes.catalog import TIER_ROLE
from lobes.gateway import server as S
from lobes.gateway._config import FEASIBLE_ENV, build_config
from lobes.gateway._routing import list_models_payload
from lobes.profiles.loader import resolve_profile
from lobes.profiles.schema import ROLES as CORE_ROLES
from lobes.profiles.shapes import (
    OPT_IN_CORE_ROLES,
    Shape,
    builtin_shape_names,
    resolve_shape,
)
from lobes.roles import ROLE_BACKEND, ROLES, build_role_registry, role_registry_from_env

_GATEWAY_URL = "http://localhost:8000"

# One distinct model id per core role, plus the opt-in minor gear — distinct so
# an omission/leak on /v1/models is attributable to exactly one role.
_MODEL_ID: dict[str, str] = {
    "cortex": "sakamakismile/Qwen3.6-27B-Text-NVFP4-MTP",
    "senses": "coolthor/gemma-4-12B-it-NVFP4A16",
    "muse": "nvidia/Gemma-4-31B-IT-NVFP4",
    "worker": "unsloth/Qwen3.6-35B-A3B-NVFP4",
    "associate": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
    "hand": "LiquidAI/LFM2.5-1.2B-Instruct",
    "embedder": "Qwen/Qwen3-Embedding-0.6B",
    "reranker": "Qwen/Qwen3-Reranker-0.6B",
}
_MINOR_ID = "Qwen/Qwen3.5-4B"

# `innereye` (issue #82) has no entry in _MODEL_ID above because it is not a
# vLLM lane and has no operator-chosen served name: the role's model string is
# the pinned ComfyUI RELEASE, fixed in lobes.roles, not an env knob. Mirrored
# here (rather than imported) for the same reason every other id above is
# spelled out: the matrix asserts against a literal so a silent change to the
# constant shows up as a failing cell.
_INNEREYE_ID = "comfyanonymous/ComfyUI-0.33.2"

# role -> the (url_key, name_key) env pair that WIRES its gateway backend —
# mirrors the gateway service's environment block in the fleet compose template
# (and _config.build_config's _optional_backend keys).
#
# `innereye` is the one core role whose pair has NO served-name half (hence the
# `str | None`): it is a ComfyUI container, not a vLLM lane, so
# shape_render.EXTRA_ENV emits a bare `INNEREYE_BASE_URL` and nothing else (see
# the rendered tests/goldens/shapes/spark-innereye__*.env). `build_config` READS
# that key since issue #82's t9 (an `_optional_backend` like every sibling), so
# a shape that hosts innereye now wires a real backend and advertises the role
# feasible — advertised AND reachable, which is the only honest pairing (#92).
_WIRE_ENV: dict[str, tuple[str, str | None]] = {
    "cortex": ("PRIMARY_URL", "PRIMARY_SERVED_NAME"),
    "senses": ("MULTIMODAL_BASE_URL", "MULTIMODAL_SERVED_NAME"),
    "muse": ("MUSE_BASE_URL", "MUSE_SERVED_NAME"),
    "worker": ("WORKER_BASE_URL", "WORKER_SERVED_NAME"),
    "associate": ("ASSOCIATE_BASE_URL", "ASSOCIATE_SERVED_NAME"),
    "hand": ("HAND_BASE_URL", "HAND_SERVED_NAME"),
    "embedder": ("EMBED_URL", "EMBED_SERVED_NAME"),
    "reranker": ("RERANK_URL", "RERANK_SERVED_NAME"),
    "innereye": ("INNEREYE_BASE_URL", None),
}

# Core roles a shape can HOST while the gateway still, honestly, advertises
# them infeasible.
#
# EMPTY since issue #82's t9. `innereye` was the set's only member: its
# `INNEREYE_BASE_URL` was a rendered-but-unread key, so a box on an
# innereye-hosting shape declared the tenant in its env and advertised
# `feasible: false` — honest in the strict direction (#92), but not yet
# reachable. t9 added the gateway's `_optional_backend` reader for that key
# and the /v1/render facade behind it, so an innereye-hosting shape now wires
# a real backend and the role reads feasible like every other hosted one. The
# set is kept (rather than deleted) because it is the honest landing place for
# the NEXT hosted-but-unreachable role, and because the assertion structure
# below is what proves the shrink actually happened.
#
# Note it never shrinks by relaxation: a cell asserting a hosted role is
# feasible must never be weakened to make a failing cell pass.
_HOSTED_BUT_UNWIRED_ROLES: frozenset[str] = frozenset()

# Hosted core roles that are NOT OpenAI-addressable models, so their id is
# absent from GET /v1/models even when the lane is wired, feasible and ready.
# `innereye` is a ComfyUI tenant fronted by a PATH family (/v1/render) exactly
# as the audio overlay is — /v1/models is the set of ids a caller may put in a
# `model` field, and this is not one of them (see
# lobes.gateway._routing.model_routed_backends).
# `decider` (orin-decision-models t9) is the second: its facade is POST
# /v1/systemone, selected by the X-Lobes-Model header, never a `model` field.
_PATH_ROUTED_ROLES: frozenset[str] = frozenset({"innereye", "decider"})


def _peer_origin(role: str) -> str:
    """A distinct, operator-declared peer origin per role (never derived, #92)."""
    return f"http://peer-of-{role}.local:8001"


def _dropped_core_roles(shape: Shape) -> tuple[str, ...]:
    """The core roles this shape does NOT host — the matrix's cell source."""
    return tuple(role for role in CORE_ROLES if not shape.hosts_role(role))


def _aliases(role: str) -> tuple[str, ...]:
    """EVERY alias that maps to ``role``'s backend, derived from TIER_ROLE.

    For cortex: ``cortex``/``main``/``hard``; for senses:
    ``senses``/``multimodal``/``normal``. Derived (not hand-listed) so a new
    alias in the catalog is covered here automatically.
    """
    backend = ROLE_BACKEND[role]
    return tuple(sorted(alias for alias, be in TIER_ROLE.items() if be == backend))


# The matrix itself: every (built-in shape, dropped core role) cell, derived
# from the shipped shape data. A future built-in shape's drops land here with
# zero edits to this module.
# Only roles that are actually addressable on /v1/chat/completions belong in
# this matrix. The end-to-end cell POSTs `model=<role>` there and expects the
# honest `role_infeasible`; for a POOLING or AUDIO role that is the wrong
# expectation, because such a role is not a chat model at all and
# `model_not_found` is the correct answer whether it is hosted or not.
#
# This mattered from 2026-08-26: `orin-associate` is the FIRST built-in shape
# to drop `embedder`/`reranker`, so the blanket expectation had never been
# exercised on a non-generate role before. Derived from TIER_ROLE rather than
# hardcoded, so a future generate role joins the matrix with no edit here.
_GENERATE_BACKENDS = frozenset(TIER_ROLE.values())


def _is_generate_role(role: str) -> bool:
    return ROLE_BACKEND.get(role, role) in _GENERATE_BACKENDS


CELLS: tuple[tuple[str, str], ...] = tuple(
    (shape_name, role)
    for shape_name in builtin_shape_names()
    for role in _dropped_core_roles(resolve_shape(shape_name))
    if _is_generate_role(role)
)

# Cells whose dropped role has generate-lane aliases (all of today's cells —
# only cortex/senses are droppable heavies with TIER_ROLE aliases).
ALIAS_CELLS: tuple[tuple[str, str, str], ...] = tuple(
    (shape_name, role, alias) for shape_name, role in CELLS for alias in _aliases(role)
)

_CELL_IDS = [f"{shape}--{role}" for shape, role in CELLS]
_ALIAS_CELL_IDS = [f"{shape}--{role}--{alias}" for shape, role, alias in ALIAS_CELLS]


def test_matrix_enumerates_the_documented_reference_cells() -> None:
    """The derived matrix IS the documented one — the explicit enumeration.

    spark-lobe and orin-cortex drop senses; thor-lobe and orin-lobe drop
    cortex; thor-muse and orin-small drop BOTH heavies; every shape that
    doesn't host the opt-in muse lobe
    (all but thor-muse) contributes a muse cell too. `worker` — the second
    opt-in core role (thor-worker-lobe plan) — joined `muse` in
    OPT_IN_CORE_ROLES with NO hosting shape built yet, so EVERY shape
    (including thor-muse) contributes a worker cell too. `associate` — the
    THIRD opt-in core role (lightning-on-orin plan t6) — is in the same
    position: no built-in shape hosts it yet (that is t9), so EVERY shape
    contributes an associate cell. If this fails
    because a NEW built-in shape landed: the parametrized cell tests below
    already cover it — just extend this documented set to match its declared
    drops.
    """
    assert set(CELLS) == {
        # gateway-only (mesh-brain-join t5) is the consumer-only member: it
        # hosts NOTHING, so it drops every generate role and contributes a
        # cell for each — every alias 404s role_infeasible dialing nothing
        # (the cell tests below prove it), and the relaxed order_backends
        # invariant keeps no local lane from owning the request.
        ("gateway-only", "cortex"),
        ("gateway-only", "senses"),
        ("gateway-only", "muse"),
        ("gateway-only", "worker"),
        ("gateway-only", "associate"),
        ("gateway-only", "hand"),
        ("machine-as-brain", "muse"),
        ("machine-as-brain", "worker"),
        ("machine-as-brain", "associate"),
        # orin-associate — the THIRD opt-in core role's own hosting shape
        # (lightning-on-orin plan t9) — hosts `associate` (Lightning, the
        # llama.cpp cortex's sm_87 sibling) and drops BOTH heavy defaults
        # (cortex, senses) to a peer, plus muse and worker (neither hosted
        # here), mirroring thor-muse's/thor-worker's four-cell shape.
        ("orin-associate", "cortex"),
        ("orin-associate", "senses"),
        ("orin-associate", "muse"),
        ("orin-associate", "worker"),
        # orin-associate is the SOLO shape (operator decision 2026-08-26): it
        # hosts `associate` alone, so it is the first built-in shape to drop
        # `hand` -- until now hosted by every shape as the pressure-policy
        # servable floor. A box on this shape has NO floor: under swap/iowait
        # pressure it sheds 429 with nothing to degrade to.
        ("orin-associate", "hand"),
        # orin-cortex is orin-lobe with the heavies swapped: it hosts cortex
        # (on the llama.cpp lane) and drops senses to a peer, so it contributes
        # a senses cell where orin-lobe contributes a cortex one.
        ("orin-cortex", "senses"),
        ("orin-cortex", "muse"),
        ("orin-cortex", "worker"),
        ("orin-cortex", "associate"),
        # orin-lobe is thor-lobe's sm_87 sibling: it hosts senses and drops
        # cortex (which the orin CARD also declares infeasible — NVFP4 W4A4
        # needs Blackwell), so it contributes the same three cells thor-lobe
        # does.
        ("orin-lobe", "cortex"),
        ("orin-lobe", "muse"),
        ("orin-lobe", "worker"),
        ("orin-lobe", "associate"),
        # orin-embed (orin-embedding-specialist t14) hosts only the pooling
        # gears + specialist embed lanes: it drops every generate role.
        ("orin-embed", "cortex"),
        ("orin-embed", "senses"),
        ("orin-embed", "muse"),
        ("orin-embed", "worker"),
        ("orin-embed", "associate"),
        ("orin-embed", "hand"),
        # orin-decider (orin-decision-models t9) is orin-embed plus the
        # decider: it drops the same six generate roles.
        ("orin-decider", "cortex"),
        ("orin-decider", "senses"),
        ("orin-decider", "muse"),
        ("orin-decider", "worker"),
        ("orin-decider", "associate"),
        ("orin-decider", "hand"),
        # orin-decider-nemotron: the same shape with another decider checkpoint.
        ("orin-decider-nemotron", "cortex"),
        ("orin-decider-nemotron", "senses"),
        ("orin-decider-nemotron", "muse"),
        ("orin-decider-nemotron", "worker"),
        ("orin-decider-nemotron", "associate"),
        ("orin-decider-nemotron", "hand"),
        ("orin-small", "cortex"),
        ("orin-small", "senses"),
        ("orin-small", "muse"),
        ("orin-small", "worker"),
        ("orin-small", "associate"),
        # spark-innereye (issue #268, plan innereye-lobes-hosts-comfyui, t1)
        # is the "way out" the GB10 card's [[exclusive_roles]] group names: it
        # hosts the opt-in `innereye` ComfyUI tenant and drops `cortex` to a
        # peer, because decision c41 forbids the two co-residing on a
        # unified-memory card. It keeps `senses`, so — unlike thor-muse /
        # thor-worker / orin-small — it drops exactly ONE default heavy, plus
        # the three opt-in core generate roles it does not host. `innereye`
        # itself contributes NO cell: it is not a generate role (it is absent
        # from TIER_ROLE, so _is_generate_role filters it), and on this shape
        # it is HOSTED anyway — and, since t9 wired the gateway reader, hosted
        # AND feasible (see _HOSTED_BUT_UNWIRED_ROLES, now empty).
        ("spark-innereye", "cortex"),
        ("spark-innereye", "muse"),
        ("spark-innereye", "worker"),
        ("spark-innereye", "associate"),
        ("spark-lobe", "senses"),
        ("spark-lobe", "muse"),
        ("spark-lobe", "worker"),
        ("spark-lobe", "associate"),
        ("thor-lobe", "cortex"),
        ("thor-lobe", "muse"),
        ("thor-lobe", "worker"),
        ("thor-lobe", "associate"),
        ("thor-muse", "cortex"),
        ("thor-muse", "senses"),
        ("thor-muse", "worker"),
        ("thor-muse", "associate"),
        # thor-worker hosts the opt-in `worker` lobe and drops BOTH heavy
        # defaults AND muse (the mesh moved off muse to worker) — three cells.
        ("thor-worker", "cortex"),
        ("thor-worker", "senses"),
        ("thor-worker", "muse"),
        ("thor-worker", "associate"),
    }
    # machine-as-brain contributes ONLY the opt-in-core cells (muse, worker)
    # — never a default-role drop (its default path is golden-pinned instead).
    assert all(
        role in ("muse", "worker", "associate")
        for shape, role in CELLS
        if shape == "machine-as-brain"
    )


def _gateway_env(shape: Shape, *, peers: bool = False) -> dict[str, str]:
    """The gateway env a rendered ``shape`` produces, per the #110 conventions.

    A hosted core role's backend is wired (its ``*_URL``/``*_SERVED_NAME``
    pair); a dropped role renders ONLY its ``<PREFIX>_FEASIBLE=false`` marker
    and stays unwired — the realistic "the container is simply not on this box"
    shape (the primary is the exception: ``build_config`` wires it
    unconditionally, so a dropped cortex is wired-but-infeasible, exactly as on
    a real thor-lobe/orin-small box).

    ``peers=True`` used to add the opt-in mesh-brain t3 referral config — one
    distinct ``<PREFIX>_PEER_ORIGIN`` per dropped role. That env channel is
    RETIRED (t14): ``build_config`` no longer reads it at all (the mesh
    RoutingSnapshot, t13, is the referral source now — see
    ``tests/test_peer_referral.py`` for that mechanism, unit-tested directly
    against ``S._feasibility_response``/``S._mesh_referral_origin`` rather
    than through this matrix's whole-shape env). ``peers`` is kept as a
    parameter, still setting the (now-inert) knob, so the two tests below can
    prove the retirement — that the knob does nothing — without duplicating
    ``_gateway_env`` for that one purpose.
    """
    env: dict[str, str] = {
        # build_config wires the primary unconditionally; give it its real id
        # so the wired-but-infeasible dropped-cortex case is faithfully shaped.
        "PRIMARY_URL": "http://vllm-primary:8000",
        "PRIMARY_SERVED_NAME": _MODEL_ID["cortex"],
    }
    for role in CORE_ROLES:
        backend = ROLE_BACKEND[role]
        if shape.hosts_role(role):
            if role == "decider":
                # Verbatim from shape_render.decider_domains_env (and the
                # orin-decider goldens): one domain map, no served-name key.
                env["DECIDER_DOMAINS"] = "general=http://decider-general:8000"
                continue
            url_key, name_key = _WIRE_ENV[role]
            if name_key is None:
                # innereye: the rendered key, verbatim from shape_render's
                # EXTRA_ENV (and the spark-innereye goldens) — a ComfyUI
                # origin, not a `vllm-*` service, and no served name.
                env[url_key] = "http://comfyui:8188"
            else:
                env[url_key] = f"http://vllm-{backend}:8000"
                env[name_key] = _MODEL_ID[role]
        else:
            # A non-hosted OPT-IN core role (muse) renders NO marker on a
            # silent card (see shape_render.compose_profile) — the gateway's
            # OPT_IN_BACKENDS unwired-by-default rule makes it infeasible
            # anyway, and THAT is the realistic stale/silent-card shape this
            # matrix must prove honest.
            if role not in OPT_IN_CORE_ROLES:
                env[FEASIBLE_ENV[backend]] = "false"
            if peers:
                env[f"{backend.upper()}_PEER_ORIGIN"] = _peer_origin(role)
    if shape.hosts_role("minor"):
        env["MINOR_BASE_URL"] = "http://vllm-minor:8000"
        env["MINOR_SERVED_NAME"] = _MINOR_ID
    return env


class _FakeUpstream:
    def __init__(self, status: int = 200, body: bytes = b'{"ok":1}') -> None:
        self.status = status
        self.headers = [("Content-Type", "application/json")]
        self._body = body

    def read_all(self) -> bytes:
        return self._body

    def read(self, _n: int) -> bytes:
        data, self._body = self._body, b""
        return data

    def close(self) -> None:
        pass


def _opener():
    """An ``open_upstream`` stub recording every backend it is asked to dial."""
    calls: list[str] = []

    def opener(backend, path, body, headers, *, connect_timeout, read_timeout):
        calls.append(backend.name)
        return _FakeUpstream()

    return opener, calls


def _post(table, cfg, model: str, path: str = "/v1/chat/completions"):
    opener, calls = _opener()
    resp = S.handle_post(table, cfg, path, [], json.dumps({"model": model}).encode(), opener)
    return resp, calls


def _all_ready(table) -> dict[str, bool]:
    """A readiness snapshot calling every WIRED backend healthy — the worst case
    for honesty: even then a dropped role must never be advertised."""
    return {backend.name: True for backend in table.backends}


# ============================================================================
# Cell assertion 1 — capabilities flag the dropped role, on BOTH surfaces
# ============================================================================


@pytest.mark.parametrize("shape_name,role", CELLS, ids=_CELL_IDS)
def test_cell_capabilities_flag_dropped_role_on_gateway_and_cli(shape_name: str, role: str) -> None:
    shape = resolve_shape(shape_name)
    env = _gateway_env(shape)
    table, cfg = build_config(env)
    # The gateway's GET /capabilities payload: present, marked — never hidden.
    payload = S.capabilities_payload(table, cfg, env=env, gateway_url=_GATEWAY_URL)
    assert set(payload) == set(ROLES)
    assert payload[role]["feasible"] is False
    assert payload[role]["ready"] is False
    assert payload[role]["model"]  # still NAMES what would have served it
    # Every hosted core role is unaffected (audio roles are always feasible) —
    # except any hosted-but-unwired one, which is asserted infeasible on
    # purpose (see _HOSTED_BUT_UNWIRED_ROLES, empty since t9 wired innereye).
    for hosted in CORE_ROLES:
        if not shape.hosts_role(hosted):
            continue
        if hosted in _HOSTED_BUT_UNWIRED_ROLES:
            assert payload[hosted]["feasible"] is False, hosted
            assert payload[hosted]["ready"] is False, hosted
            # ...and no endpoint is published for it, so no caller can be
            # pointed at a lane that does not exist.
            assert payload[hosted]["endpoint"] == "", hosted
            continue
        assert payload[hosted]["feasible"] is True, hosted
    # The CLI's offline registry (`lobes capabilities`) agrees, role for role.
    gateway_registry = build_role_registry(table, cfg, env=env, gateway_url=_GATEWAY_URL)
    cli_registry = role_registry_from_env(env, gateway_url=_GATEWAY_URL)
    for r in ROLES:
        assert cli_registry[r].feasible == gateway_registry[r].feasible, r
    assert cli_registry[role].feasible is False


# ============================================================================
# Cell assertion 2 — GET /v1/models omits the dropped role
# ============================================================================


@pytest.mark.parametrize("shape_name,role", CELLS, ids=_CELL_IDS)
def test_cell_v1_models_omits_dropped_role(shape_name: str, role: str) -> None:
    shape = resolve_shape(shape_name)
    table, _cfg = build_config(_gateway_env(shape))
    ids = {e["id"] for e in list_models_payload(table, _all_ready(table))["data"]}
    assert _MODEL_ID[role] not in ids
    # Every hosted core role's id IS advertised...
    for hosted in CORE_ROLES:
        if hosted in _HOSTED_BUT_UNWIRED_ROLES or hosted in _PATH_ROUTED_ROLES:
            continue
        if shape.hosts_role(hosted):
            assert _MODEL_ID[hosted] in ids, hosted
    # ...and the PATH-routed tenant is NOT, wired or not: /v1/models is the list
    # of ids a caller may put in a `model` field, and innereye is not an
    # OpenAI chat/pooling model at all — its facade is POST /v1/render.
    if shape.hosts_role("innereye"):
        assert _INNEREYE_ID not in ids


# ============================================================================
# Cell assertion 3 — every alias 404s role_infeasible; referral when declared
# ============================================================================


@pytest.mark.parametrize("shape_name,role,alias", ALIAS_CELLS, ids=_ALIAS_CELL_IDS)
def test_cell_every_alias_404s_role_infeasible_dialing_nothing(
    shape_name: str, role: str, alias: str
) -> None:
    table, cfg = build_config(_gateway_env(resolve_shape(shape_name)))
    resp, calls = _post(table, cfg, alias)
    assert resp.status == 404
    assert calls == []  # never dialed ANY backend — no silent re-route
    body = json.loads(resp.body)
    assert body["error"]["type"] == "role_infeasible"
    assert body["error"]["code"] == "role_infeasible"
    assert alias in body["error"]["message"]
    assert "hosted_by" not in body["error"]  # no peer declared -> no referral


@pytest.mark.parametrize("shape_name,role,alias", ALIAS_CELLS, ids=_ALIAS_CELL_IDS)
def test_cell_404_ignores_the_retired_peer_origin_env_knob(
    shape_name: str, role: str, alias: str
) -> None:
    # Retired (t14): the <PREFIX>_PEER_ORIGIN env knob this cell used to
    # declare is no longer read by build_config at all — the 404 stays
    # byte-identical to the no-peer-config case (test_cell_every_alias_404s_
    # role_infeasible_dialing_nothing above), never a referral. The mesh
    # RoutingSnapshot (t13) is the referral source now — see
    # tests/test_peer_referral.py for that mechanism, unit-tested against
    # S._feasibility_response/S._mesh_referral_origin directly (a verified
    # mesh member for a dropped role is PLACED by the peer-only pool before
    # a referral 404 is ever built, so no shape-matrix cell here can observe
    # the mesh referral end to end through handle_post).
    table, cfg = build_config(_gateway_env(resolve_shape(shape_name), peers=True))
    resp, calls = _post(table, cfg, alias)
    assert resp.status == 404
    assert calls == []
    body = json.loads(resp.body)
    assert body["error"]["type"] == "role_infeasible"
    assert "hosted_by" not in body["error"]


@pytest.mark.parametrize("shape_name,role", CELLS, ids=_CELL_IDS)
def test_cell_capabilities_ignores_the_retired_peer_origin_env_knob(
    shape_name: str, role: str
) -> None:
    # Retired (t14): /capabilities' own hosted_by annotation
    # (lobes.roles.annotate_peer_referrals) still reads only
    # table.peer_origins, which build_config never populates any more — so
    # the (now-inert) env knob leaves the payload exactly as if it were
    # never set, on every cell.
    shape = resolve_shape(shape_name)
    env = _gateway_env(shape, peers=True)
    table, cfg = build_config(env)
    payload = S.capabilities_payload(table, cfg, env=env, gateway_url=_GATEWAY_URL)
    assert "hosted_by" not in payload[role]
    assert payload[role]["feasible"] is False
    for hosted in ROLES:
        assert "hosted_by" not in payload[hosted], hosted


@pytest.mark.parametrize("shape_name,role", CELLS, ids=_CELL_IDS)
def test_cell_concrete_model_id_is_never_served_4xx_without_a_dial(
    shape_name: str, role: str
) -> None:
    """The dropped role's CONCRETE served id also 4xxes, wired or not.

    A dropped role whose backend is still wired (cortex — the primary is wired
    unconditionally) 404s ``role_infeasible``; one whose backend is absent
    (senses) was never advertised, so its id 404s ``model_not_found``. Either
    way: an honest 4xx, no backend dialed, never a 200 from a different gear.
    """
    table, cfg = build_config(_gateway_env(resolve_shape(shape_name)))
    resp, calls = _post(table, cfg, _MODEL_ID[role])
    assert resp.status == 404
    assert calls == []
    wired = any(b.name == ROLE_BACKEND[role] for b in table.backends)
    expected_type = "role_infeasible" if wired else "model_not_found"
    assert json.loads(resp.body)["error"]["type"] == expected_type


# ============================================================================
# The hosted lanes stay live on every shape (the gate is per-role, not global)
# ============================================================================


@pytest.mark.parametrize("shape_name", sorted({shape for shape, _ in CELLS}))
def test_hosted_generate_lane_still_routes_on_every_mesh_shape(shape_name: str) -> None:
    """Whatever generate gear a shape hosts still answers: cortex on spark-lobe,
    senses on thor-lobe, and `hand` — which every shape BUT gateway-only hosts —
    under all three of its tier spellings (gateway-only hosts nothing, so it
    early-returns below: the consumer-only member's contract is the cell tests)."""
    shape = resolve_shape(shape_name)
    table, cfg = build_config(_gateway_env(shape))
    expected: list[tuple[str, str]] = []
    if shape.hosts_role("cortex"):
        expected += [("cortex", "primary"), ("main", "primary"), ("hard", "primary")]
    if shape.hosts_role("senses"):
        expected += [
            ("senses", "multimodal"),
            ("multimodal", "multimodal"),
            ("normal", "multimodal"),
        ]
    if shape.hosts_role("muse"):
        expected += [("muse", "muse")]
    if shape.hosts_role("worker"):
        expected += [("worker", "worker")]
    if shape.hosts_role("associate"):
        # The tenth role (lightning-on-orin, t6): its role name IS its
        # backend/tier name, like muse and worker.
        expected += [("associate", "associate")]
    if shape.hosts_role("hand"):
        # All three spellings land on the `hand` backend: `hand` is the role
        # name, `minor`/`cheap` are the back-compat tier names it inherited when
        # it replaced Qwen3.5-4B in that slot.
        expected += [("hand", "hand"), ("minor", "hand"), ("cheap", "hand")]
    # NOTE: `shape.hosts_role("minor")` is deliberately NOT checked here. The
    # opt-in `minor` GEAR (the 4B, hosted by orin-small) is no longer what the
    # `minor` TIER resolves to — that alias belongs to `hand` now. The 4B gear
    # remains addressable by its explicit model id, exactly like the legacy 14B
    # `middle` gear, so there is no alias of its own left to assert.
    if not expected:
        # gateway-only (mesh-brain-join t5) hosts NO generate lane at all —
        # the consumer-only member. This test is vacuous for it by design;
        # its contract is the flip side, proven per-cell above: every alias
        # 404s role_infeasible dialing nothing, and the relaxed order_backends
        # invariant keeps no local lane from owning the request.
        return
    for alias, backend in expected:
        resp, calls = _post(table, cfg, alias)
        assert resp.status == 200, (shape_name, alias)
        assert calls == [backend], (shape_name, alias)


@pytest.mark.parametrize("shape_name", sorted({shape for shape, _ in CELLS}))
def test_hosted_pooling_lanes_still_route_on_every_mesh_shape(shape_name: str) -> None:
    shape = resolve_shape(shape_name)
    table, cfg = build_config(_gateway_env(shape))
    if shape.hosts_role("embedder"):
        resp, calls = _post(table, cfg, _MODEL_ID["embedder"], path="/v1/embeddings")
        assert (resp.status, calls) == (200, ["embed"]), shape_name
    if shape.hosts_role("reranker"):
        resp, calls = _post(table, cfg, _MODEL_ID["reranker"], path="/v1/rerank")
        assert (resp.status, calls) == (200, ["rerank"]), shape_name


def test_orin_small_unspecified_model_404s_the_infeasible_default_honestly() -> None:
    """On orin-small the gateway's default model is still the (dropped) cortex id,
    so a request with NO model field 404s ``role_infeasible`` — honest, and by
    design: silently answering the default identity with the 4B minor would be
    exactly the #91/#92 "answered by a model you did not ask for" violation.
    The retired PEER_ORIGIN env knob (t14) no longer carries a referral —
    build_config never reads it — so the 404 stays referral-free even when it
    is declared."""
    table, cfg = build_config(_gateway_env(resolve_shape("orin-small"), peers=True))
    opener, calls = _opener()
    resp = S.handle_post(table, cfg, "/v1/chat/completions", [], b"{}", opener)
    assert resp.status == 404
    assert calls == []
    body = json.loads(resp.body)
    assert body["error"]["type"] == "role_infeasible"
    assert "hosted_by" not in body["error"]


# ============================================================================
# Loopback — the real HTTP gateway, one server per cell, no outbound ever
# ============================================================================


@pytest.mark.parametrize("shape_name,role", CELLS, ids=_CELL_IDS)
def test_cell_end_to_end_over_real_http(shape_name: str, role: str, monkeypatch) -> None:
    """GET /capabilities flags + refers, GET /v1/models omits, POST 404s with the
    referral — through a real ThreadingHTTPServer, with ``open_upstream`` (the
    gateway's ONLY outbound seam) replaced by a tripwire."""
    env = _gateway_env(resolve_shape(shape_name), peers=True)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    outbound: list[str] = []

    def no_outbound(backend, *a, **k):
        outbound.append(backend.base_url)
        raise AssertionError(f"gateway opened an outbound connection to {backend.base_url}")

    monkeypatch.setattr(S, "open_upstream", no_outbound)
    table, cfg = build_config(env)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), S._make_handler(table, cfg))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address
    base = f"http://{host}:{port}"
    try:
        with urllib.request.urlopen(base + "/capabilities", timeout=5) as r:
            payload = json.load(r)
        assert payload[role]["feasible"] is False
        # Retired (t14): the declared PEER_ORIGIN env knob no longer feeds
        # either honesty surface — build_config never populates
        # table.peer_origins from it any more.
        assert "hosted_by" not in payload[role]

        with urllib.request.urlopen(base + "/v1/models", timeout=5) as r:
            ids = {e["id"] for e in json.load(r)["data"]}
        assert _MODEL_ID[role] not in ids

        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps({"model": role, "messages": []}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req, timeout=5)
        assert exc.value.code == 404
        body = json.loads(exc.value.read())
        assert body["error"]["type"] == "role_infeasible"
        assert "hosted_by" not in body["error"]
        assert outbound == []  # answered locally, never forwarded (issue #115)
    finally:
        httpd.shutdown()
        httpd.server_close()


# ============================================================================
# t1 pinned regressions — the full-native reclaim values, asserted against the
# golden FILES so a future golden regeneration cannot silently lower them
# ============================================================================

_SHAPES_GOLDENS_DIR = Path(__file__).resolve().parent / "goldens" / "shapes"


def _golden_env(name: str) -> dict[str, str]:
    text = (_SHAPES_GOLDENS_DIR / f"{name}.env").read_text(encoding="utf-8")
    return dict(line.split("=", 1) for line in text.splitlines() if line)


def test_spark_lobe_golden_pins_cortex_full_native_reclaim() -> None:
    """spark-lobe on the GB10: cortex serves the Qwen3.8 checkpoint's full
    native 262144 window with a GPU budget STRICTLY above the co-resident
    0.30, and drafts with DSpark rather than the checkpoint's own MTP head.

    The 1M-token YaRN reach (1048576) declared here between 2026-08-19 and
    2026-08-25 is WITHDRAWN: it cannot be served alongside the DSpark drafter
    at gpu_mem_util 0.58 (vLLM refused the boot on KV budget), and the
    measured DSpark arms all ran at 262144. Both the 1M recipe and the older
    0.44 / 262144 reclaim pair stay in the shape TOML as documented rollbacks
    (cite-don't-delete). Asserted against the golden file's own bytes, on top
    of the golden byte-diff, so `regen.py` cannot silently regress the
    shipped values."""
    env = _golden_env("spark-lobe__spark")
    assert env["PRIMARY_MAX_MODEL_LEN"] == "262144"
    # The adopted draft, and the pin that keeps it reproducible.
    spec = env["PRIMARY_SPECULATIVE_CONFIG"]
    assert '\\"method\\":\\"dspark\\"' in spec
    assert "85ef153be924f17ce4bf62726954eeaa4a73e854" in spec
    util = float(env["PRIMARY_GPU_MEM_UTIL"])
    assert util > 0.30  # the non-negotiable floor: strictly above co-resident
    # ... and strictly above whatever the card profile currently ships, so the
    # pin survives a co-resident retune too.
    assert util > resolve_profile("spark").role("cortex").gpu_mem_util


def test_thor_lobe_golden_pins_senses_full_native_reclaim() -> None:
    """thor-lobe on the AGX Thor: senses serves its full native 128K, with a GPU
    budget STRICTLY above the co-resident 0.14 (measured reclaim 0.30 — the
    2026-07-14 live validation; issue #113)."""
    env = _golden_env("thor-lobe__thor")
    assert env["MULTIMODAL_MAX_MODEL_LEN"] == "131072"
    util = float(env["MULTIMODAL_GPU_MEM_UTIL"])
    assert util > 0.14
    assert util > resolve_profile("thor").role("senses").gpu_mem_util
