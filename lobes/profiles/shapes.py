"""The :class:`Shape` schema — the DEPLOYMENT-SHAPE axis (brain-shapes t1).

Where a :class:`~lobes.profiles.schema.Profile` says how each role is TUNED on
a given card (the per-machine axis, #108), a :class:`Shape` says which roles a
BOX actually HOSTS at all — the orthogonal deployment-shape axis: does this
box run the whole brain (``machine-as-brain``), or only the lobes it is best
at, leaving the rest to a peer box in the mesh (a ``mesh-brain`` shape, e.g.
``spark-lobe`` / ``thor-lobe``)?

A Shape is composed OVER the #108 Profile schema rather than re-implementing
it: its role vocabulary (:data:`SHAPE_ROLES`) is
:data:`~lobes.profiles.schema.ROLES` (the five Profile-machinery core roles —
``cortex``/``senses``/``muse``/``embedder``/``reranker``) plus :data:`AUDIO_ROLES`
(``stt``/``tts``, the opt-in audio-overlay sidecars —
``lobes/templates/fleet/docker-compose.audio.yml``) plus :data:`OPT_IN_ROLES`
(``minor``, the opt-in ``vllm-minor`` compose service — added in the
mesh-brain end-state's t2, issue #112, for the ``orin-small`` reference
shape); and its per-role budget ``overrides`` reuse
:class:`~lobes.profiles.schema.RoleProfile` verbatim (the SAME knob
vocabulary, :data:`~lobes.profiles.schema.KNOB_NAMES`, and the SAME
validation), so a shape's override table is never a parallel, re-typed
schema. ``stt``/``tts``/``minor`` carry no Profile knobs of their own (see
``schema.py``'s ``ROLES`` docstring for stt/tts; ``minor`` is the existing
opt-in ``vllm-minor`` service, whose knobs are the compose template's own
fixed ``${MINOR_MODEL:-...}``/``${VLLM_MINOR_GPU_MEM_UTIL:-...}``/
``${VLLM_MINOR_MAX_MODEL_LEN:-...}`` defaults) and so cannot appear in
``overrides`` — only in ``hosts``.

Every built-in shape (:mod:`lobes.profiles.builtin_shapes`) is PURE DATA: the
shipped TOML files (``machine-as-brain``, ``spark-lobe``, ``thor-lobe``,
``thor-muse``, ``thor-worker``, ``orin-small``, ``orin-lobe``, ``orin-cortex``,
``orin-associate``) differ from each other only in their ``hosts`` role subset
and their ``overrides`` budget re-derivation — there is no per-shape Python
branch anywhere in this module. The set is DISCOVERED at import time from the
package's own TOML files (see :func:`builtin_shapes`), never hardcoded, so this
list is documentation of what ships today and not a source of truth.

``overrides`` here are DECLARED DATA, never a runtime mutation: this task (t1)
leaves every shape's overrides empty (machine-as-brain must ALWAYS stay
empty — a single box hosting everything re-derives nothing); a later task
(t2) fills in ``spark-lobe``/``thor-lobe``'s re-derived budget knobs directly
in these same TOML files. Rendering a (shape, profile) pair into a concrete
compose/.env (overlaying ``overrides`` onto the resolved
:class:`~lobes.profiles.schema.Profile`) is a later task (t3) — this module
only defines and loads the shape itself.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from importlib.resources import files
from types import MappingProxyType
from typing import Any, Mapping

from lobes.cli._errors import EXIT_USER_ERROR, ModelGearError
from lobes.profiles.schema import ROLES as PROFILE_ROLES
from lobes.profiles.schema import RoleProfile, _host_env_from_dict

# The two audio-overlay roles -- fixed sidecars (Parakeet STT / Chatterbox
# TTS) with no machine-dependent vLLM knobs of their own, exactly like
# schema.py's ROLES docstring already establishes for the Profile axis. Kept
# here (not imported from lobes.roles) so this module's only substrate
# dependency stays lobes.profiles.schema, per the brain-shapes t1 scope.
AUDIO_ROLES: tuple[str, ...] = ("stt", "tts")

# The ten first-class, Colleague-facing roles (issue #81): the seven
# Profile-machinery core roles plus the two audio-overlay sidecars. This is
# the Colleague CONTRACT set (`lobes capabilities` / GET /capabilities key
# exactly these roles).
COLLEAGUE_ROLES: tuple[str, ...] = PROFILE_ROLES + AUDIO_ROLES

# Core roles that are OPT-IN for HOSTING: they carry the full per-machine
# Profile knob set (unlike `minor`/stt/tts) but are heavy lobes no card can
# co-host with the default cortex+senses duo, so the default machine-as-brain
# shape never hosts them -- only an explicit hosting shape (thor-muse for
# `muse`, thor-worker for `worker`) does. A shape's `overrides` MAY declare
# them (they are Profile-machinery roles), and such a shape typically carries
# the FULL declaration (model + budget knobs) in its overrides, with the card
# profiles staying silent -- see builtin_shapes/thor-muse.toml. `worker` (the
# 35B-A3B fast ground-work doer, issue #whatever) joined `muse` here: it is
# likewise too heavy to co-reside with the default duo, so it is hosted only
# by an explicit worker-hosting shape and renders nothing by default -- which
# is what keeps machine-as-brain byte-identical when the role vocabulary grew.
# `innereye` (issue #82) joined this set for the same HOSTING reason, though
# not the same weight reason: it is a Profile-machinery role (schema.ROLES)
# that machine-as-brain must never host, because a render tenant draws from
# the same card budget the gears do and only an explicit innereye-hosting
# shape may make that trade. Being here is what keeps machine-as-brain
# byte-identical: a non-hosted opt-in core role renders nothing, and the
# gateway's OPT_IN_BACKENDS unwired-by-default rule carries the honesty.
# `decider` (orin-decision-models plan, t8) joined for the HOSTING reason too:
# a 27B decision model cannot sit beside the default cortex+senses duo, and its
# serving units are per-DOMAIN sidecars declared as data
# (:attr:`Shape.decider_domains`), so only an explicit decider-hosting shape
# that names its domains brings any of them up.
OPT_IN_CORE_ROLES: tuple[str, ...] = ("muse", "worker", "associate", "innereye", "decider")

# The "whole brain" set machine-as-brain hosts exactly -- the identity-shape
# invariant (see shape_render.py's module docstring and
# tests/goldens/regen.py's `_shape_needs_goldens`) is defined against THIS
# set, not :data:`COLLEAGUE_ROLES` or the broader :data:`SHAPE_ROLES` below:
# the opt-in `minor` gear and the opt-in core roles (`muse`, `worker`, `associate`) are
# deliberately excluded from "every role this card can serve" -- machine-as-brain
# never hosts them, and a NON-hosted opt-in core role renders nothing at all (the
# gateway's OPT_IN_BACKENDS unwired-by-default rule carries the honesty), so
# machine-as-brain stays byte-identical to the bare card profile.
#
# RE-BASELINED by the hand lobe (hand-lobe plan t8). This set now contains a
# DEFAULT-HOSTED CHEAP ROLE (`hand`) for the first time: every prior member was
# either a heavy lobe or a pooling/audio gear, so "the whole brain" and "the
# expensive parts of the brain" happened to coincide. They no longer do. The
# identity-shape invariant is unchanged in MEANING -- machine-as-brain still
# renders byte-identically to the bare card profile -- but the byte-identical
# baseline itself MOVED, because every card profile now declares `hand`. A
# regeneration that merely makes the goldens pass does not satisfy this: the
# 28 goldens' diff must show HAND_* keys and nothing else.
DEFAULT_HOSTED_ROLES: tuple[str, ...] = tuple(
    role for role in COLLEAGUE_ROLES if role not in OPT_IN_CORE_ROLES
)

# The opt-in `minor` compose service (`vllm-minor`, gated in the fleet
# template by the "minor" Docker Compose profile -- see env.example's
# `COMPOSE_PROFILES=minor`) -- a light 4B bf16 generate gear that is
# DELIBERATELY NOT one of the nine first-class Colleague roles (issue #81;
# see CLAUDE.md's "Colleague roles" section: "the 4B minor ... are opt-in
# gears and not first-class Colleague roles"). Added to the Shape schema's
# hostable vocabulary for the mesh-brain end-state's t2 (issue #112): a box
# with no heavy cortex/senses lobe at all (the `orin-small` reference shape)
# still needs SOME generate lane to host, and re-using the `cortex` role slot
# for it would mean the box advertises the 27B Colleague role while actually
# serving a 4B model behind it -- exactly the half-honest posture #92 exists
# to forbid. `minor` carries no Profile/RoleProfile knobs of its own (its
# budget is the compose template's own fixed defaults -- see the module
# docstring), so -- like AUDIO_ROLES -- it can only appear in `hosts`, never
# `overrides`.
OPT_IN_ROLES: tuple[str, ...] = ("minor",)

# Roles that carry no Profile/RoleProfile knobs of their own -- hostable, but
# never valid inside a shape's `overrides` table (there is nothing on them to
# re-derive a budget for).
_NO_OVERRIDE_ROLES: tuple[str, ...] = AUDIO_ROLES + OPT_IN_ROLES

# Every role a Shape may declare hosted: :data:`COLLEAGUE_ROLES` (the seven
# first-class, Colleague-facing roles) plus the opt-in `minor` gear
# (:data:`OPT_IN_ROLES`) -- the one addition beyond that nine-role vocabulary.
SHAPE_ROLES: tuple[str, ...] = COLLEAGUE_ROLES + OPT_IN_ROLES

BUILTIN_SHAPES_PACKAGE = "lobes.profiles.builtin_shapes"
SHAPE_SUFFIX = ".toml"


def _shape_error(message: str, remediation: str) -> ModelGearError:
    return ModelGearError(code=EXIT_USER_ERROR, message=message, remediation=remediation)


def _parse(text: str, *, source: str) -> dict:
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ModelGearError(
            code=EXIT_USER_ERROR,
            message=f"malformed shape TOML in {source}: {exc}",
            remediation="fix the TOML syntax (tomllib is the parser -- stdlib, no YAML)",
        ) from exc


_LANE_KNOB_TYPES: dict[str, tuple[type, ...]] = {
    "gpu_mem_util": (float,),
    "max_model_len": (int,),
    "mem_limit": (str,),
    "tested_on": (str,),
}


def _parse_lane_names(name: str, data: Mapping[str, Any], known: set[str]) -> tuple[str, ...]:
    raw_lanes = data.get("lanes", [])
    if not isinstance(raw_lanes, (list, tuple)) or not all(isinstance(x, str) for x in raw_lanes):
        raise _shape_error(
            message=f"shape {name!r}: 'lanes' must be a list of specialist lane names",
            remediation=f"known lanes: {', '.join(sorted(known))}",
        )
    dupes = sorted({x for x in raw_lanes if raw_lanes.count(x) > 1})
    if dupes:
        raise _shape_error(
            message=f"shape {name!r}: lane(s) {dupes!r} listed more than once in 'lanes'",
            remediation="list each hosted lane once",
        )
    unknown = set(raw_lanes) - known
    if unknown:
        raise _shape_error(
            message=f"unknown lane(s) {sorted(unknown)!r} in shape {name!r} 'lanes'",
            remediation=f"known lanes: {', '.join(sorted(known))}",
        )
    return tuple(raw_lanes)


def _check_knob_value(name: str, lane: str, key: str, value: Any) -> None:
    ok = _LANE_KNOB_TYPES[key]
    allowed = ok + ((int,) if ok == (float,) else ())
    if isinstance(value, bool) or not isinstance(value, allowed):
        raise _shape_error(
            message=f"shape {name!r} lane_knobs.{lane}.{key} has the wrong type",
            remediation=f"{key} must be a {ok[0].__name__}",
        )


def _parse_lane_table(name: str, lane: str, table: Any) -> dict[str, Any]:
    known_knobs = ", ".join(_LANE_KNOB_TYPES)
    if not isinstance(table, Mapping):
        raise _shape_error(
            message=f"shape {name!r}: lane_knobs.{lane} must be a table",
            remediation=f"known knobs: {known_knobs}",
        )
    bad = set(table) - set(_LANE_KNOB_TYPES)
    if bad:
        raise _shape_error(
            message=f"unknown knob(s) {sorted(bad)!r} in shape {name!r} lane_knobs.{lane}",
            remediation=f"known knobs: {known_knobs}",
        )
    for key, value in table.items():
        _check_knob_value(name, lane, key, value)
    return dict(table)


def _parse_lanes(name: str, data: Mapping[str, Any]) -> tuple[tuple[str, ...], dict]:
    """Validate a shape's ``lanes`` / ``lane_knobs`` (specialist embed lanes)."""
    from lobes.embed_lanes import EMBED_LANES  # lazy: embed_lanes imports roles/gateway

    lanes = _parse_lane_names(name, data, {lane.name for lane in EMBED_LANES})
    raw_knobs = data.get("lane_knobs", {})
    if not isinstance(raw_knobs, Mapping):
        raise _shape_error(
            message=f"shape {name!r}: 'lane_knobs' must be a table/mapping",
            remediation="declare knobs as [lane_knobs.<lane>] tables",
        )
    stray = set(raw_knobs) - set(lanes)
    if stray:
        raise _shape_error(
            message=f"lane_knobs for non-hosted lane(s) {sorted(stray)!r} in shape {name!r}",
            remediation="list the lane in 'lanes' or drop its [lane_knobs.<lane>] table",
        )
    knobs = {lane: _parse_lane_table(name, lane, table) for lane, table in raw_knobs.items()}
    return lanes, knobs


# --- decider domains (orin-decision-models plan, t8) --------------------------
#
# The `decider` role is served by one sidecar PER DOMAIN (one checkpoint per
# process — see lobes/decider_sidecar/server.py's "One checkpoint per process"),
# so a decider-hosting shape declares its domains as DATA, one table each:
#
#     hosts = ["embedder", "reranker", "decider"]
#
#     [decider_domains.general]          # the default domain: plain `decider`
#     backend = "clef"                   # clef | strands (DECIDER_BACKEND)
#     model = "Cloudflare/clef"          # HF repo id or local path (DECIDER_MODEL)
#     revision = "<sha>"                 # optional (DECIDER_REVISION)
#     mem_limit = "32g"                  # REQUIRED container memory cap
#     device = "cuda"                    # optional (DECIDER_DEVICE)
#     start_period = "900s"              # optional healthcheck grace (default 900s)
#     gpu_mem_util = "0.40"              # optional, clef-vllm (DECIDER_GPU_MEM_UTIL)
#     max_model_len = "16384"            # optional, clef-vllm (DECIDER_MAX_MODEL_LEN)
#     kv_cache_memory_bytes = "4294967296"  # optional, clef-vllm (DECIDER_KV_CACHE_MEMORY_BYTES)
#
#     [decider_domains.general]          # a NATIVE backend: the engine serves /v1/systemone
#     backend = "vllm-systemone"         # no lobes sidecar; `vllm serve` from `image`
#     image = "vllm/vllm-openai@sha256:<digest>"  # REQUIRED for a native backend
#     served_aliases = "clef"            # optional extra names the engine answers to
#     (model / revision / mem_limit / gpu_mem_util / max_model_len /
#      kv_cache_memory_bytes / start_period as above, passed as vllm serve flags)
#
#     [decider_domains.triage]           # any further domain: model=decider:triage
#     backend = "strands"
#     model = "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610"
#     mem_limit = "8g"
#
# A domain name matches [a-z0-9][a-z0-9-]*; `general` is the default domain.
# A shape that hosts `decider` but declares no domain renders
# DECIDER_FEASIBLE=false (hosted, unwired); `decider` may not appear in
# `overrides` (it has no vLLM budget knobs to override).
#
# Each domain renders a `decider-<name>` compose service (Dockerfile.decider,
# no host port) in the generated docker-compose.shape.yml, and one
# `<name>=http://decider-<name>:8000` pair in DECIDER_DOMAINS. `mem_limit` is
# required, never defaulted: on a unified-memory Jetson the GPU allocations
# count against the container's cgroup, so an uncapped sidecar on a zero-swap
# board can OOM-kill a neighbouring lane.
DECIDER_ROLE = "decider"
#: The default domain — plain ``model=decider`` resolves to ``decider:general``.
DECIDER_DEFAULT_DOMAIN = "general"
#: Mirrors lobes.decider_sidecar.server.BACKENDS (pinned by a test; not imported,
#: so this module's only substrate dependency stays lobes.profiles.schema).
DECIDER_SIDECAR_BACKENDS: tuple[str, ...] = ("clef", "strands", "clef-vllm")
#: Backends whose ENGINE serves POST /v1/systemone itself, so no lobes sidecar
#: runs in front of it. ``vllm-systemone``: vLLM's own decision-model endpoint
#: (NemotronForDecision, vllm#69723), run from a digest-pinned ``image``.
DECIDER_NATIVE_BACKENDS: tuple[str, ...] = ("vllm-systemone",)
DECIDER_BACKENDS: tuple[str, ...] = DECIDER_SIDECAR_BACKENDS + DECIDER_NATIVE_BACKENDS
#: Keys only a native backend takes: the pinned engine image, and the extra
#: names the engine also answers to (callers that hard-code "model":"clef").
_DECIDER_NATIVE_ONLY_KEYS: tuple[str, ...] = ("image", "served_aliases", "dtype")
#: Keys only the lobes sidecar reads (DECIDER_DEVICE); the native engine has
#: no equivalent flag, so a native domain refuses them rather than drop them.
_DECIDER_SIDECAR_ONLY_KEYS: tuple[str, ...] = ("device",)
DECIDER_DOMAIN_RE = re.compile(r"[a-z0-9][a-z0-9-]*")
_DECIDER_REQUIRED_KEYS: tuple[str, ...] = ("backend", "model", "mem_limit")
_DECIDER_OPTIONAL_KEYS: tuple[str, ...] = (
    "revision",
    "device",
    "start_period",
    # clef-vllm engine budget (t9): DECIDER_GPU_MEM_UTIL / DECIDER_MAX_MODEL_LEN.
    "gpu_mem_util",
    "max_model_len",
    # A fixed KV pool (t11): unpinned, vLLM sizes it from the board's free
    # memory, which on a unified-memory Jetson moves with its neighbours.
    "kv_cache_memory_bytes",
) + _DECIDER_NATIVE_ONLY_KEYS
_DECIDER_KEYS: tuple[str, ...] = _DECIDER_REQUIRED_KEYS + _DECIDER_OPTIONAL_KEYS
# Values land verbatim in a generated compose file (inside double-quoted YAML
# scalars, where compose also interpolates `$`), so each is held to a plain
# charset rather than escaped.
_PLAIN = re.compile(r"[A-Za-z0-9._/:@+-]+")
_DECIDER_VALUE_RE: dict[str, re.Pattern[str]] = {
    "backend": _PLAIN,
    "model": _PLAIN,
    "revision": _PLAIN,
    "device": _PLAIN,
    # re.ASCII keeps ``\d`` to 0-9 (no Unicode digits in a compose scalar).
    "mem_limit": re.compile(r"\d+(\.\d+)?[bkmgBKMG]?", re.ASCII),
    "start_period": re.compile(r"(\d+(ms|s|m|h))+", re.ASCII),
    "gpu_mem_util": re.compile(r"0?\.\d+", re.ASCII),
    "max_model_len": re.compile(r"[1-9]\d*", re.ASCII),
    "kv_cache_memory_bytes": re.compile(r"[1-9]\d*", re.ASCII),
    # A registry reference pinned by digest, never a floating tag.
    "image": re.compile(r"[a-z0-9][a-z0-9._/-]*@sha256:[0-9a-f]{64}", re.ASCII),
    "served_aliases": re.compile(r"[a-z0-9][a-z0-9._-]*(,[a-z0-9][a-z0-9._-]*)*", re.ASCII),
    "dtype": re.compile(r"auto|bfloat16|float16|float32"),
}
_DECIDER_VALUE_HINT: dict[str, str] = {
    "backend": f"choose one of: {', '.join(DECIDER_BACKENDS)}",
    "model": "an HF repo id or a local path: letters, digits and . _ / : @ + -",
    "revision": "an HF revision (commit sha, tag or branch): letters, digits and . _ / : @ + -",
    "device": "a torch device, e.g. 'cuda' or 'cuda:0'",
    "mem_limit": "a compose memory size, e.g. '24g' or '4096m'",
    "start_period": "a compose duration, e.g. '900s' or '15m'",
    "gpu_mem_util": "a fraction of GPU memory in (0, 1), e.g. '0.40'",
    "max_model_len": "a positive token count, e.g. '16384'",
    "kv_cache_memory_bytes": "a positive byte count, e.g. '4294967296' (4 GiB)",
    "image": "an image pinned by digest, e.g. 'vllm/vllm-openai@sha256:<64 hex>'",
    "served_aliases": "comma-separated extra model names, e.g. 'clef'",
    "dtype": "a vLLM --dtype: auto, bfloat16, float16 or float32",
}


def _parse_decider_domain(name: str, domain: str, table: Any) -> dict[str, str]:
    where = f"shape {name!r} decider_domains.{domain}"
    if not DECIDER_DOMAIN_RE.fullmatch(domain):
        raise _shape_error(
            message=f"shape {name!r}: decider domain {domain!r} is not a valid domain name",
            remediation="a domain name matches [a-z0-9][a-z0-9-]* (e.g. 'general', 'triage')",
        )
    if not isinstance(table, Mapping):
        raise _shape_error(
            message=f"{where} must be a table",
            remediation=f"known keys: {', '.join(_DECIDER_KEYS)}",
        )
    unknown = set(table) - set(_DECIDER_KEYS)
    if unknown:
        raise _shape_error(
            message=f"unknown key(s) {sorted(unknown)!r} in {where}",
            remediation=f"known keys: {', '.join(_DECIDER_KEYS)}",
        )
    missing = [key for key in _DECIDER_REQUIRED_KEYS if key not in table]
    if missing:
        raise _shape_error(
            message=f"{where} is missing required key(s) {missing!r}",
            remediation=(
                "declare backend, model and mem_limit for every domain (mem_limit is "
                "the container memory cap — required, see docs/orin-embed-deployment.md)"
            ),
        )
    for key, value in table.items():
        if not isinstance(value, str) or not value.strip():
            raise _shape_error(
                message=f"{where}.{key} must be a non-empty string",
                remediation=f'e.g. {key} = "..."',
            )
    for key, value in table.items():
        if not _DECIDER_VALUE_RE[key].fullmatch(value):
            raise _shape_error(
                message=f"{where}.{key} = {value!r} is not a valid {key}",
                remediation=_DECIDER_VALUE_HINT[key],
            )
    _check_decider_backend_keys(where, table)
    return dict(table)


def _check_decider_backend_keys(where: str, table: Mapping[str, str]) -> None:
    """Refuse a backend outside the known set, and keys the backend would ignore."""
    backend = table["backend"]
    if backend not in DECIDER_BACKENDS:
        raise _shape_error(
            message=f"{where}.backend {backend!r} is not a decider backend",
            remediation=f"choose one of: {', '.join(DECIDER_BACKENDS)}",
        )
    native = backend in DECIDER_NATIVE_BACKENDS
    if native and "image" not in table:
        raise _shape_error(
            message=f"{where}: backend {backend!r} needs a pinned 'image'",
            remediation='add image = "<repo>@sha256:<digest>" (the engine runs from it)',
        )
    # A key the chosen backend never renders would be a silent no-op: refuse it.
    ignored = _DECIDER_SIDECAR_ONLY_KEYS if native else _DECIDER_NATIVE_ONLY_KEYS
    stray = [key for key in ignored if key in table]
    if stray:
        kind = "sidecar backends" if native else ", ".join(DECIDER_NATIVE_BACKENDS)
        raise _shape_error(
            message=f"{where}: {stray!r} only apply to {kind}, not {backend!r}",
            remediation=f"drop {stray!r}",
        )


def _parse_decider_domains(
    name: str, data: Mapping[str, Any], hosts: tuple[str, ...]
) -> dict[str, dict[str, str]]:
    """Validate a shape's ``[decider_domains.<name>]`` tables (see the block above)."""
    raw = data.get("decider_domains", {})
    if not isinstance(raw, Mapping):
        raise _shape_error(
            message=f"shape {name!r}: 'decider_domains' must be a table/mapping",
            remediation="declare domains as [decider_domains.<name>] tables",
        )
    if raw and DECIDER_ROLE not in hosts:
        raise _shape_error(
            message=f"shape {name!r} declares decider_domains but does not host 'decider'",
            remediation="add 'decider' to 'hosts' or drop the [decider_domains.*] tables",
        )
    return {domain: _parse_decider_domain(name, domain, table) for domain, table in raw.items()}


@dataclass(frozen=True)
class Shape:
    """A named deployment shape -- the role subset one box hosts.

    ``hosts`` is the role subset (a subset of :data:`SHAPE_ROLES`) this shape
    hosts; a role absent from ``hosts`` is simply not served by a box
    rendering this shape (t3's job; t5 wires the resulting honesty into
    ``lobes capabilities`` / the gateway). ``overrides`` is a per-CORE-role
    (never audio-role) budget re-derivation, reusing
    :class:`~lobes.profiles.schema.RoleProfile` verbatim -- a knob a shape
    stays silent on takes no position (composed with the resolved
    :class:`~lobes.profiles.schema.Profile` at render time, t3).

    Frozen, like :class:`~lobes.profiles.schema.Profile` -- a loaded Shape is
    never mutated in place.
    """

    name: str
    summary: str = ""
    hosts: tuple[str, ...] = ()
    overrides: Mapping[str, RoleProfile] = field(default_factory=dict)
    # Specialist embed/rerank lanes (lobes.embed_lanes.EMBED_LANES names) this
    # shape hosts -- NOT Colleague roles, so they live beside `hosts`, never in
    # it. `lane_knobs` holds each hosted lane's declared budget
    # (gpu_mem_util / max_model_len / mem_limit). Empty for every shape that
    # predates the specialist lanes, so their renders stay byte-identical.
    lanes: tuple[str, ...] = ()
    lane_knobs: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    # Decider domains (orin-decision-models plan, t8): domain name -> its
    # sidecar declaration (backend / model / revision / device / mem_limit /
    # start_period), in declaration order. Empty for every shape that does not
    # host `decider`, so their renders stay byte-identical.
    decider_domains: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    # Box-wide ``.env`` keys whose right value depends on what this shape
    # HOSTS (today only LOBES_BOOT_ORDER: the wrapper's release order names
    # hosted lanes). Same grammar as the card's ``[host_env]``; a key declared
    # here wins over the card's (lobes.profiles.shape_render.compose_profile).
    # Empty for every shape that declares none, so their renders are unchanged.
    host_env: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "hosts", tuple(self.hosts))
        object.__setattr__(self, "overrides", MappingProxyType(dict(self.overrides)))
        object.__setattr__(self, "lanes", tuple(self.lanes))
        object.__setattr__(self, "host_env", MappingProxyType(dict(self.host_env)))
        object.__setattr__(
            self,
            "lane_knobs",
            MappingProxyType({k: MappingProxyType(dict(v)) for k, v in self.lane_knobs.items()}),
        )
        object.__setattr__(
            self,
            "decider_domains",
            MappingProxyType(
                {k: MappingProxyType(dict(v)) for k, v in self.decider_domains.items()}
            ),
        )

    def hosts_role(self, role: str) -> bool:
        """Whether this shape hosts ``role`` at all."""
        return role in self.hosts

    def override(self, role: str) -> RoleProfile:
        """The declared budget override for ``role``; an undeclared role is fully permissive.

        Mirrors :meth:`~lobes.profiles.schema.Profile.role` -- a shape that
        says nothing about a role's budget means "no opinion", not "reset to
        zero", so a caller composing this with a resolved
        :class:`~lobes.profiles.schema.Profile` at render time can always
        call this safely, including for a role this shape doesn't even host.
        """
        return self.overrides.get(role, RoleProfile())

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict view, ``{"name", "summary", "hosts", "overrides"}``."""
        out: dict[str, Any] = {
            "name": self.name,
            "summary": self.summary,
            "hosts": list(self.hosts),
            "overrides": {role: rp.to_dict() for role, rp in self.overrides.items()},
        }
        if self.lanes:  # absent for pre-lane shapes: their dict view is unchanged
            out["lanes"] = list(self.lanes)
            out["lane_knobs"] = {k: dict(v) for k, v in self.lane_knobs.items()}
        if self.decider_domains:  # absent for non-decider shapes: dict view unchanged
            out["decider_domains"] = {k: dict(v) for k, v in self.decider_domains.items()}
        if self.host_env:  # absent for shapes declaring none: dict view unchanged
            out["host_env"] = dict(self.host_env)
        return out

    @staticmethod
    def from_dict(name: str, data: Mapping[str, Any]) -> "Shape":
        """Build a :class:`Shape` from a parsed TOML/JSON mapping.

        An unrecognised top-level key, an unrecognised role in ``hosts``, an
        unrecognised role in ``overrides`` (including the roles in
        :data:`_NO_OVERRIDE_ROLES` -- the audio roles and ``minor`` -- which
        carry no Profile knobs to override), or a malformed knob value inside
        an override is always a LOAD ERROR -- never a silently dropped key or
        a silently ignored value, matching
        :meth:`~lobes.profiles.schema.Profile.from_dict`'s contract exactly.
        """
        known_top = {
            "name",
            "summary",
            "hosts",
            "overrides",
            "lanes",
            "lane_knobs",
            "decider_domains",
            "host_env",
        }
        unknown_top = set(data.keys()) - known_top
        if unknown_top:
            raise _shape_error(
                message=f"unknown top-level key(s) {sorted(unknown_top)!r} in shape {name!r}",
                remediation=f"known keys: {sorted(known_top)}",
            )

        summary = data.get("summary", "")

        raw_hosts = data.get("hosts", [])
        if not isinstance(raw_hosts, (list, tuple)):
            raise _shape_error(
                message=f"shape {name!r}: 'hosts' must be a list of role names",
                remediation='declare hosts as hosts = ["cortex", "embedder", ...]',
            )
        unknown_hosts = set(raw_hosts) - set(SHAPE_ROLES)
        if unknown_hosts:
            raise _shape_error(
                message=f"unknown role(s) {sorted(unknown_hosts)!r} in shape {name!r} 'hosts'",
                remediation=f"known roles: {', '.join(SHAPE_ROLES)}",
            )

        raw_overrides = data.get("overrides", {})
        if not isinstance(raw_overrides, Mapping):
            raise _shape_error(
                message=f"shape {name!r}: 'overrides' must be a table/mapping",
                remediation="declare overrides as [overrides.<role>] tables",
            )
        unknown_override_roles = set(raw_overrides.keys()) - set(SHAPE_ROLES)
        if unknown_override_roles:
            raise _shape_error(
                message=(
                    f"unknown role(s) {sorted(unknown_override_roles)!r} "
                    f"in shape {name!r} 'overrides'"
                ),
                remediation=f"known roles: {', '.join(SHAPE_ROLES)}",
            )
        no_override_roles_used = set(raw_overrides.keys()) & set(_NO_OVERRIDE_ROLES)
        if no_override_roles_used:
            raise _shape_error(
                message=(
                    f"role(s) {sorted(no_override_roles_used)!r} in shape {name!r} 'overrides' "
                    "carry no Profile knobs to override (the audio-overlay sidecars stt/tts, "
                    "or the opt-in 'minor' gear)"
                ),
                remediation="only the Profile-machinery core roles may appear in overrides: "
                f"{', '.join(PROFILE_ROLES)}",
            )
        if DECIDER_ROLE in raw_overrides:
            raise _shape_error(
                message=(
                    f"shape {name!r} 'overrides' names 'decider', whose serving units are "
                    "per-domain sidecars with no vLLM budget knobs"
                ),
                remediation="declare each domain as a [decider_domains.<name>] table instead",
            )
        overrides = {
            role: RoleProfile.from_dict(role, role_data)
            for role, role_data in raw_overrides.items()
        }

        lanes, lane_knobs = _parse_lanes(name, data)
        decider_domains = _parse_decider_domains(name, data, tuple(raw_hosts))
        host_env = _host_env_from_dict(name, data.get("host_env", {}), kind="shape")

        # declared-name wins over an embedded "name" field (the loader passes
        # the filename stem, which is the source of truth for a shape's
        # identity) -- matches Profile.from_dict's mismatch check exactly.
        declared_name = data.get("name", name)
        if declared_name != name:
            raise _shape_error(
                message=(
                    f"shape file for {name!r} declares name={declared_name!r} "
                    "-- the two must match"
                ),
                remediation="rename the file or fix the 'name' field so they agree",
            )

        return Shape(
            name=name,
            summary=summary,
            hosts=tuple(raw_hosts),
            overrides=overrides,
            lanes=lanes,
            lane_knobs=lane_knobs,
            decider_domains=decider_domains,
            host_env=host_env,
        )


def builtin_shape_names() -> tuple[str, ...]:
    """The names of every packaged built-in shape, sorted."""
    root = files(BUILTIN_SHAPES_PACKAGE)
    names = [
        entry.name[: -len(SHAPE_SUFFIX)]
        for entry in root.iterdir()
        if entry.name.endswith(SHAPE_SUFFIX)
    ]
    return tuple(sorted(names))


def load_builtin_shape(name: str) -> Shape | None:
    """Load one packaged built-in shape by name, or ``None`` if it doesn't exist."""
    root = files(BUILTIN_SHAPES_PACKAGE)
    node = root / f"{name}{SHAPE_SUFFIX}"
    if not node.is_file():
        return None
    data = _parse(node.read_text(encoding="utf-8"), source=f"builtin-shape:{name}")
    return Shape.from_dict(name, data)


def resolve_shape(name: str) -> Shape:
    """Resolve ``name`` to a built-in :class:`Shape`.

    Raises :class:`ModelGearError` (``EXIT_USER_ERROR``) for an unknown name;
    never falls back to a default shape silently. Mirrors
    :func:`~lobes.profiles.loader.resolve_profile`'s normalisation (trimmed,
    lower-cased) so ``lobes init --shape`` (a later task) gets the same
    forgiving matching as ``--profile`` already does.
    """
    key = (name or "").strip().lower()
    shape = load_builtin_shape(key)
    if shape is not None:
        return shape
    known = ", ".join(builtin_shape_names())
    raise _shape_error(
        message=f"unknown shape {name!r}",
        remediation=f"choose one of: {known}",
    )
