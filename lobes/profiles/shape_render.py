"""Render a (:class:`~lobes.profiles.shapes.Shape`, \
:class:`~lobes.profiles.schema.Profile`) pair into the concrete compose/.env a box runs.

This is the composition point of the two landed axes:

* the #108 **per-machine** :class:`~lobes.profiles.schema.Profile` — how each
  role is TUNED on a given card (``gpu_mem_util``, ``max_model_len``, …),
  rendered to ``.env`` by :func:`lobes.profiles.render.profile_env`;
* the brain-shapes t1 **deployment-shape** :class:`~lobes.profiles.shapes.Shape`
  — which roles a box HOSTS at all (``machine-as-brain`` hosts everything;
  ``spark-lobe`` / ``thor-lobe`` drop a lobe to a peer box in the mesh).

Rendering is a **pure function of (shape, profile, template)**: no GPU probe,
no host read, no subprocess — it runs identically on a GPU-less CI runner. It
never re-implements the role -> env mapping; it composes the pair into a
synthetic :class:`~lobes.profiles.schema.Profile` and hands that to the existing
:func:`lobes.profiles.render.profile_env`. That is what makes the whole-brain
``machine-as-brain`` shape a strict no-op: hosting every role with no override
yields exactly the bare card profile's rendering (the invariant the goldens
pin) -- plus one shape-axis addition every shape makes: each ``host_env`` key
ANY built-in shape declares is rendered explicitly
(:func:`lobes.profiles.render.shape_host_env_keys`), so a shape switch
overwrites it. On a card that does not declare such a key, that is its
documented default (``LOBES_BOOT_ORDER=`` / ``LOBES_BOOT_STAGGER_S=20``).

**Core roles vs audio roles vs the opt-in `minor` gear.** The four
Profile-machinery core roles (:data:`~lobes.profiles.schema.ROLES` —
``cortex`` / ``senses`` / ``embedder`` / ``reranker``) carry the ``.env``
knobs and map through ``profile_env``. The two audio-overlay roles (``stt`` /
``tts``) carry no per-machine vLLM knobs of their own; hosting either is what
turns on the **audio overlay compose file** (``docker-compose.audio.yml``) —
mirroring ``lobes init --fleet --audio`` / ``lobes fleet up`` auto-including
it when present. The opt-in ``minor`` gear (:data:`~lobes.profiles.shapes.OPT_IN_ROLES`,
added for the mesh-brain end-state's t2, issue #112) likewise carries no
Profile knobs — its service (``vllm-minor``) already lives, unconditionally,
in the base fleet compose file, gated by the ``minor`` Docker Compose
profile; hosting it contributes a service-set entry PLUS its **activation
env** (:data:`OPT_IN_ACTIVATION_ENV` / :data:`OPT_IN_COMPOSE_PROFILE` —
``COMPOSE_PROFILES`` to un-gate the service and the ``MINOR_BASE_URL`` /
``MINOR_SERVED_NAME`` pair the gateway needs to wire the backend). So a
shape contributes to BOTH sides of "compose/.env": the ``.env`` via the core
roles + opt-in activation, and the compose file list + service set via what
it hosts.

**Which ENGINE serves a hosted role.** A role's compose service was, until
2026-08-23, a flat role -> service constant (:data:`ROLE_SERVICE`). The catalog
now declares an ``engine`` per gear, and a llama.cpp GGUF gear runs a different
lane entirely — so :func:`role_service` resolves the service from ``(role, the
model composed for it)``. The ``.env`` half of that swap (the lane's
compose-profile activation and the origin the gateway dials) lives one layer
down, in :func:`lobes.profiles.render.profile_env`, because it follows from the
CARD's model declaration and no hosting decision — which is what keeps the
identity-shape invariant true on a card that declares a non-vLLM gear.

**Dropped role -> flagged off, no service.** A core role a shape does NOT host
renders the #110-conventional ``<PREFIX>_FEASIBLE=false`` marker and nothing
else — no ``<PREFIX>_MODEL``, no knobs — exactly like a card that finds the
role infeasible (see :func:`lobes.profiles.render.profile_env`'s
``feasible=False`` convention). Its compose service is likewise absent from
:func:`shape_services`. For a DEFAULT role, the CARD marks infeasible and the
shape has no say — hosting a role the board genuinely cannot serve would be
half-honest. For an OPT_IN_CORE_ROLE (``muse``/``worker``/``associate``) the
relationship inverts: the card's own ``feasible=False`` for one of these means
"not on by default" (or, on ``base.toml``'s conservative fallback, "no
declared budget"), not "cannot serve" — so a shape that HOSTS one and supplies
its own full override (model + budget knobs) is itself the feasibility call
(the card must be SILENT on it, or explicitly veto it as ``base.toml`` does);
a shape that does NOT host one passes the
card's own declaration through unchanged, feasible=False included.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Mapping

from lobes.catalog import ENGINE_LLAMA_CPP, ENGINE_VLLM
from lobes.cli._errors import EXIT_USER_ERROR, ModelGearError
from lobes.lane_keys import lane_env_key
from lobes.profiles.render import profile_env, role_engine, shape_host_env_defaults
from lobes.profiles.schema import (
    GPU_ACCESS_RUNTIME,
    KNOB_LANE_ROLES,
    ROLES,
    ExclusiveRoles,
    Profile,
    RoleProfile,
)
from lobes.profiles.shapes import (
    AUDIO_ROLES,
    DECIDER_DEFAULT_DOMAIN,
    DECIDER_NATIVE_BACKENDS,
    DECIDER_ROLE,
    OPT_IN_CORE_ROLES,
    OPT_IN_ROLES,
    Shape,
)

# role -> the compose SERVICE (the `services:` key the compose template
# declares) that serves it. The five core roles and `minor` live in the base
# fleet; stt/tts live in the audio overlay. Kept as a constant mirroring the
# shipped template exactly -- same design as render.ROLE_ENV_PREFIX, and
# verified against the real compose files by tests/test_shape_goldens.py.
ROLE_SERVICE: dict[str, str] = {
    "cortex": "vllm-primary",
    "senses": "vllm-multimodal",
    "muse": "vllm-muse",
    "worker": "vllm-worker",
    "associate": "vllm-associate",
    # `hand` is DEFAULT-ON in the fleet template (no compose profile gate), so
    # unlike `minor`/`muse`/`worker` it needs no OPT_IN_*_ACTIVATION_ENV entry —
    # hosting it is simply naming its service.
    "hand": "vllm-hand",
    "embedder": "vllm-embed",
    "reranker": "vllm-rerank",
    "stt": "stt",
    "tts": "chatterbox",
    # `innereye` (issue #82) — the ComfyUI render tenant. `compose_profile`
    # iterates this table unconditionally, whether or not the card hosts the
    # role, so the eleventh role needs an entry here from the render that
    # merely KNOWS the name. Mirrors lobes.cli._commands.up.ROLE_SERVICE.
    "innereye": "comfyui",
    # `decider` (orin-decision-models plan, t8) has one service PER DOMAIN,
    # generated into docker-compose.shape.yml (see decider_compose_lines) —
    # never a static template service. The role's NOMINAL service is its
    # default domain's, which is what the role-keyed lifecycle tables
    # (lobes up's exclusive-rival check, _role_swap) resolve a container from;
    # `lobes up decider` itself targets every rendered decider-* service.
    "decider": "decider-" + DECIDER_DEFAULT_DOMAIN,
    "minor": "vllm-minor",
}

# The fleet front (always up) and the audio overlay's realtime bridge (up
# whenever the overlay is), neither of which is a per-role gear.
GATEWAY_SERVICE = "gateway"
REALTIME_SERVICE = "realtime"

# Opt-in role -> the .env keys that ACTIVATE it (mesh-brain t2 review fix,
# issue #112 / PR #121). Unlike the four core roles, an opt-in gear's service
# is gated behind a Docker Compose profile and its gateway backend is wired
# only when its *_BASE_URL is non-empty -- so merely listing the service
# (shape_services) starts nothing: `docker compose up` skips the profile-gated
# service and the gateway leaves the backend unwired. A shape that HOSTS an
# opt-in role must therefore also render its activation env. Values mirror the
# shipped fleet template's own defaults exactly (vllm-minor serves
# --served-model-name=${MINOR_SERVED_NAME:-Qwen/Qwen3.5-4B} on the compose
# net at vllm-minor:8000) -- same mirror-the-template design as ROLE_SERVICE,
# verified against the real compose file by tests/test_shapes.py.
OPT_IN_ACTIVATION_ENV: dict[str, dict[str, str]] = {
    "minor": {
        "MINOR_BASE_URL": "http://vllm-minor:8000",
        "MINOR_SERVED_NAME": "Qwen/Qwen3.5-4B",
    },
}
# Opt-in role -> the Docker Compose profile that gates its service; rendered
# as COMPOSE_PROFILES so a plain `docker compose up` (no --profile flag --
# exactly what `lobes fleet up` runs) brings the service up.
OPT_IN_COMPOSE_PROFILE: dict[str, str] = {
    "minor": "minor",
}

# Opt-in CORE role (lobes.profiles.shapes.OPT_IN_CORE_ROLES) -> its activation
# env + gating compose profile. Like `minor`, the vllm-muse service is parked
# behind a Docker Compose profile in the base fleet template (so
# machine-as-brain and every pre-muse deployment never start a 31B by
# accident) and its gateway backend is wired only when MUSE_BASE_URL is
# non-empty. UNLIKE `minor`, muse is a Profile-machinery core role: its model
# + knobs render through profile_env from the shape's own overrides (thor-muse
# declares model/gpu_mem_util/max_model_len/...), so the activation env here
# carries ONLY the base-URL wiring — never a served name or budget knob.
OPT_IN_CORE_ACTIVATION_ENV: dict[str, dict[str, str]] = {
    "muse": {
        "MUSE_BASE_URL": "http://vllm-muse:8000",
    },
    # `worker` mirrors `muse` exactly: the vllm-worker service is parked behind
    # the "worker" Docker Compose profile in the base fleet template, and its
    # gateway backend is wired only when WORKER_BASE_URL is non-empty. Its model
    # + budget knobs render through profile_env from a worker-hosting shape's
    # own overrides (thor-worker), so the activation env carries ONLY the
    # base-URL wiring — never a served name or budget knob.
    "worker": {
        "WORKER_BASE_URL": "http://vllm-worker:8000",
    },
    # `associate` mirrors `muse`/`worker` exactly: the vllm-associate service
    # is parked behind the "associate" Docker Compose profile in the base
    # fleet template (lightning-on-orin plan t7), and its gateway backend is
    # wired only when ASSOCIATE_BASE_URL is non-empty. Its model + budget
    # knobs render through profile_env from an associate-hosting shape's own
    # overrides, so the activation env carries ONLY the base-URL wiring.
    "associate": {
        "ASSOCIATE_BASE_URL": "http://vllm-associate:8000",
    },
    # `innereye` (issue #82) mirrors the three above STRUCTURALLY, and is
    # registered here for the same all-or-nothing reason every other
    # role-keyed table is: `shape_env` indexes BOTH this table and
    # OPT_IN_CORE_COMPOSE_PROFILE below with a bare `[role]` for every
    # OPT_IN_CORE_ROLES member a shape hosts, so a name present in that tuple
    # but absent here is a KeyError the moment an innereye-hosting shape
    # exists.
    #
    # DECLARATION ONLY, and honestly incomplete until the rest of the plan
    # lands: the `comfyui` service, its `innereye` compose-profile gate, and
    # the gateway-side reader for INNEREYE_BASE_URL (an `_optional_backend`
    # in lobes/gateway/_config.py) are all separate tasks. Until they land
    # this pair is inert — no built-in shape hosts the role, so nothing
    # indexes it and no golden renders it.
    "innereye": {
        "INNEREYE_BASE_URL": "http://comfyui:8188",
    },
    # `decider` carries no FIXED activation env: its wiring is the per-domain
    # DECIDER_DOMAINS list, derived from the shape's own [decider_domains.*]
    # data by decider_domains_env below. The empty entry keeps this table
    # total over OPT_IN_CORE_ROLES (shape_env indexes it with a bare [role]).
    "decider": {},
}
OPT_IN_CORE_COMPOSE_PROFILE: dict[str, str] = {
    "muse": "muse",
    "worker": "worker",
    "associate": "associate",
    "innereye": "innereye",
    # Every generated decider-<domain> service sits behind this one profile.
    "decider": "decider",
}


# --- decider domains: one sidecar service per declared domain (t8) -----------
#
# The decider role's serving units are data (Shape.decider_domains), so their
# services cannot live in a static template: each domain renders a
# `decider-<domain>` service into the GENERATED docker-compose.shape.yml, built
# from Dockerfile.decider, publishing NO host port (`expose` only — the gateway
# is the sole way in, the sidecar has no auth), depending on nothing and
# depended on by nothing (issue #222), and capped by the domain's own
# `mem_limit` (on a unified-memory Jetson the GPU allocations count against the
# container's cgroup). The gateway learns the set from DECIDER_DOMAINS —
# `name=http://decider-<name>:8000` pairs, comma-separated, declaration order.
DECIDER_SERVICE_PREFIX = "decider-"
DECIDER_PORT = 8000
DECIDER_DOCKERFILE = "Dockerfile.decider"
#: The image each sidecar backend builds from (t21): ``clef-vllm`` needs the
#: vLLM 0.31 pooling-runner image; ``clef``/``strands`` share the transformers one.
DECIDER_DOCKERFILES: dict[str, str] = {
    "clef": DECIDER_DOCKERFILE,
    "strands": DECIDER_DOCKERFILE,
    "clef-vllm": "Dockerfile.decider-vllm",
}
DECIDER_DOMAINS_KEY = "DECIDER_DOMAINS"
# odm t7: each domain's checkpoint (`model[@revision]`), for the gateway's
# /capabilities `decider.domains` advert and the mesh announcement's per-domain
# fingerprint (lobes.roles.decider_domain_advert reads it).
DECIDER_DOMAIN_MODELS_KEY = "DECIDER_DOMAIN_MODELS"
# Each domain's SERVED window (`name=max_model_len`, only the domains that
# declare one), rendered beside DECIDER_DOMAIN_MODELS for the gateway: the
# sidecar's own DECIDER_MAX_MODEL_LEN lives in its service env, which the
# gateway never sees, so without this the /capabilities `decider.context` and
# each domain's fingerprint `max_model_len` reported the catalog's native
# ceiling (lobes.roles.decider_domain_contexts reads it).
DECIDER_DOMAIN_CONTEXTS_KEY = "DECIDER_DOMAIN_CONTEXTS"
# The role-level `decider` advert's model (lobes.gateway._config reads it; it
# falls back to the catalog's decider, Clef W4A16, when unset). Rendered from
# the domain the gateway treats as the decider backend -- `general`, else the
# first declared domain -- so a shape serving another checkpoint does not
# advertise Clef at the role level (found live on orin-decider-nemotron,
# 2026-12-18). Path-routed only: it never appears on /v1/models.
DECIDER_SERVED_NAME_KEY = "DECIDER_SERVED_NAME"
#: DECLARED (#108): a 27B decision checkpoint's load on a unified-memory board.
# Declared load window (900s) PLUS the lane-safety boot hold's maximum (180s:
# LOBES_BOOT_DELAY_S 120 + an unlisted lane's len(order) x stagger, <= 60), so
# the healthcheck cannot flag a lane that is still deliberately holding.
DECIDER_DEFAULT_START_PERIOD = "1080s"


def decider_service(domain: str) -> str:
    """The compose service (and container suffix) serving one decider domain."""
    return DECIDER_SERVICE_PREFIX + domain


def decider_domain_url(domain: str) -> str:
    """The in-network origin the gateway dials for one decider domain."""
    return f"http://{decider_service(domain)}:{DECIDER_PORT}"  # NOSONAR python:S5332


def hosted_decider_domains(shape: Shape, profile: Profile) -> tuple[str, ...]:
    """The decider domains a (shape, card) pair actually serves, in declaration order.

    Empty unless the shape hosts ``decider``, the card leaves it feasible (a
    ``base.toml``-style veto wins), and the shape declares at least one domain.
    """
    if not shape.hosts_role(DECIDER_ROLE):
        return ()
    if not compose_profile(shape, profile).role(DECIDER_ROLE).feasible:
        return ()
    return tuple(shape.decider_domains)


def _decider_checkpoint(spec: Mapping[str, str]) -> str:
    """``model@revision`` when the domain pins a revision, else ``model``."""
    return f"{spec['model']}@{spec['revision']}" if spec.get("revision") else spec["model"]


def _decider_served_context(spec: Mapping[str, str]) -> int:
    """The input window a caller may actually send to one domain.

    A native vLLM decision engine reserves one token for the readout
    (``max_model_len - 1`` input tokens per read), so its advert is one less than
    the engine flag; a sidecar's ``max_model_len`` is already the input window.
    """
    window = int(spec["max_model_len"])
    return window - 1 if spec["backend"] in DECIDER_NATIVE_BACKENDS else window


def decider_domains_env(shape: Shape, profile: Profile) -> dict[str, str]:
    """``DECIDER_DOMAINS`` (``general=http://decider-general:8000,...``),
    ``DECIDER_DOMAIN_MODELS`` (``general=<model[@revision]>,...``),
    ``DECIDER_SERVED_NAME`` (the ``general`` domain's model, else the first
    domain's) and — only
    when some domain declares ``max_model_len`` — ``DECIDER_DOMAIN_CONTEXTS``
    (``general=16384,...``), or ``{}``."""
    domains = hosted_decider_domains(shape, profile)
    if not domains:
        return {}
    value = ",".join(f"{domain}={decider_domain_url(domain)}" for domain in domains)
    models = ",".join(
        f"{domain}={_decider_checkpoint(shape.decider_domains[domain])}" for domain in domains
    )
    backend_domain = "general" if "general" in domains else domains[0]
    env = {
        DECIDER_DOMAINS_KEY: value,
        DECIDER_DOMAIN_MODELS_KEY: models,
        DECIDER_SERVED_NAME_KEY: shape.decider_domains[backend_domain]["model"],
    }
    contexts = ",".join(
        f"{domain}={_decider_served_context(shape.decider_domains[domain])}"
        for domain in domains
        if "max_model_len" in shape.decider_domains[domain]
    )
    if contexts:
        env[DECIDER_DOMAIN_CONTEXTS_KEY] = contexts
    return env


def _decider_gpu_lines(gpu_access: str) -> list[str]:
    """How a generated decider service asks for the GPU, per the card's ``gpu_access``.

    The same two forms every other GPU lane ends up with: the shipped
    templates' ``deploy.resources.reservations.devices`` request by default,
    and ``runtime: nvidia`` on a csv-mode card (``gpu_access = "runtime"``),
    which refuses the devices request at container create. The base lanes get
    the second form from the generated GPU override (``!reset`` deploy); a
    decider service is itself generated, so it is rendered in its final form
    here rather than patched afterwards.
    """
    if gpu_access == GPU_ACCESS_RUNTIME:
        return ["    runtime: nvidia"]
    return [
        "    deploy:",
        "      resources:",
        "        reservations:",
        "          devices:",
        "            - { driver: nvidia, count: all, capabilities: [gpu] }",
    ]


def _boot_hold_env(service: str) -> list[str]:
    """Lane-safety boot hold (mg-logwrap): a decider service has no env_file, so
    the knobs are passed through explicitly."""
    return [
        "MG_LOG_DIR=/logs/model-gear",
        f"MG_LOG_NAME={service}",
        "LOBES_BOOT_DELAY_S=${LOBES_BOOT_DELAY_S:-120}",
        "LOBES_BOOT_ORDER=${LOBES_BOOT_ORDER:-}",
        "LOBES_BOOT_STAGGER_S=${LOBES_BOOT_STAGGER_S:-20}",
    ]


def _decider_healthcheck_lines(spec: Mapping[str, str]) -> list[str]:
    return [
        "    expose:",
        f'      - "{DECIDER_PORT}"',
        "    healthcheck:",
        f'      test: ["CMD", "curl", "-f", "http://localhost:{DECIDER_PORT}/health"]',
        "      interval: 30s",
        "      timeout: 10s",
        "      retries: 5",
        f"      start_period: {spec.get('start_period', DECIDER_DEFAULT_START_PERIOD)}",
    ]


def native_decider_command(spec: Mapping[str, str]) -> list[str]:
    """The ``vllm serve`` argv for a ``vllm-systemone`` domain (the engine's own
    POST /v1/systemone; no lobes sidecar).

    The checkpoint id is the FIRST served name, so every reply names the real
    model; ``served_aliases`` are extra names the engine also accepts (callers
    that hard-code ``"model": "clef"``). vLLM reserves one token for the decision
    readout, so ``max_model_len`` is also the batched-token budget: one read must
    fit in one scheduling step (docs/evidence/2026-12-17-spike-nemotron-decision-8b-orin.txt).
    """
    argv = ["vllm", "serve", spec["model"]]
    if "revision" in spec:
        argv += ["--revision", spec["revision"]]
    names = [spec["model"], *filter(None, spec.get("served_aliases", "").split(","))]
    # All interfaces INSIDE the container: the gateway dials it over the compose
    # network. No host port is published (`expose` only), the same as every lane.
    in_container_any = "0.0.0.0"  # nosec B104
    argv += ["--served-model-name", *names, "--host", in_container_any]
    argv += ["--port", str(DECIDER_PORT)]
    if "dtype" in spec:
        argv += ["--dtype", spec["dtype"]]
    if "max_model_len" in spec:
        argv += ["--max-model-len", spec["max_model_len"]]
        argv += ["--max-num-batched-tokens", spec["max_model_len"]]
    if "gpu_mem_util" in spec:
        argv += ["--gpu-memory-utilization", spec["gpu_mem_util"]]
    if "kv_cache_memory_bytes" in spec:
        argv += ["--kv-cache-memory-bytes", spec["kv_cache_memory_bytes"]]
    return argv


def _native_decider_service_lines(
    domain: str, spec: Mapping[str, str], gpu_access: str
) -> list[str]:
    """One ``vllm-systemone`` domain: the pinned engine image, run directly."""
    service = decider_service(domain)
    environment = [
        "HF_HOME=/root/.cache/huggingface",
        "HF_TOKEN=${HF_TOKEN:-}",
        "HF_HUB_DISABLE_XET=1",
        "NVIDIA_VISIBLE_DEVICES=all",
        "NVIDIA_DISABLE_REQUIRE=1",
        *_boot_hold_env(service),
        "VLLM_CACHE_ROOT=${LOBES_VLLM_CACHE_ROOT:-/cache/vllm}",
        "FLASHINFER_WORKSPACE_BASE=${LOBES_FLASHINFER_WORKSPACE_BASE:-/cache/flashinfer}",
    ]
    lines = [
        f"  {service}:",
        f"    image: {spec['image']}",
        f"    container_name: model-gear-{service}",
        f'    profiles: ["{OPT_IN_CORE_COMPOSE_PROFILE[DECIDER_ROLE]}"]',
        "    restart: unless-stopped",
        f'    mem_limit: "{spec["mem_limit"]}"',
        *_decider_gpu_lines(gpu_access),
        "    ipc: host",
        "    environment:",
    ]
    lines += [f'      - "{entry}"' for entry in environment]
    lines += [
        "    volumes:",
        "      - ${HF_CACHE:-${HOME:-/root}/.cache/huggingface}:/root/.cache/huggingface",
        "      - ${MODEL_GEAR_LOG_DIR:-./logs}:/logs/model-gear",
        "      - ./mg-logwrap.sh:/usr/local/bin/mg-logwrap:ro",
        f"      - ${{LOBES_COMPILE_CACHE_DIR:-./compile-cache}}/{service}:/cache/vllm",
        f"      - ${{LOBES_COMPILE_CACHE_DIR:-./compile-cache}}/{service}-flashinfer"
        ":/cache/flashinfer",
        '    entrypoint: ["bash", "/usr/local/bin/mg-logwrap"]',
        "    command: [" + ", ".join(f'"{a}"' for a in native_decider_command(spec)) + "]",
    ]
    return lines + _decider_healthcheck_lines(spec)


def _decider_service_lines(domain: str, spec: Mapping[str, str], gpu_access: str) -> list[str]:
    if spec["backend"] in DECIDER_NATIVE_BACKENDS:
        return _native_decider_service_lines(domain, spec, gpu_access)
    service = decider_service(domain)
    environment = [
        f"DECIDER_BACKEND={spec['backend']}",
        f"DECIDER_MODEL={spec['model']}",
    ]
    if "revision" in spec:
        environment.append(f"DECIDER_REVISION={spec['revision']}")
    if "device" in spec:
        environment.append(f"DECIDER_DEVICE={spec['device']}")
    if "gpu_mem_util" in spec:
        environment.append(f"DECIDER_GPU_MEM_UTIL={spec['gpu_mem_util']}")
    if "max_model_len" in spec:
        environment.append(f"DECIDER_MAX_MODEL_LEN={spec['max_model_len']}")
    if "kv_cache_memory_bytes" in spec:
        environment.append(f"DECIDER_KV_CACHE_MEMORY_BYTES={spec['kv_cache_memory_bytes']}")
    environment += [
        f"DECIDER_PORT={DECIDER_PORT}",
        "HF_HOME=/root/.cache/huggingface",
        "HF_TOKEN=${HF_TOKEN:-}",
        # An uncapped hf-xet download OOM-killed a lane on the zero-swap Orin.
        "HF_HUB_DISABLE_XET=1",
        "NVIDIA_VISIBLE_DEVICES=all",
        "NVIDIA_DISABLE_REQUIRE=1",
        *_boot_hold_env(service),
    ]
    runs_vllm = spec["backend"] == "clef-vllm"
    if runs_vllm:
        # Lane-safety t8: clef-vllm runs vLLM in-process (LLM(...)), so it has a
        # torch_compile_cache to keep. Off value /root/.cache/vllm = writable layer.
        environment.append("VLLM_CACHE_ROOT=${LOBES_VLLM_CACHE_ROOT:-/cache/vllm}")
        # Lane-safety d7: FlashInfer's JIT cache lives under $HOME, outside
        # VLLM_CACHE_ROOT (vllm#62149). Off value /root = the writable layer.
        environment.append(
            "FLASHINFER_WORKSPACE_BASE=${LOBES_FLASHINFER_WORKSPACE_BASE:-/cache/flashinfer}"
        )
    lines = [
        f"  {service}:",
        "    build:",
        "      context: .",
        f"      dockerfile: {DECIDER_DOCKERFILES[spec['backend']]}",
        "      args:",
        "        MODEL_GEAR_VERSION: ${MODEL_GEAR_VERSION:-}",
        "        LOBES_DEV_INDEX_URL: ${GATEWAY_PIP_EXTRA_INDEX_URL:-}",
        f"    container_name: model-gear-{service}",
        f'    profiles: ["{OPT_IN_CORE_COMPOSE_PROFILE[DECIDER_ROLE]}"]',
        "    restart: unless-stopped",
        f'    mem_limit: "{spec["mem_limit"]}"',
        *_decider_gpu_lines(gpu_access),
        "    ipc: host",
        "    environment:",
    ]
    lines += [f'      - "{entry}"' for entry in environment]
    lines += [
        "    volumes:",
        "      - ${HF_CACHE:-${HOME:-/root}/.cache/huggingface}:/root/.cache/huggingface",
        "      - ${MODEL_GEAR_LOG_DIR:-./logs}:/logs/model-gear",
        "      - ./mg-logwrap.sh:/usr/local/bin/mg-logwrap:ro",
    ]
    if runs_vllm:
        lines.append(f"      - ${{LOBES_COMPILE_CACHE_DIR:-./compile-cache}}/{service}:/cache/vllm")
        lines.append(
            f"      - ${{LOBES_COMPILE_CACHE_DIR:-./compile-cache}}/{service}-flashinfer"
            ":/cache/flashinfer"
        )
    lines += [
        '    entrypoint: ["bash", "/usr/local/bin/mg-logwrap"]',
        # The image ENTRYPOINT (Dockerfile.decider / .decider-vllm), respelled.
        '    command: ["python3", "-m", "lobes.decider_sidecar.server"]',
    ]
    return lines + _decider_healthcheck_lines(spec)


def decider_compose_lines(shape: Shape, profile: Profile) -> list[str]:
    """The ``services:`` entries for every hosted decider domain, or ``[]``.

    Rendered into the generated docker-compose.shape.yml by ``lobes init``.
    Pure. Every attribute line is indented four or more spaces, so the stdlib
    service-key scan in :mod:`lobes.runtime._compose` reads exactly one key per
    domain.
    """
    domains = hosted_decider_domains(shape, profile)
    if not domains:
        return []
    lines = [
        "  # Decider domains (orin-decision-models): one sidecar per domain, built from",
        f"  # {DECIDER_DOCKERFILE}. NO host port (`expose` only — the sidecar has no auth,",
        "  # the gateway is the sole way in), no start-order edge either way (issue #222), and",
        "  # a per-domain mem_limit (Jetson GPU memory counts against the cgroup). The",
        f"  # gateway reaches them through {DECIDER_DOMAINS_KEY} in .env.",
    ]
    if any(spec["backend"] == "clef-vllm" for spec in shape.decider_domains.values()):
        lines.append(
            f"  # clef-vllm domains build from {DECIDER_DOCKERFILES['clef-vllm']} instead."
        )
    if any(spec["backend"] in DECIDER_NATIVE_BACKENDS for spec in shape.decider_domains.values()):
        lines.append(
            "  # vllm-systemone domains run their pinned engine image directly: the engine"
        )
        lines.append("  # serves POST /v1/systemone itself, so no sidecar is built.")
    for domain in domains:
        lines += _decider_service_lines(domain, shape.decider_domains[domain], profile.gpu_access)
    return lines


# --- the ENGINE axis: which compose lane actually serves a role -------------
#
# Every role's service was, until 2026-08-23, a vLLM lane, so ROLE_SERVICE above
# could be a flat role -> service constant. The catalog now DECLARES an engine
# per gear (lobes/catalog.py's `engine` field / `serves_with_vllm`, plan t3), and
# a llama.cpp GGUF gear is served by `llama-server`, not `vllm serve` — a
# different container, a different flag surface, a different compose service.
#
# So the service a role resolves to is a function of (role, the model composed
# for it), not of the role alone. The ENGINE itself is resolved by
# :func:`lobes.profiles.render.role_engine`, straight off the catalog entry for
# that model id — this module only maps the answer onto a compose service, the
# same way ``render.py`` maps it onto the lane's ``.env`` activation keys.
#
# role -> its llama.cpp compose service, for the roles that HAVE an alternative
# engine lane at all. Today only `cortex` does (`llamacpp-primary` in the fleet
# template, parked behind the `llamacpp` compose profile). Mirrors the shipped
# template exactly, same design as ROLE_SERVICE, and verified against the real
# compose file by tests/test_shape_goldens.py.
LLAMA_CPP_ROLE_SERVICE: dict[str, str] = {
    "cortex": "llamacpp-primary",
}


def role_service(role: str, rp: RoleProfile) -> str:
    """The compose service that serves ``role`` given the model composed for it.

    :data:`ROLE_SERVICE` for every vLLM gear (i.e. everything that predates the
    engine axis); the role's alternative-engine lane otherwise.

    A non-vLLM model on a role with NO alternative lane is a LOAD ERROR rather
    than a silent fall-back to the vLLM service: serving a GGUF through
    ``vllm serve`` cannot work, and the failure would otherwise surface as an
    unexplained container crash-loop long after the profile was written.
    """
    engine = role_engine(rp)
    if engine == ENGINE_VLLM:
        return ROLE_SERVICE[role]
    if engine == ENGINE_LLAMA_CPP and role in LLAMA_CPP_ROLE_SERVICE:
        return LLAMA_CPP_ROLE_SERVICE[role]
    raise ModelGearError(
        code=EXIT_USER_ERROR,
        message=(
            f"role {role!r} declares model {rp.model!r}, which the catalog serves with "
            f"{engine!r} — but no {engine!r} compose lane exists for that role"
        ),
        remediation=(
            f"serve {role!r} with a vLLM gear, or add a {engine!r} lane for it to "
            "lobes/templates/fleet/docker-compose.yml and LLAMA_CPP_ROLE_SERVICE"
        ),
    )


def _overlay(base: RoleProfile, override: RoleProfile) -> RoleProfile:
    """Compose a shape's per-role budget override onto the card profile's role.

    The override WINS field-by-field wherever it takes a position (a non-``None``
    knob or ``model``); every field the override is silent on flows through from
    the card ``base`` unchanged. Feasibility is deliberately NOT the override's
    to set: whether a hosted role is feasible is the card
    :class:`~lobes.profiles.schema.Profile`'s call (a shape only re-derives
    budget), so ``feasible`` always comes from ``base``.
    """
    merged: dict = {}
    for f in fields(RoleProfile):
        if f.name == "feasible":
            merged["feasible"] = base.feasible
            continue
        override_value = getattr(override, f.name)
        merged[f.name] = override_value if override_value is not None else getattr(base, f.name)
    return RoleProfile(**merged)


# Roles that MAY declare a `declared_peak_gib` figure (schema.KNOB_LANE_ROLES'
# entry for that knob -- today just `innereye`). Read ONCE here rather than
# re-deriving it inline so the single reference this module makes to the knob
# is easy to grep for.
_PEAK_DECLARABLE_ROLES: frozenset[str] = KNOB_LANE_ROLES.get("declared_peak_gib", frozenset())


def compose_profile(shape: Shape, profile: Profile) -> Profile:
    """The synthetic per-role :class:`Profile` a (shape, card) pair resolves to.

    Composes the deployment-shape axis (which roles this box HOSTS) with the
    per-machine axis (how each role is TUNED):

    * a core role the shape HOSTS -> the card's
      :class:`~lobes.profiles.schema.RoleProfile`, with the shape's budget
      override (if any) overlaid (:func:`_overlay`);
    * a DEFAULT core role the shape DROPS -> ``RoleProfile(feasible=False)``
      -- the box does not serve it, so it renders the #110 flagged-off marker
      (``<PREFIX>_FEASIBLE=false``) and no model/knobs;
    * an OPT-IN core role (:data:`OPT_IN_CORE_ROLES` -- ``muse``/``worker``/``associate``) the shape
      does NOT host -> the card's own declaration passes through VERBATIM
      (usually: undeclared -> renders nothing). No flagged-off marker is
      forced: the gateway already treats an UNWIRED opt-in backend as
      infeasible by default (``OPT_IN_BACKENDS`` in
      :mod:`lobes.gateway._config`), so the marker would be redundant -- and
      omitting it is exactly what keeps the whole-brain ``machine-as-brain``
      rendering byte-identical to the bare card profile (the identity
      invariant the goldens pin), muse or no muse.

    Only the five Profile-machinery core roles (:data:`ROLES`) carry ``.env``
    knobs; ``stt``/``tts`` are audio-overlay sidecars handled by
    :func:`shape_services`, not here. Pure.

    The card's non-role ``host_env`` and ``gpu_access`` declarations
    (:attr:`~lobes.profiles.schema.Profile.host_env` /
    :attr:`~lobes.profiles.schema.Profile.gpu_access`) pass through: each
    states a fact about the BOX (its ``/proc/stat`` accounting, say, or which
    compose syntax its container runtime accepts), so every shape rendered over
    that card inherits them, ``machine-as-brain`` included (which is what keeps
    the identity-shape invariant true on a card that declares either). The one
    exception is a key the SHAPE also declares in its own ``[host_env]``
    (:attr:`~lobes.profiles.shapes.Shape.host_env`): that key depends on what
    the shape hosts — ``LOBES_BOOT_ORDER`` names hosted lanes — so the shape's
    value wins. Because such a key can then differ between two shapes on one
    card, and a re-render only ever writes keys, EVERY shape renders every key
    any built-in shape declares (:func:`lobes.profiles.render.shape_host_env_keys`):
    the shape's value, else the card's, else the documented default
    (:data:`lobes.profiles.render.SHAPE_HOST_ENV_DEFAULTS`). Without that,
    ``orin-associate`` then ``spark-lobe`` on a Spark would leave
    ``LOBES_BOOT_ORDER=associate`` behind in ``.env``.
    """
    roles: dict[str, RoleProfile] = {}
    for role in ROLES:
        if role == DECIDER_ROLE and shape.hosts_role(role) and not shape.decider_domains:
            # Hosted but UNWIRED: a decider-hosting shape that declares no
            # domain has nothing to serve, so it says so explicitly instead of
            # leaving a feasible role with no backend behind it.
            roles[role] = RoleProfile(feasible=False)
        elif shape.hosts_role(role):
            # Opt-in core roles take the SAME overlay as the default ones: a
            # card that is SILENT on the role leaves RoleProfile's feasible=True
            # default in place, so the shape's override lands; a card that
            # EXPLICITLY vetoes it (base.toml, the conservative fallback) keeps
            # that veto, which is the whole point of the fallback. An earlier
            # unconditional-feasible overlay here bypassed base's vetoes for
            # muse, worker and associate alike.
            roles[role] = _overlay(profile.role(role), shape.override(role))
        elif role in OPT_IN_CORE_ROLES:
            # Pass the card's opt-in-role declaration through unchanged (a
            # base.toml veto keeps its marker; an undeclared role renders
            # nothing; a feasible role's own knobs -- e.g. innereye's
            # `declared_peak_gib` -- pass through too) -- see the docstring's
            # third bullet, and see `overcommitted_groups`/
            # `_counts_toward_clash` for the one place that field is actually
            # CONSUMED (never here -- this is unconditional passthrough,
            # unchanged from before that knob existed).
            if role in profile.roles:
                roles[role] = profile.role(role)
        else:
            roles[role] = RoleProfile(feasible=False)
    return Profile(
        name=f"{shape.name}@{profile.name}",
        summary=f"shape={shape.name} card={profile.name}",
        roles=roles,
        # Every key ANY built-in shape declares is rendered by EVERY shape (its
        # documented default when neither the card nor this shape declares it),
        # so a shape switch overwrites it rather than leaving the previous
        # shape's value behind in .env (render.shape_host_env_keys).
        host_env={**shape_host_env_defaults(), **profile.host_env, **shape.host_env},
        gpu_access=profile.gpu_access,
    )


def _counts_toward_clash(role: str, rp: RoleProfile) -> bool:
    """Whether a HOSTED, FEASIBLE role member counts toward a co-residency clash.

    Almost always yes -- this exists for exactly one case: a role that CAN
    declare a ``declared_peak_gib`` figure (today only ``innereye``, since it
    has no ``gpu_mem_util`` fraction to fall back on -- see that field's
    docstring in :mod:`lobes.profiles.schema`) but whose card has not
    actually declared one. The veto is operator-declaration-driven, never
    arithmetic: it never sums ``declared_peak_gib`` with anything, and never
    compares it against a card's total memory. This is its ONLY reference
    outside the knob's own schema/render plumbing, and all it does is check
    PRESENCE -- an un-declared peak on a peak-capable role is treated the
    same way an infeasible role already is: not a clash, because there is
    nothing here to weigh it against.
    """
    if role in _PEAK_DECLARABLE_ROLES and rp.declared_peak_gib is None:
        return False
    return True


def overcommitted_groups(shape: Shape, profile: Profile) -> tuple[ExclusiveRoles, ...]:
    """The card's mutually-exclusive role groups this ``shape`` would OVER-HOST.

    A card declares co-residency as data
    (:attr:`~lobes.profiles.schema.Profile.exclusive_roles`): "this board can
    serve either of these, never both at once". Feasibility cannot express
    that — it is per-role, and both members are genuinely feasible — so a
    shape that hosts every feasible role (``machine-as-brain``, the default a
    bare ``lobes init`` resolves) will happily render a deployment that
    over-commits the board's memory and crash-loops at boot.

    This is the predicate that catches it, and it is entirely DATA-DRIVEN:
    nothing here matches a card name, a role name or a shape name. A group is
    over-hosted when the composed (shape, card) pair would actually RUN more
    than one of its members — i.e. the shape hosts the role AND the card still
    marks it feasible (:func:`compose_profile` is the single source of truth
    for both, so a shape-dropped or card-vetoed role never counts). One
    member, or none, is fine.

    Pure, and empty for every card that declares no group at all — which is
    every built-in profile but ``orin``.
    """
    composed = compose_profile(shape, profile)
    over: list[ExclusiveRoles] = []
    for group in profile.exclusive_roles:
        hosted = [
            role
            for role in group.roles
            if shape.hosts_role(role)
            and composed.role(role).feasible
            and _counts_toward_clash(role, composed.role(role))
        ]
        if len(hosted) > 1:
            over.append(group)
    return tuple(over)


def lane_key(lane: str, suffix: str) -> str:
    """The lane env key -- the one spelling in :mod:`lobes.lane_keys`."""
    return lane_env_key(lane, suffix)


# Shape lane knob -> the overlay's env-key suffix (docker-compose.embed.yml).
_LANE_KNOB_ENV = (
    ("gpu_mem_util", "GPU_MEM_UTIL"),
    ("max_model_len", "MAX_MODEL_LEN"),
    ("mem_limit", "MEM_LIMIT"),
    ("tested_on", "TESTED_ON"),
)
LANE_KNOB_SUFFIXES = tuple(suffix for _, suffix in _LANE_KNOB_ENV)


def _lane_env(shape: Shape) -> dict[str, str]:
    """Each hosted lane's gateway wire and declared knobs."""
    env: dict[str, str] = {}
    for lane in shape.lanes:
        env[lane_key(lane, "BASE_URL")] = f"http://embed-{lane}:8000"
        for knob, suffix in _LANE_KNOB_ENV:
            if knob in shape.lane_knobs.get(lane, {}):
                env[lane_key(lane, suffix)] = str(shape.lane_knobs[lane][knob])
    return env


def _gateway_only_audio_env(shape: Shape) -> dict[str, str]:
    """A shape that hosts NOTHING (gateway-only) declares the audio lanes off.

    Absent STT/TTS_FEASIBLE reads as a sleeping lobe (feasible:true,
    ready:false) by design, which is right for a box that may come to host
    audio but wrong for one that never will: live 2026-11-10 the gateway-only
    `core` advertised stt/tts as not-ready lanes it can never serve. Shapes
    that host anything keep the sleeping-lobe default byte for byte.
    """
    if shape.hosts or shape.lanes:
        return {}
    return {f"{role.upper()}_FEASIBLE": "false" for role in AUDIO_ROLES}


def shape_env(shape: Shape, profile: Profile) -> dict[str, str]:
    """The ``.env`` projection for a (shape, card) pair.

    Passthrough of :func:`lobes.profiles.render.profile_env` over the composed
    :class:`Profile` (:func:`compose_profile`) -- never a reimplementation of
    the role -> env mapping -- plus, for each **hosted opt-in role**, the
    activation keys that actually bring its gear up
    (:data:`OPT_IN_ACTIVATION_ENV` + :data:`OPT_IN_COMPOSE_PROFILE`): without
    them the service stays parked behind its Compose profile and the gateway
    leaves the backend unwired (Qodo find on PR #121). For the whole-brain
    ``machine-as-brain`` shape (hosts every role, no overrides, no opt-in gear)
    it equals ``profile_env(profile)`` plus the shape-declared ``host_env``
    keys' defaults the card does not declare (:func:`compose_profile`), which
    is the invariant the goldens pin.
    """
    composed = compose_profile(shape, profile)
    env = profile_env(composed)
    # profile_env already emits COMPOSE_PROFILES for any role the COMPOSED
    # profile serves on a non-vLLM engine (its lane is compose-profile-gated
    # too — see render.LLAMA_CPP_COMPOSE_PROFILE). Seed from it rather than
    # assigning over it, or hosting an opt-in gear alongside such a role would
    # silently un-gate the wrong service.
    compose_profiles = [entry for entry in env.pop("COMPOSE_PROFILES", "").split(",") if entry]
    compose_profiles += [
        OPT_IN_COMPOSE_PROFILE[role] for role in OPT_IN_ROLES if shape.hosts_role(role)
    ]
    for role in OPT_IN_ROLES:
        if shape.hosts_role(role):
            env.update(OPT_IN_ACTIVATION_ENV[role])
    # A hosted opt-in CORE role (muse) activates the same way — its service is
    # compose-profile-gated and its gateway backend needs the *_BASE_URL wire —
    # but ONLY when the composed profile leaves it feasible: a card that vetoes
    # muse (base.toml's conservative feasible=false) must not have the shape
    # start a 31B anyway. (Its model/knobs already rendered via profile_env
    # from the shape's own overrides — see OPT_IN_CORE_ACTIVATION_ENV.)
    for role in OPT_IN_CORE_ROLES:
        if shape.hosts_role(role) and composed.role(role).feasible:
            env.update(OPT_IN_CORE_ACTIVATION_ENV[role])
            compose_profiles.append(OPT_IN_CORE_COMPOSE_PROFILE[role])
    # Decider: its wiring is the per-domain list, derived from the shape's data.
    env.update(decider_domains_env(shape, profile))
    # Specialist embed/rerank lanes (orin-embedding-specialist): each hosted
    # lane is un-gated by its own compose profile (the overlay's service is
    # `embed-<lane>`), and wired into the gateway by its <LANE>_BASE_URL. Only
    # HOSTED lanes are wired, so the gateway sees exactly the hosted set.
    compose_profiles += list(shape.lanes)
    env.update(_lane_env(shape))
    env.update(_gateway_only_audio_env(shape))
    if compose_profiles:
        env["COMPOSE_PROFILES"] = ",".join(compose_profiles)
    return env


def shape_services(shape: Shape, profile: Profile) -> tuple[str, ...]:
    """The compose services a (shape, card) pair actually brings up, sorted.

    A core role the shape drops -- or one the card marks infeasible -- has no
    service here (the "dropped role -> no running service" contract). The
    gateway always fronts the fleet; the realtime bridge comes up with the audio
    overlay. The opt-in `minor` gear (:data:`OPT_IN_ROLES`) has no card-level
    feasibility of its own -- unlike the four core roles, it is never
    conditioned on ``profile.role(...).feasible`` -- so it is added whenever
    the shape hosts it, exactly like the audio roles.
    """
    services = {GATEWAY_SERVICE}
    composed = compose_profile(shape, profile)
    for role in ROLES:
        role_profile = composed.role(role)
        if role == DECIDER_ROLE:
            # One generated service per hosted domain, never ROLE_SERVICE's.
            services.update(decider_service(d) for d in hosted_decider_domains(shape, profile))
            continue
        if shape.hosts_role(role) and role_profile.feasible:
            # Engine-aware: a role whose composed model is a non-vLLM gear runs
            # its own lane, never ROLE_SERVICE's vLLM one (see role_service).
            services.add(role_service(role, role_profile))
    audio_hosted = False
    for role in AUDIO_ROLES:
        if shape.hosts_role(role):
            services.add(ROLE_SERVICE[role])
            audio_hosted = True
    if audio_hosted:
        services.add(REALTIME_SERVICE)
    for role in OPT_IN_ROLES:
        if shape.hosts_role(role):
            services.add(ROLE_SERVICE[role])
    return tuple(sorted(services))


@dataclass(frozen=True)
class ShapeRender:
    """The concrete artifacts a (shape, card) pair renders to -- the "compose/.env".

    ``env`` is the ``.env`` projection (core roles); ``services`` is the sorted
    set of services that will run. This is the read-only result ``lobes init
    --shape`` (t4) consumes. (The compose ``-f`` file list is deliberately NOT
    rendered here: the single chain authority is
    :func:`lobes.runtime._compose.compose_file_args` (issue #137) — a second
    file-list builder in this module drifted and was removed.)
    """

    shape: str
    card: str
    env: Mapping[str, str]
    services: tuple[str, ...]

    def env_text(self) -> str:
        """The sorted ``KEY=VALUE\\n`` ``.env`` projection -- the golden file format.

        Identical formatting to ``tests/goldens/regen.py``'s
        ``profile_env_text`` so a shape golden and a profile golden are the same
        shape of file (and ``machine-as-brain`` is the bare profile golden plus
        the shape-declared ``host_env`` defaults -- see :func:`compose_profile`).
        """
        lines = sorted(f"{key}={value}" for key, value in self.env.items())
        return "\n".join(lines) + "\n"


def render_shape(shape: Shape, profile: Profile) -> ShapeRender:
    """Render a (shape, card-profile) pair into its compose/.env artifacts.

    Pure function of ``(shape, profile, template)`` -- no GPU probe, no host
    read, no subprocess; runs identically on a GPU-less CI runner. This is the
    API ``lobes init --shape`` (t4) consumes.
    """
    return ShapeRender(
        shape=shape.name,
        card=profile.name,
        env=shape_env(shape, profile),
        services=shape_services(shape, profile),
    )
