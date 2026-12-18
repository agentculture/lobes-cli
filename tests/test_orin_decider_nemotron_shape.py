"""The ``orin-decider-nemotron`` shape and the native ``vllm-systemone`` decider backend.

orin-embed plus ``decider:general`` served by NVIDIA's Nemotron Decision-8B
(its own NVFP4 build since 2026-12-18) through vLLM's OWN ``POST /v1/systemone``
(no lobes sidecar), at the values the 2026-12-17/18 Orin runs measured.
"""

from __future__ import annotations

import pytest
import yaml

from lobes.catalog import ENGINE_VLLM_DECISION, SUPPORTED_MODELS, serves_with_vllm
from lobes.cli._commands import init as init_cmd
from lobes.cli._errors import ModelGearError
from lobes.profiles.loader import resolve_profile
from lobes.profiles.shape_render import (
    native_decider_command,
    overcommitted_groups,
    shape_env,
)
from lobes.profiles.shapes import Shape, builtin_shape_names, resolve_shape
from lobes.roles import _decider_domain_entry

_SHAPE = "orin-decider-nemotron"
_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
_REVISION = "c6b695cf42f0130b159163e580d1af765c9fd804"
_BF16 = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
_IMAGE = "vllm/vllm-openai@sha256:5a518e6015c5a32d379bb63d1c6ec8786ff9f540199c9da49ef7660ec0ffc2cc"


def _service() -> dict:
    rendered = init_cmd.render_shape_override(resolve_shape(_SHAPE), resolve_profile("orin"))
    return yaml.safe_load(rendered)["services"]["decider-general"]


def test_the_shape_is_built_in_and_mirrors_orin_decider() -> None:
    assert _SHAPE in builtin_shape_names()
    shape, clef = resolve_shape(_SHAPE), resolve_shape("orin-decider")
    assert shape.hosts == clef.hosts
    assert shape.lanes == clef.lanes
    assert shape.lane_knobs == clef.lane_knobs
    assert list(shape.decider_domains) == ["general"]


def test_the_domain_serves_the_catalogued_checkpoint_pinned() -> None:
    model = next(m for m in SUPPORTED_MODELS if m.id == _MODEL)
    domain = resolve_shape(_SHAPE).decider_domains["general"]
    assert domain["backend"] == "vllm-systemone"
    assert domain["model"] == model.id
    assert domain["revision"] == model.hf_revision == _REVISION
    assert model.engine == ENGINE_VLLM_DECISION
    assert model.task == "decide"
    # A decision model is never a generate gear, so `lobes switch` never offers it.
    assert not serves_with_vllm(model)


def test_the_engine_runs_from_the_pinned_image_with_no_sidecar() -> None:
    svc = _service()
    assert svc["image"] == _IMAGE
    assert "build" not in svc
    assert "ports" not in svc
    assert svc["expose"] == ["8000"]
    assert svc["entrypoint"] == ["bash", "/usr/local/bin/mg-logwrap"]
    assert svc["mem_limit"] == "32g"
    assert svc["command"][:3] == ["vllm", "serve", _MODEL]
    assert "lobes.decider_sidecar.server" not in " ".join(svc["command"])


def test_the_measured_budget_is_rendered() -> None:
    cmd = _service()["command"]

    def flag(name: str) -> str:
        return cmd[cmd.index(name) + 1]

    assert flag("--revision") == _REVISION
    # docs/evidence/2026-12-17-spike-nemotron-decision-8b-orin.txt: the default
    # util 0.92 was refused at boot; 0.38 booted beside the orin-embed lanes.
    assert flag("--gpu-memory-utilization") == "0.38"
    # One read must fit one scheduling step: both budgets are the same.
    assert flag("--max-model-len") == flag("--max-num-batched-tokens") == "16385"
    # bf16 activations: the NVFP4 build runs weight-only on the Orin's Ampere.
    assert flag("--dtype") == "bfloat16"
    # No --quantization: vLLM reads the checkpoint's own (modelopt_mixed).
    assert "--quantization" not in cmd


def test_replies_name_the_real_checkpoint_and_clef_callers_still_work() -> None:
    cmd = _service()["command"]
    names = cmd[cmd.index("--served-model-name") + 1 : cmd.index("--host")]
    # vLLM answers with the FIRST served name, so the substitution stays visible;
    # every current caller sends "model": "clef", which must keep resolving.
    assert names == [_MODEL, "clef"]


def test_the_gateway_is_wired_and_advertises_the_usable_window() -> None:
    env = shape_env(resolve_shape(_SHAPE), resolve_profile("orin"))
    assert env["DECIDER_DOMAINS"] == "general=http://decider-general:8000"
    assert env["DECIDER_DOMAIN_MODELS"] == f"general={_MODEL}@{_REVISION}"
    # vLLM reserves one token for the readout: 16385 - 1 input tokens per read.
    assert env["DECIDER_DOMAIN_CONTEXTS"] == "general=16384"
    # The role-level advert names the served checkpoint, not the catalog's
    # default decider (Clef) -- found live on the Orin, 2026-12-18.
    assert env["DECIDER_SERVED_NAME"] == _MODEL
    assert "decider" in env["COMPOSE_PROFILES"].split(",")


def test_the_bf16_build_stays_catalogued_as_the_rollback() -> None:
    bf16 = next(m for m in SUPPORTED_MODELS if m.id == _BF16)
    nvfp4 = next(m for m in SUPPORTED_MODELS if m.id == _MODEL)
    assert bf16.quantization == "none"
    assert (bf16.engine, bf16.task) == (nvfp4.engine, nvfp4.task)


def test_the_advert_carries_the_native_runtime() -> None:
    entry = _decider_domain_entry(f"{_MODEL}@{_REVISION}", True, 16384)
    # What vLLM resolves for the checkpoint on the Orin (2026-12-18 engine log).
    assert entry["quant"] == "modelopt_mixed"
    assert entry["fingerprint"]["runtime"] == ENGINE_VLLM_DECISION
    assert entry["fingerprint"]["max_model_len"] == 16384


def test_it_joins_the_orin_heavy_lobe_group_and_fits() -> None:
    profile = resolve_profile("orin")
    (group,) = profile.exclusive_roles
    assert _SHAPE in group.shapes
    assert overcommitted_groups(resolve_shape(_SHAPE), profile) == ()


def test_native_command_without_optional_knobs_is_minimal() -> None:
    spec = {"backend": "vllm-systemone", "model": "m/x", "image": _IMAGE, "mem_limit": "8g"}
    assert native_decider_command(spec) == [
        "vllm", "serve", "m/x", "--served-model-name", "m/x",
        "--host", "0.0.0.0", "--port", "8000",
    ]  # fmt: skip


def _domain_shape(**domain: str) -> Shape:
    return Shape.from_dict(
        "x",
        {"hosts": ["embedder", "reranker", "decider"], "decider_domains": {"general": domain}},
    )


@pytest.mark.parametrize(
    "domain",
    [
        # A native backend runs its engine from an image: one must be pinned.
        {"backend": "vllm-systemone", "model": "m/x", "mem_limit": "8g"},
        # ... by digest, never a floating tag.
        {"backend": "vllm-systemone", "model": "m/x", "mem_limit": "8g",
         "image": "vllm/vllm-openai:nemotron-3.5-decision-8b"},
        # The native-only keys mean nothing to a sidecar backend.
        {"backend": "clef-vllm", "model": "m/x", "mem_limit": "8g", "image": _IMAGE},
        {"backend": "clef", "model": "m/x", "mem_limit": "8g", "served_aliases": "clef"},
        # Aliases are plain names, comma-separated.
        {"backend": "vllm-systemone", "model": "m/x", "mem_limit": "8g", "image": _IMAGE,
         "served_aliases": "clef, other"},
        # The engine has no device knob: a sidecar-only key is refused, not dropped.
        {"backend": "vllm-systemone", "model": "m/x", "mem_limit": "8g", "image": _IMAGE,
         "device": "cuda:1"},
        # dtype is native-only, and only a vLLM --dtype value.
        {"backend": "clef", "model": "m/x", "mem_limit": "8g", "dtype": "bfloat16"},
        {"backend": "vllm-systemone", "model": "m/x", "mem_limit": "8g", "image": _IMAGE,
         "dtype": "bf16"},
    ],
)  # fmt: skip
def test_invalid_native_domains_are_refused(domain: dict) -> None:
    with pytest.raises(ModelGearError):
        _domain_shape(**domain)


def test_the_served_name_follows_general_else_the_first_domain() -> None:
    from lobes.profiles.shape_render import decider_domains_env

    profile = resolve_profile("orin")
    clef = decider_domains_env(resolve_shape("orin-decider"), profile)
    assert (
        clef["DECIDER_SERVED_NAME"]
        == resolve_shape("orin-decider").decider_domains["general"]["model"]
    )
    shape = Shape.from_dict(
        "x",
        {
            "hosts": ["embedder", "reranker", "decider"],
            "decider_domains": {
                "triage": {"backend": "clef", "model": "a/first", "mem_limit": "8g"},
                "other": {"backend": "clef", "model": "b/second", "mem_limit": "8g"},
            },
        },
    )
    assert decider_domains_env(shape, profile)["DECIDER_SERVED_NAME"] == "a/first"


def test_the_served_name_is_in_the_deployment_lock_allowlist() -> None:
    # The render writes it, so a hand edit on the box must show up as lock drift.
    from lobes.runtime._lock import lock_keys

    assert "DECIDER_SERVED_NAME" in lock_keys()
