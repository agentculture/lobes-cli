"""The [realtime] extra must keep torch on a version silero-vad can load.

torch 2.16 has no ``torch.jit.load``, so ``silero_vad.load_silero_vad()`` raises
and every ``/v1/realtime`` session errors ``vad_unavailable`` while the bridge
still reports ready. Measured 2026-12-21 against silero-vad 6.2.1 and 6.3:
torch 2.14.1 and 2.15.0 load and run it, 2.16.0 does not. The Thor's freshly
built bridge resolved 2.16 under the old ``torch>=2.5``.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
DOCKERFILE = (
    Path(__file__).resolve().parent.parent / "lobes" / "templates" / "fleet" / "Dockerfile.realtime"
)


def _realtime_torch() -> Requirement:
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    reqs = [Requirement(r) for r in project["optional-dependencies"]["realtime"]]
    (torch,) = [r for r in reqs if r.name == "torch"]
    return torch


def test_realtime_extra_excludes_torch_2_16() -> None:
    spec = _realtime_torch().specifier
    assert not spec.contains("2.16.0")
    assert not spec.contains("2.17.0")


def test_realtime_extra_admits_the_measured_working_torch() -> None:
    spec = _realtime_torch().specifier
    for version in ("2.13.0", "2.14.1", "2.15.0"):
        assert spec.contains(version), version


def test_realtime_image_smoke_loads_silero_at_build_time() -> None:
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert 'RUN python -c "from silero_vad import load_silero_vad; load_silero_vad()"' in text
