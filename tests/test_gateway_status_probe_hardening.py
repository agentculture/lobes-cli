"""Probe readings that stay honest under awkward backends and timing (issue #349).

Cases a review of the background ``/status`` probes raised:

* ``/metrics`` cut short after ``/health`` answered must not turn the backend
  ``unreachable``;
* a backend that drips bytes must not hold its probe thread past the bound;
* a probe that publishes while ``/status`` is being assembled must not be
  taken for a clock that stepped back;
* a probe left over from a stopped generation must not overwrite a newer
  reading;
* the live view's usage totals must say they are incomplete when a backend
  was not measured.
"""

from __future__ import annotations

import http.client
import threading

from lobes import _metrics
from lobes.cli import _live
from lobes.gateway import _status_probes as P
from lobes.gateway import server as S
from lobes.gateway._config import ServerConfig
from lobes.gateway._routing import Backend, RoutingTable
from lobes.gateway._status_probes import StatusProbeCache

_EPOCH = 1795694400.0
_URL = "http://p:8000"
_CALM = {"swap_used_percent": 0.0, "iowait_percent": 0.0}


class _Response:
    """A stand-in for ``urlopen``'s response, as a context manager."""

    status = 200

    def __init__(self, body: bytes = b"", *, read_error: Exception | None = None, on_read=None):
        self._body = body
        self._read_error = read_error
        self._on_read = on_read
        self.reads = 0

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> bool:
        return False

    def read(self, _limit: int = -1) -> bytes:
        if self._read_error is not None:
            raise self._read_error
        body, self._body = self._body, b""
        return body

    def read1(self, _limit: int = -1) -> bytes:
        self.reads += 1
        if self._on_read is not None:
            self._on_read()
        if self._read_error is not None:
            raise self._read_error
        if self._on_read is not None:
            return b"x"  # a drip: one byte a read, for ever
        return self.read()


def _serve(monkeypatch, by_suffix: dict[str, _Response]) -> None:
    def urlopen(url, timeout):  # noqa: ARG001 - matches urllib.request.urlopen
        return next(resp for suffix, resp in by_suffix.items() if url.endswith(suffix))

    monkeypatch.setattr(_metrics.urllib.request, "urlopen", urlopen)


# --- a metrics body cut short ----------------------------------------------


def test_a_get_cut_short_mid_body_is_none_not_an_exception(monkeypatch) -> None:
    cut = _Response(read_error=http.client.IncompleteRead(b"", 10))
    _serve(monkeypatch, {"/metrics": cut})
    assert _metrics.http_get_text(_URL + "/metrics") is None


def test_metrics_cut_short_keeps_the_health_verdict(monkeypatch) -> None:
    for total in (None, 3.0):
        cut = _Response(read_error=http.client.IncompleteRead(b"", 10))
        _serve(monkeypatch, {"/health": _Response(b"ok"), "/metrics": cut})
        assert _metrics.probe_backend(_URL, total_timeout=total) == {
            "health": "ok",
            "metrics": None,
        }


def test_the_cache_reads_a_backend_with_cut_metrics_as_ok(monkeypatch) -> None:
    cut = _Response(read_error=http.client.IncompleteRead(b"", 10))
    _serve(monkeypatch, {"/health": _Response(b"ok"), "/metrics": cut})
    cache = StatusProbeCache({"primary": _URL}, clock=lambda: _EPOCH, start=False)
    cache.refresh_one("primary")
    assert cache.readings(_EPOCH)["primary"]["health"] == "ok"


# --- a backend that drips bytes ---------------------------------------------


def test_a_dripping_body_is_abandoned_at_the_total_bound(monkeypatch) -> None:
    now = [100.0]
    monkeypatch.setattr(_metrics.time, "monotonic", lambda: now[0])
    drip = _Response(on_read=lambda: now.__setitem__(0, now[0] + 1.0))
    _serve(monkeypatch, {"/metrics": drip})
    assert _metrics.http_get_text(_URL + "/metrics", timeout=3.0, total_timeout=3.0) is None
    assert drip.reads <= 4  # one second a read: it stops once 3 s have passed


def test_without_a_total_bound_the_single_read_is_kept(monkeypatch) -> None:
    _serve(monkeypatch, {"/metrics": _Response(b"body")})
    assert _metrics.http_get_text(_URL + "/metrics") == "body"


def test_the_caches_default_probe_bounds_each_request(monkeypatch) -> None:
    seen = {}

    def probe_backend(base_url, *, timeout, total_timeout=None):
        seen.update(url=base_url, timeout=timeout, total=total_timeout)
        return {"health": "ok", "metrics": None}

    monkeypatch.setattr(P._metrics, "probe_backend", probe_backend)
    cache = StatusProbeCache({"primary": _URL}, timeout=3.0, clock=lambda: _EPOCH, start=False)
    cache.refresh_one("primary")
    assert seen == {"url": _URL, "timeout": 3.0, "total": 3.0}


# --- a probe that publishes while /status is assembled ----------------------


def _ok(base_url, *, timeout):  # noqa: ARG001 - matches the probe signature
    return {"health": "ok", "metrics": {"running": 0, "waiting": 0}}


def test_a_probe_published_during_status_is_not_read_as_a_clock_step() -> None:
    """The status clock is read after the readings are copied, never before."""
    stamp = [_EPOCH]
    cache = StatusProbeCache({"primary": _URL}, probe=_ok, clock=lambda: stamp[0], start=False)
    cache.refresh_one("primary")

    def status_clock() -> float:
        # A probe finishes just as /status reads the time: half a second
        # later than the instant /status is about to report.
        stamp[0] = _EPOCH + 1.5
        cache.refresh_one("primary")
        return _EPOCH + 1.0

    table = RoutingTable(
        backends=(Backend("primary", _URL, "P", "generate"),), default_model="P", aliases={}
    )
    payload = S.fleet_status_payload(
        table,
        ServerConfig(host="127.0.0.1", port=8000, connect_timeout=1.0, read_timeout=1.0),
        pressure=_CALM,
        clock=status_clock,
        sampled_at=_EPOCH + 1.0,
        probe_cache=cache,
    )
    assert payload["backends"][0]["health"] == "ok"
    assert payload["admit"] is True


def test_a_reading_truly_from_the_future_is_still_unknown() -> None:
    cache = StatusProbeCache({"primary": _URL}, probe=_ok, clock=lambda: _EPOCH + 60, start=False)
    cache.refresh_one("primary")
    assert cache.readings(lambda: _EPOCH)["primary"]["health"] == "unknown"


# --- a probe left over from a stopped generation ----------------------------


def test_a_stopped_generations_late_probe_does_not_overwrite_a_newer_reading() -> None:
    entered, release = threading.Event(), threading.Event()
    answers = iter(["old", "new"])

    def probe(base_url, *, timeout):  # noqa: ARG001
        which = next(answers)
        if which == "old":
            entered.set()
            assert release.wait(5)
            return {"health": "unreachable", "metrics": None}
        return {"health": "ok", "metrics": None}

    cache = StatusProbeCache({"primary": _URL}, probe=probe, clock=lambda: _EPOCH, start=False)
    old_generation = threading.Event()
    old = threading.Thread(
        target=cache.refresh_one, args=("primary",), kwargs={"generation": old_generation}
    )
    old.start()
    assert entered.wait(5)
    old_generation.set()  # stop(): the old thread's probe is still in flight
    cache.refresh_one("primary", generation=threading.Event())  # the new generation publishes
    release.set()
    old.join(5)
    assert not old.is_alive()
    assert cache.readings(_EPOCH)["primary"]["health"] == "ok"


def test_a_refresh_by_hand_always_stores() -> None:
    cache = StatusProbeCache({"primary": _URL}, probe=_ok, clock=lambda: _EPOCH, start=False)
    cache.refresh_one("primary")
    assert cache.readings(_EPOCH)["primary"]["health"] == "ok"


# --- usage totals in the live view ------------------------------------------


def _usage(backends: list[dict]) -> str:
    status = {"busy": {"running": 0, "waiting": 0, "partial": True}, "backends": backends}
    return "\n".join(_live.fleet_sections(status)[3]["items"])


def test_usage_totals_say_incomplete_when_no_backend_was_measured() -> None:
    measured = _usage([{"name": "primary", "health": "ok", "metrics": {"prompt_tokens": 5}}])
    unmeasured = _usage([{"name": "primary", "health": "unknown", "metrics": None}])
    assert unmeasured != measured.replace("5", "0")
    assert _live._agg_usage([{"name": "primary", "health": "unknown", "metrics": None}])[4] == set(
        _live._USAGE_FIELDS
    )


def test_usage_totals_keep_the_measured_share_of_a_mixed_fleet() -> None:
    backends = [
        {"name": "primary", "health": "error", "metrics": None},
        {"name": "hand", "health": "ok", "metrics": {"prompt_tokens": 7, "generation_tokens": 2}},
    ]
    prompt, gen, _succeeded, _reasons, incomplete = _live._agg_usage(backends)
    assert (prompt, gen) == (7, 2)
    assert incomplete == set(_live._USAGE_FIELDS)


def test_usage_totals_of_a_measured_fleet_are_not_marked() -> None:
    backends = [{"name": "primary", "health": "ok", "metrics": {"prompt_tokens": 7}}]
    assert _live._agg_usage(backends)[4] == set()
