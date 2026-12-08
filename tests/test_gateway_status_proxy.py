"""``GET /status`` on a gateway that serves by proxy, and answering fast (issue #349).

Two things were measured on a real gateway that hosts no model and forwards
every role to verified mesh members:

* ``admit`` held ``unreachable`` while the proxied lanes answered, because rule
  4 counted only the hosted backends. Rule 4 now counts every role and lane a
  verified mesh member serves through this gateway (``proxied``).
* ``/status`` took the full 3 s probe timeout on every read, because one hosted
  backend's address dropped packets. The rows now come from a background
  :class:`~lobes.gateway._status_probes.StatusProbeCache`; a reading that was
  never taken, or is too old, reads ``unknown`` and is not healthy.

The probes and clocks are injected; the one wire test uses an ephemeral
loopback port and a probe that blocks until the test releases it.
"""

from __future__ import annotations

import dataclasses
import json
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from lobes.gateway import _admission as A
from lobes.gateway import server as S
from lobes.gateway._config import ServerConfig, build_config
from lobes.gateway._mesh_routing import (
    MemberInfo,
    RoutingSnapshot,
    build_snapshot,
    proxied_names,
)
from lobes.gateway._routing import Backend, RoutingTable
from lobes.gateway._status_probes import (
    HEALTH_UNKNOWN,
    STATUS_PROBE_MAX_AGE_S,
    StatusProbeCache,
)
from lobes.gateway._tier_request import PressureCache
from tests.test_mesh_lanes import LANE, ORIN, _orin_snapshot
from tests.test_mesh_naming import _ann, _FakeRoster, _role

_EPOCH = 1795694400.0
_AT = "2026-11-26T12:00:00Z"
_CALM = {"swap_used_percent": 0.0, "iowait_percent": 0.0}
_HIGH_SWAP = {"swap_used_percent": 80.0, "iowait_percent": 0.0}
_OK = "ok"
_DOWN = "unreachable"
_CORTEX = "cortex"
_WORKER = "worker"
_ROLES = {_CORTEX: _CORTEX, _WORKER: _WORKER}
_UNREACHABLE = {"health": _DOWN, "metrics": None}
_BACKEND = "primary"
_LOOPBACK = "127.0.0.1"
_GENERATE = "generate"
_THOR_NAME = "thor"
_BASE_URL = "http://p:8000"
_THOR = "http://thor:8000"
_TARGETS = {_BACKEND: _BASE_URL}


def _cfg() -> ServerConfig:
    return ServerConfig(host=_LOOPBACK, port=8000, connect_timeout=1.0, read_timeout=1.0)


def _table(base_url: str = _BASE_URL) -> RoutingTable:
    """A real proxy-only table: the primary is wired, declared infeasible, at *base_url*.

    Built by ``build_config`` so it carries the role aliases and the
    infeasible set the forwarder gates on; a hand-built table without them
    answers 404 for every role, whatever a member serves.
    """
    table, _cfg_unused = build_config({"PRIMARY_FEASIBLE": "false"})
    backends = tuple(
        dataclasses.replace(b, base_url=base_url) if b.name == _BACKEND else b
        for b in table.backends
    )
    return dataclasses.replace(table, backends=backends)


def _down(base_url, *, timeout):  # noqa: ARG001 - matches _metrics.probe_backend
    return dict(_UNREACHABLE)


def _up(waiting: int = 0):
    def probe(base_url, *, timeout):  # noqa: ARG001 - matches _metrics.probe_backend
        return {"health": _OK, "metrics": {"running": 0, "waiting": waiting}}

    return probe


def _member(roles=(_CORTEX,), *, verified=True, probed=True) -> MemberInfo:
    return MemberInfo(
        name=_THOR_NAME,
        origin=_THOR,
        announced_roles=tuple(roles),
        verified_roles=tuple(roles) if verified else (),
        capacity=1.0,
        probed=probed,
    )


def _snapshot(*members: MemberInfo) -> RoutingSnapshot:
    return RoutingSnapshot(members=tuple(members), announcements=())


def _good(roles=(_CORTEX,)) -> RoutingSnapshot:
    """One member, announced and verified for *roles* with a full fingerprint."""
    roster = _FakeRoster([(_THOR_NAME, _THOR, 1.0)])
    ann = _ann(_THOR_NAME, _THOR, {role: _role(role) for role in roles})
    return build_snapshot(
        roster,
        announcements={_THOR: ann},
        verified_roles={_THOR: frozenset(roles)},
    )


def _status(snapshot, *, probe=_down, pressure=_CALM, waiting=None, **kw) -> dict:
    if waiting is not None:
        probe = _up(waiting)
    return S.fleet_status_payload(
        _table(),
        _cfg(),
        dict(pressure),
        probe=probe,
        clock=lambda: _EPOCH,
        sampled_at=kw.pop("sampled_at", _EPOCH),
        mesh_snapshot=snapshot,
        **kw,
    )


# --- A: the pure rule -------------------------------------------------------


def test_rule_admits_with_no_hosted_backend_when_something_is_proxied() -> None:
    out = A.admission(shed=False, shed_signal="", waiting=0, now=_EPOCH, healthy=0, proxied=2)
    assert out["admit"] is True


def test_rule_holds_with_no_hosted_backend_and_nothing_proxied() -> None:
    out = A.admission(shed=False, shed_signal="", waiting=0, now=_EPOCH, healthy=0, proxied=0)
    assert out["reason"] == A.REASON_UNREACHABLE


def test_rule_proxied_defaults_to_nothing() -> None:
    out = A.admission(shed=False, shed_signal="", waiting=0, now=_EPOCH, healthy=0)
    assert out["reason"] == A.REASON_UNREACHABLE


# --- A: which names count ---------------------------------------------------


def test_no_mesh_counts_nothing() -> None:
    assert proxied_names(None, {}) == ()


def test_a_verified_member_role_counts() -> None:
    names = proxied_names(_good((_WORKER, _CORTEX)), {}, plain_roles=_ROLES)
    assert names == (_CORTEX, _WORKER)


def test_a_role_the_request_path_does_not_forward_is_not_listed() -> None:
    """No gate entry: a member serves it, but a request for it here is never forwarded."""
    snap = _good((_WORKER, _CORTEX))
    assert proxied_names(snap, {}) == ()
    assert proxied_names(snap, {}, plain_roles={_CORTEX: _CORTEX}) == (_CORTEX,)


def test_a_role_is_placed_as_the_role_its_owner_serves() -> None:
    """``senses`` owned by an infeasible primary is placed as ``cortex``, as the forwarder does."""
    senses = _good(("senses",))
    assert proxied_names(senses, {}, plain_roles={"senses": _CORTEX}) == ()
    both = _good(("senses", _CORTEX))
    assert "senses" in proxied_names(both, {}, plain_roles={"senses": _CORTEX})


def test_a_member_with_no_announced_fingerprint_counts_only_by_its_member_name() -> None:
    """No fingerprint (a private role) is never plain: only ``cortex-thor`` is forwarded."""
    assert proxied_names(_snapshot(_member()), {}) == ("cortex-thor",)


def test_a_role_no_forwarder_knows_never_counts() -> None:
    assert proxied_names(_snapshot(_member(("stt", "tts", "decider", "nonsense"))), {}) == ()


def test_a_lane_or_domain_hosted_here_never_counts() -> None:
    names = proxied_names(_orin_snapshot(), {LANE.name: LANE.catalog_id}, hosted={LANE.name})
    assert LANE.name not in names


def test_a_probed_but_unverified_member_counts_nothing() -> None:
    assert proxied_names(_snapshot(_member(verified=False)), {}) == ()


def test_a_member_still_in_the_boot_window_counts_nothing() -> None:
    assert proxied_names(_snapshot(_member(verified=False, probed=False)), {}) == ()


def test_an_unforwardable_role_never_counts() -> None:
    assert proxied_names(_snapshot(_member(("innereye",))), {}) == ()


def test_a_lane_on_its_own_checkpoint_counts() -> None:
    assert LANE.name in proxied_names(_orin_snapshot(), {LANE.name: LANE.catalog_id})


def test_a_lane_on_another_checkpoint_does_not_count() -> None:
    names = proxied_names(_orin_snapshot(), {LANE.name: "someone/other-embedder"})
    assert LANE.name not in names


def test_a_lane_name_without_an_announcement_does_not_count() -> None:
    snap = _snapshot(_member((LANE.name,)))
    assert proxied_names(snap, {LANE.name: LANE.catalog_id}) == ()


# --- A: the payload ---------------------------------------------------------


def test_a_proxy_only_gateway_admits() -> None:
    payload = _status(_good((_CORTEX, _WORKER)))
    assert payload["backends"][0]["health"] == _DOWN
    assert payload["admit"] is True
    assert "reason" not in payload


def test_the_payload_names_what_was_counted() -> None:
    assert _status(_good((_CORTEX, _WORKER)))["proxied"] == [_CORTEX, _WORKER]


def test_the_payload_carries_no_member_address() -> None:
    assert _THOR not in json.dumps(_status(_good()))


def test_a_proxied_lane_reaches_the_payload() -> None:
    assert LANE.name in _status(_orin_snapshot())["proxied"]
    assert ORIN not in json.dumps(_status(_orin_snapshot()))


def test_an_unverified_member_still_holds_unreachable() -> None:
    payload = _status(_snapshot(_member(verified=False)))
    assert payload["proxied"] == []
    assert payload["reason"] == A.REASON_UNREACHABLE


def test_an_evicted_member_still_holds_unreachable() -> None:
    """A member that stopped heartbeating leaves the roster, and so the snapshot."""
    payload = _status(_snapshot())
    assert payload["reason"] == A.REASON_UNREACHABLE


def test_a_healthy_hosted_backend_is_unchanged_without_a_mesh() -> None:
    payload = _status(None, probe=_up())
    assert payload["admit"] is True
    assert "proxied" not in payload


@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        ({"pressure": _HIGH_SWAP}, "shed:swap"),
        ({"waiting": 2}, A.REASON_WAITING),
        ({"sampled_at": None}, A.REASON_NO_SAMPLE),
        ({"sampled_at": _EPOCH - A.STALE_AFTER_S - 1}, A.REASON_STALE),
    ],
)
def test_every_other_rule_still_holds_with_proxy_capacity(kw: dict, reason: str) -> None:
    assert _status(_good(), **kw)["reason"] == reason


def test_a_missing_sample_is_still_reported_before_a_shed() -> None:
    payload = _status(_good(), pressure=_HIGH_SWAP, sampled_at=None)
    assert payload["reason"] == A.REASON_NO_SAMPLE


# --- B: the cache -----------------------------------------------------------


class _Clock:
    def __init__(self, now: float = _EPOCH) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _cache(probe=None, clock=None) -> StatusProbeCache:
    return StatusProbeCache(_TARGETS, probe=probe or _up(), clock=clock or _Clock(), start=False)


def test_a_backend_never_probed_reads_unknown() -> None:
    reading = _cache().readings(_EPOCH)[_BACKEND]
    assert reading == {"health": HEALTH_UNKNOWN, "metrics": None, "probed_at": None}


def test_a_fresh_reading_is_reported_with_its_time() -> None:
    cache = _cache()
    cache.refresh_one(_BACKEND)
    reading = cache.readings(_EPOCH + 1)[_BACKEND]
    assert reading["health"] == _OK
    assert reading["probed_at"] == _EPOCH


def test_a_reading_exactly_max_age_old_is_still_measured() -> None:
    cache = _cache()
    cache.refresh_one(_BACKEND)
    assert cache.readings(_EPOCH + STATUS_PROBE_MAX_AGE_S)[_BACKEND]["health"] == _OK


def test_a_reading_older_than_max_age_reads_unknown() -> None:
    cache = _cache()
    cache.refresh_one(_BACKEND)
    reading = cache.readings(_EPOCH + STATUS_PROBE_MAX_AGE_S + 0.5)[_BACKEND]
    assert reading["health"] == HEALTH_UNKNOWN
    assert reading["metrics"] is None


def test_a_reading_stamped_in_the_future_reads_unknown() -> None:
    cache = _cache()
    cache.refresh_one(_BACKEND)
    assert cache.readings(_EPOCH - 60)[_BACKEND]["health"] == HEALTH_UNKNOWN


def test_a_probe_that_fails_at_the_socket_reads_unreachable() -> None:
    def probe(base_url, *, timeout):  # noqa: ARG001
        raise OSError("refused")

    cache = _cache(probe)
    cache.refresh_one(_BACKEND)
    assert cache.readings(_EPOCH)[_BACKEND]["health"] == _DOWN


def test_the_probe_gets_the_cache_timeout() -> None:
    seen: list[float] = []

    def probe(base_url, *, timeout):  # noqa: ARG001
        seen.append(timeout)
        return dict(_UNREACHABLE)

    cache = StatusProbeCache(_TARGETS, probe=probe, timeout=0.7, start=False)
    cache.refresh_one(_BACKEND)
    assert seen == [0.7]


# --- B: the payload from the cache -----------------------------------------


def _cached_status(cache: StatusProbeCache, now: float, snapshot=None) -> dict:
    return S.fleet_status_payload(
        _table(),
        _cfg(),
        dict(_CALM),
        probe=_explode,
        clock=lambda: now,
        sampled_at=now,
        probe_cache=cache,
        mesh_snapshot=snapshot,
    )


def _explode(base_url, *, timeout):  # noqa: ARG001
    raise AssertionError("/status probed inline although a cache is wired")


def test_cached_rows_carry_their_probe_time_and_the_bound() -> None:
    cache = _cache()
    cache.refresh_one(_BACKEND)
    payload = _cached_status(cache, _EPOCH + 1)
    assert payload["backends"][0]["probed_at"] == _AT
    assert payload["probe_max_age_s"] == STATUS_PROBE_MAX_AGE_S
    assert payload["admit"] is True


def test_a_stale_cached_probe_is_not_healthy() -> None:
    cache = _cache()
    cache.refresh_one(_BACKEND)
    payload = _cached_status(cache, _EPOCH + STATUS_PROBE_MAX_AGE_S + 1)
    assert payload["backends"][0]["health"] == HEALTH_UNKNOWN
    assert payload["reason"] == A.REASON_UNMEASURED


def test_an_unknown_row_marks_the_busy_total_partial() -> None:
    assert _cached_status(_cache(), _EPOCH)["busy"].get("partial") is True


def test_a_stale_cached_probe_still_admits_on_proxy_capacity() -> None:
    payload = _cached_status(_cache(), _EPOCH, _good())
    assert payload["admit"] is True


def test_the_cached_payload_is_json_serialisable() -> None:
    cache = _cache()
    cache.refresh_one(_BACKEND)
    again = json.loads(json.dumps(_cached_status(cache, _EPOCH)))
    assert again["backends"][0]["probed_at"] == _AT


# --- B: a probe that blocks does not block the answer ----------------------


class _BlockingProbe:
    """A probe that hangs until released: the black-holed address, without a socket."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.entered = threading.Event()
        self.returned = threading.Event()

    def __call__(self, base_url, *, timeout):  # noqa: ARG002
        self.entered.set()
        self.release.wait(30)
        self.returned.set()
        return dict(_UNREACHABLE)


def test_readings_do_not_wait_for_a_probe_in_flight() -> None:
    probe = _BlockingProbe()
    cache = StatusProbeCache(_TARGETS, probe=probe, interval=60)
    try:
        assert probe.entered.wait(5)
        payload = _cached_status(cache, time.time())
        assert payload["backends"][0]["health"] == HEALTH_UNKNOWN
    finally:
        probe.release.set()
        cache.stop()


def test_get_status_answers_while_a_backend_probe_hangs() -> None:
    probe = _BlockingProbe()
    cache = StatusProbeCache(_TARGETS, probe=probe, interval=60)
    pressure = PressureCache(sampler=lambda: dict(_CALM), start=False)
    handler = S._make_handler(_table(), _cfg(), pressure_cache=pressure, status_probe_cache=cache)
    httpd = ThreadingHTTPServer((_LOOPBACK, 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    host, port = httpd.server_address
    answers: list[dict] = []
    try:
        assert probe.entered.wait(5)
        for _ in range(3):  # every read, not only the first
            with urllib.request.urlopen(f"http://{host}:{port}/status", timeout=10) as resp:
                answers.append(json.loads(resp.read()))
        # The proof needs no clock: every answer arrived while the probe was
        # still blocked, because only this test releases it, and only now.
        still_blocked = not probe.returned.is_set()
    finally:
        probe.release.set()
        cache.stop()
        httpd.shutdown()
        httpd.server_close()
    assert still_blocked
    assert [a["backends"][0]["health"] for a in answers] == [HEALTH_UNKNOWN] * 3


def test_make_handler_binds_the_status_probe_cache() -> None:
    cache = _cache()
    assert S._make_handler(_table(), _cfg(), status_probe_cache=cache).status_probe_cache is cache


def test_a_handler_without_a_cache_probes_inline() -> None:
    assert S._make_handler(_table(), _cfg()).status_probe_cache is None


def test_a_reader_mutating_a_reading_cannot_change_the_cache() -> None:
    cache = _cache()
    cache.refresh_one(_BACKEND)
    reading = cache.readings(_EPOCH)[_BACKEND]
    reading["health"] = "tampered"
    reading["metrics"]["waiting"] = 99
    again = cache.readings(_EPOCH)[_BACKEND]
    assert again["health"] == _OK
    assert again["metrics"]["waiting"] == 0


def test_a_row_never_probed_says_so() -> None:
    assert _cached_status(_cache(), _EPOCH)["backends"][0]["probed_at"] is None


def test_start_is_idempotent_while_the_threads_run() -> None:
    probe = _BlockingProbe()
    cache = StatusProbeCache(_TARGETS, probe=probe, interval=60)
    try:
        assert probe.entered.wait(5)
        threads = list(cache._threads)
        cache.start()
        assert cache._threads == threads
    finally:
        probe.release.set()
        cache.stop()


def test_the_thread_probes_again_every_interval() -> None:
    calls: list[str] = []
    again = threading.Event()

    def probe(base_url, *, timeout):  # noqa: ARG001
        calls.append(base_url)
        if len(calls) >= 2:
            again.set()
        return dict(_UNREACHABLE)

    cache = StatusProbeCache(_TARGETS, probe=probe, interval=0.01)
    try:
        assert again.wait(5)
    finally:
        cache.stop()


# --- review of 5aa6442 -------------------------------------------------------


def test_rule_names_an_unmeasured_hold_apart_from_an_unreachable_one() -> None:
    out = A.admission(
        shed=False, shed_signal="", waiting=0, now=_EPOCH, healthy=0, proxied=0, unmeasured=1
    )
    assert out["reason"] == A.REASON_UNMEASURED


def test_rule_unmeasured_never_admits_or_holds_by_itself() -> None:
    out = A.admission(
        shed=False, shed_signal="", waiting=0, now=_EPOCH, healthy=1, proxied=0, unmeasured=3
    )
    assert out["admit"] is True


def test_just_after_start_the_hold_says_unmeasured() -> None:
    assert _cached_status(_cache(), _EPOCH)["reason"] == A.REASON_UNMEASURED


def test_a_measured_down_backend_with_an_unmeasured_one_says_unmeasured() -> None:
    cache = StatusProbeCache(
        {_BACKEND: _BASE_URL, "second": "http://q:8000"}, probe=_down, clock=_Clock(), start=False
    )
    cache.refresh_one(_BACKEND)
    table = RoutingTable(
        backends=(
            Backend(_BACKEND, _BASE_URL, "P", _GENERATE),
            Backend("second", "http://q:8000", "Q", _GENERATE),
        ),
        default_model="P",
        aliases={},
    )
    payload = S.fleet_status_payload(
        table, _cfg(), dict(_CALM), clock=lambda: _EPOCH, sampled_at=_EPOCH, probe_cache=cache
    )
    assert payload["reason"] == A.REASON_UNMEASURED


def test_a_forward_clock_step_ages_a_reading_into_unknown() -> None:
    clock = _Clock()
    cache = _cache(clock=clock)
    cache.refresh_one(_BACKEND)
    clock.now += 3600  # the wall clock jumps an hour ahead
    assert cache.readings(clock.now)[_BACKEND]["health"] == HEALTH_UNKNOWN


class _FailsOnce:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc
        self.calls = 0

    def __call__(self, base_url, *, timeout):  # noqa: ARG002
        self.calls += 1
        if self.calls == 1:
            raise self.exc
        return {"health": _OK, "metrics": {"running": 0, "waiting": 0}}


@pytest.mark.parametrize("exc", [KeyError("running"), OverflowError("int too large")])
def test_an_unexpected_probe_error_is_recorded_and_the_row_recovers(exc) -> None:
    cache = _cache(_FailsOnce(exc))
    cache.refresh_one(_BACKEND)
    assert cache.readings(_EPOCH)[_BACKEND]["health"] == "error"
    cache.refresh_one(_BACKEND)
    assert cache.readings(_EPOCH)[_BACKEND]["health"] == _OK


def test_the_probe_thread_survives_an_unexpected_error() -> None:
    probe = _FailsOnce(KeyError("running"))
    recovered = threading.Event()

    def watching(base_url, *, timeout):
        result = probe(base_url, timeout=timeout)
        recovered.set()
        return result

    cache = StatusProbeCache(_TARGETS, probe=watching, interval=0.01)
    try:
        assert recovered.wait(5)
    finally:
        cache.stop()
    assert probe.calls >= 2


def test_an_error_row_is_not_healthy_holds_unmeasured_and_marks_partial() -> None:
    """``error``: health could not be judged, so the hold is not "measured and down"."""
    cache = _cache(_FailsOnce(KeyError("x")))
    cache.refresh_one(_BACKEND)
    payload = _cached_status(cache, _EPOCH)
    assert payload["reason"] == A.REASON_UNMEASURED
    assert payload["busy"]["partial"] is True


def test_stop_then_start_with_a_probe_in_flight_starts_again() -> None:
    probe = _BlockingProbe()
    cache = StatusProbeCache(_TARGETS, probe=probe, interval=60)
    try:
        assert probe.entered.wait(5)
        old = list(cache._threads)
        cache.stop()
        cache.start()  # the old thread is still inside its probe
        assert cache._threads != old
        assert all(t.is_alive() for t in cache._threads)
    finally:
        probe.release.set()
        cache.stop()


def test_an_stt_lane_forwarded_to_a_member_is_listed() -> None:
    from tests.test_mesh_stt_lanes import _thor_snapshot

    snap = _thor_snapshot()
    names = S._status_proxied(_table(), snap, None)
    assert "stt-he" in names


def test_get_status_with_a_mesh_holder_admits_on_proxy_capacity() -> None:
    from lobes.gateway._mesh_routing import MeshRoutingView

    class _Holder:
        def current(self):
            return MeshRoutingView(snapshot=_good(), peer_states={})

    pressure = PressureCache(sampler=lambda: dict(_CALM), start=False)
    handler = S._make_handler(
        _table(),
        _cfg(),
        pressure_cache=pressure,
        status_probe_cache=StatusProbeCache(_TARGETS, probe=_down, interval=60),
        mesh_snapshot_holder=_Holder(),
    )
    httpd = ThreadingHTTPServer((_LOOPBACK, 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    host, port = httpd.server_address
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/status", timeout=10) as resp:
            payload = json.loads(resp.read())
    finally:
        handler.status_probe_cache.stop()
        httpd.shutdown()
        httpd.server_close()
    assert payload["proxied"] == [_CORTEX]
    assert payload["admit"] is True


def test_metric_sums_past_the_float_range_do_not_raise() -> None:
    """Two finite 1e308 samples sum to inf; int(inf) used to raise OverflowError."""
    from lobes import _metrics

    text = (
        'vllm:num_requests_running{engine="0"} 1e308\n'
        'vllm:num_requests_running{engine="1"} 1e308\n'
        "vllm:num_requests_waiting 2\n"
    )
    parsed = _metrics.parse_metrics(text)
    assert "running" not in parsed
    assert parsed["unsupported"] == ["running"]
    assert parsed["waiting"] == 2


def test_a_sane_vllm_scrape_keeps_its_historical_shape() -> None:
    from lobes import _metrics

    assert "unsupported" not in _metrics.parse_metrics("vllm:num_requests_running 1\n")


def test_overview_names_unmeasured_rows_as_the_cause_of_partial() -> None:
    from lobes.cli._live import fleet_sections

    status = {
        "backends": [{"name": _BACKEND, "health": HEALTH_UNKNOWN, "metrics": None}],
        "busy": {"running": 0, "waiting": 0, "partial": True},
    }
    busy = next(s for s in fleet_sections(status) if s["title"] == "Busy")
    assert f"not measured right now: {_BACKEND}" in busy["items"][0]


# --- second review of #349 ----------------------------------------------------


def test_a_healthy_backend_with_unparsable_metrics_stays_ok(monkeypatch) -> None:
    from lobes import _metrics

    def broken(_raw):
        raise OverflowError("cannot parse")

    monkeypatch.setattr(_metrics, "health_ok", lambda _base, timeout: True)
    monkeypatch.setattr(_metrics, "http_get_text", lambda _url, timeout: "garbage")
    monkeypatch.setattr(_metrics, "parse_metrics", broken)
    assert _metrics.probe_backend(_BASE_URL, timeout=1.0) == {"health": _OK, "metrics": None}


def test_an_ok_row_without_metrics_marks_partial_and_still_admits() -> None:
    def no_metrics(base_url, *, timeout):  # noqa: ARG001
        return {"health": _OK, "metrics": None}

    payload = _status(None, probe=no_metrics)
    assert payload["busy"]["partial"] is True
    assert payload["admit"] is True


def test_llamacpp_sums_past_the_float_range_do_not_raise() -> None:
    from lobes import _metrics

    text = "llamacpp:requests_processing 1e308\nllamacpp:requests_processing 1e308\n"
    parsed = _metrics.parse_metrics(text)
    assert "running" not in parsed
    assert "running" in parsed["unsupported"]


class _ClockFailsOnce:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("clock")
        return _EPOCH


def test_a_clock_that_raises_records_nothing_and_does_not_raise() -> None:
    cache = _cache(clock=_ClockFailsOnce())
    cache.refresh_one(_BACKEND)  # must not raise
    assert cache.readings(_EPOCH)[_BACKEND]["health"] == HEALTH_UNKNOWN
    cache.refresh_one(_BACKEND)
    assert cache.readings(_EPOCH)[_BACKEND]["health"] == _OK


def test_the_probe_thread_survives_a_clock_that_raises() -> None:
    clock = _ClockFailsOnce()
    stamped = threading.Event()

    def watching() -> float:
        value = clock()
        stamped.set()
        return value

    cache = StatusProbeCache(_TARGETS, probe=_up(), clock=watching, interval=0.01)
    try:
        assert stamped.wait(5)
    finally:
        cache.stop()
    assert clock.calls >= 2
