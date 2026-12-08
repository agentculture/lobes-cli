"""Background probe readings for ``GET /status`` (issue #349).

``/status`` used to probe every hosted backend's ``/health`` and ``/metrics``
inline, in parallel, with a 3 s timeout. One hosted backend whose address drops
packets (no refusal) then held every ``/status`` answer for the full 3 s, while
the callers that read ``admit`` wait 1 s. This cache moves the probe off the
request path, the way :class:`lobes.gateway._tier_request.PressureCache` moves
the ``/proc`` sample: background daemon threads probe, and :meth:`readings`
returns the last results without opening a socket.

Why not :class:`lobes.gateway._readiness.ReadinessCache`, which already probes
these backends: it reads ``/health`` only (``/status`` also needs ``/metrics``
for ``busy`` and the ``waiting`` admission rule), it probes the backends one
after another in one thread (so one black-holed backend delays every other
backend's reading by a full timeout on each pass), and it keeps no time per
reading, so it cannot say how old a reading is.

One thread per backend
----------------------
Each backend gets its own daemon thread: probe, stamp, wait ``interval``,
repeat. A backend that hangs for the whole timeout delays only its own next
reading, never another backend's.

A reading never claims a health it did not measure
--------------------------------------------------
Each reading carries the wall-clock time its probe finished. :meth:`readings`
reports a backend as ``health: "unknown"`` (and ``metrics: None``) when it has
not been probed yet, when its last reading is older than ``max_age``
(:data:`STATUS_PROBE_MAX_AGE_S` by default), or when the reading is stamped in
the future (the clock stepped back, so the stamp says nothing about its age).
A healthy backend is re-read every ``interval`` seconds; one whose address
answers nothing at worst every ``interval + 2 × timeout`` (``/health`` and
``/metrics`` each time out), which is why the default bound sits above that.
Each request is also bounded in total (:func:`_bounded_probe`), so a backend
that drips bytes cannot hold its thread in one probe: the round ends within
``4 × timeout`` at the outside, the row reads ``unknown`` meanwhile, and the
thread probes again.

A probe that fails never ends its thread
----------------------------------------
A probe that raises at the socket (``OSError``, ``HTTPException``,
``ValueError``) records ``health: "unreachable"``; any other exception records
``health: "error"`` (health could not be judged). A ``/metrics`` body that
cannot be parsed is not such a failure: :func:`lobes._metrics.probe_backend`
keeps the ``/health`` verdict and reports ``metrics: None``. A clock that
raises records nothing for that round. In every case the thread keeps
probing, so a backend that recovers is read again on the next round.

Cost
----
Every hosted backend is probed (``GET /health``, then ``GET /metrics`` when
healthy) every ``interval`` seconds for as long as the gateway runs, whether or
not anyone reads ``/status``. Before issue #349 they were probed only when
``/status`` was read.

Stdlib only, like the rest of the gateway.
"""

from __future__ import annotations

import copy
import http.client
import threading
import time
from collections.abc import Callable, Mapping

from lobes import _metrics

# How often each backend is re-probed. Off the request path, so it costs no
# request any latency; 2 s matches the pressure sample's period.
STATUS_PROBE_INTERVAL_S = 2.0

# Per-request socket timeout of one probe (``/health``, then ``/metrics``).
# The same 3 s the inline probe used: a slow backend is still read, it just no
# longer makes a reader wait for it.
STATUS_PROBE_TIMEOUT_S = 3.0

# The oldest reading ``/status`` reports as measured. Above the worst refresh
# gap of a backend that answers (interval + 2 × timeout = 8 s), so a slow but
# alive backend does not flicker to ``unknown``; equal to the admission
# signal's ``stale_after_s`` so one number bounds every reading behind ``admit``.
STATUS_PROBE_MAX_AGE_S = 10.0

HEALTH_UNKNOWN = "unknown"
HEALTH_UNREACHABLE = "unreachable"
HEALTH_ERROR = "error"

# The row key that carries when a reading's probe finished.
PROBED_AT = "probed_at"

# A probe maps (base_url, timeout=...) to ``{"health": ..., "metrics": ...}``,
# the shape of :func:`lobes._metrics.probe_backend`.
StatusProbe = Callable[..., dict]


def _no_metrics(health: str) -> dict:
    """A reading with *health* and no metrics."""
    return {"health": health, "metrics": None}


def unknown_reading(probed_at: float | None = None) -> dict:
    """The reading of a backend whose health was not measured recently enough."""
    return {**_no_metrics(HEALTH_UNKNOWN), PROBED_AT: probed_at}


def _bounded_probe(base_url: str, *, timeout: float) -> dict:
    """The default probe: each request bounded in total, not only between bytes.

    A backend that answers slowly but steadily never trips a socket timeout;
    without a bound on the whole request its thread could sit in one probe
    past ``max_age`` and publish nothing. Each of the two requests is given
    *timeout* seconds in all (plus at most one more *timeout* for a read
    already waiting), so the thread always comes back to try again.
    """
    return _metrics.probe_backend(base_url, timeout=timeout, total_timeout=timeout)


class StatusProbeCache:
    """Last ``{health, metrics}`` of every hosted backend, refreshed in the background.

    *targets* maps backend name to base URL. *probe* defaults to
    :func:`_bounded_probe` (:func:`lobes._metrics.probe_backend` with each
    request bounded in total); *clock* (epoch seconds) stamps each
    reading and is injectable for tests, as is ``start=False`` (no thread, call
    :meth:`refresh_one` by hand). Construction opens no socket.
    """

    def __init__(
        self,
        targets: Mapping[str, str],
        *,
        probe: StatusProbe | None = None,
        timeout: float = STATUS_PROBE_TIMEOUT_S,
        interval: float = STATUS_PROBE_INTERVAL_S,
        max_age: float = STATUS_PROBE_MAX_AGE_S,
        clock: Callable[[], float] = time.time,
        start: bool = True,
    ) -> None:
        self._targets: dict[str, str] = dict(targets)
        self._probe: StatusProbe = probe or _bounded_probe
        self._timeout = timeout
        self._interval = interval
        self._max_age = max_age
        self._clock = clock
        self._lock = threading.Lock()
        # One stop event per start(): stop() sets the current one, and a later
        # start() makes a new one, so threads still finishing a probe from an
        # earlier generation exit on their own event and never block a restart.
        self._stop = threading.Event()
        self._stop.set()
        self._threads: list[threading.Thread] = []
        # name -> (result, finished_at). A name absent here was never probed.
        self._value: dict[str, tuple[dict, float]] = {}
        if start:
            self.start()

    @property
    def max_age(self) -> float:
        """The oldest reading :meth:`readings` still reports as measured, in seconds."""
        return self._max_age

    def _probe_once(self, base_url: str) -> dict:
        """One probe round's result. Raises only what the caller guards."""
        try:
            return dict(self._probe(base_url, timeout=self._timeout))
        except (OSError, http.client.HTTPException, ValueError):
            return _no_metrics(HEALTH_UNREACHABLE)

    def refresh_one(self, name: str, *, generation: threading.Event | None = None) -> None:
        """Probe backend *name* once, now, and store the result with its time.

        *generation* is the stop event of the thread that asked (``None`` for
        a call by hand): a round whose generation was stopped while its probe
        was in flight stores nothing, so it cannot overwrite a newer reading
        published by the threads of a later :meth:`start`.

        The whole round — probe, stamp and store — is guarded. An unexpected
        exception from the probe records ``error`` (health could not be
        judged) with its stamp; one from the clock records nothing, so the
        previous reading ages into ``unknown``. Either way the caller's loop
        goes on, so the row recovers when the backend or the clock does.
        """
        try:
            try:
                result = self._probe_once(self._targets[name])
            except Exception:  # nosec B110 — see the docstring
                # Deliberately broad, like ReplicaCache's refresh: an
                # unexpected exception from one round must not end this
                # backend's thread for the life of the process.
                result = _no_metrics(HEALTH_ERROR)
            finished = float(self._clock())
            with self._lock:
                if generation is None or not generation.is_set():
                    self._value[name] = (result, finished)
        except Exception:  # nosec B110 — an unstampable round records nothing
            return

    def readings(self, now: float | Callable[[], float]) -> dict[str, dict]:
        """Every target's last reading as of *now*. Never probes, never blocks on one.

        *now* is epoch seconds, or a clock to read. Pass the clock: it is
        read AFTER the stored readings are copied, so a probe that publishes
        while this runs is never newer than *now* (a time read before the
        copy could be, and that fresh reading would be taken for a clock
        that stepped back and reported ``unknown``).

        Each value is ``{health, metrics, probed_at}``; ``probed_at`` is the
        epoch seconds the probe finished, or ``None`` when it never ran. A
        reading older than :attr:`max_age`, or stamped after *now*, is
        returned as ``health: "unknown"`` with ``metrics: None``. Every value
        is a deep copy: a reader that changes it cannot change the cache.
        """
        with self._lock:
            value = dict(self._value)
        if callable(now):
            now = float(now())
        out: dict[str, dict] = {}
        for name in self._targets:
            stored = value.get(name)
            if stored is None:
                out[name] = unknown_reading()
                continue
            result, finished = stored
            age = now - finished
            if age < 0 or age > self._max_age:
                out[name] = unknown_reading(finished)
            else:
                out[name] = {**copy.deepcopy(result), PROBED_AT: finished}
        return out

    def _loop(self, name: str, stop: threading.Event) -> None:
        self.refresh_one(name, generation=stop)
        while not stop.wait(self._interval):
            self.refresh_one(name, generation=stop)

    def start(self) -> None:
        """Start one daemon thread per backend (a no-op while running, not stopped)."""
        if not self._stop.is_set():
            return
        stop = threading.Event()
        self._stop = stop
        self._threads = [
            threading.Thread(
                target=self._loop,
                args=(name, stop),
                name=f"lobes-status-probe-{name}",
                daemon=True,
            )
            for name in self._targets
        ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        """Ask every thread to stop. Does not wait for a probe in flight (daemon threads)."""
        self._stop.set()
