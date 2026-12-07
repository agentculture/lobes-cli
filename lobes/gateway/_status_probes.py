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
A healthy backend is re-read every ``interval`` seconds; a slow one at worst
every ``interval + 2 × timeout`` (``/health`` and ``/metrics`` each time out),
which is why the default bound sits above that.

Stdlib only, like the rest of the gateway.
"""

from __future__ import annotations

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

# The row key that carries when a reading's probe finished.
PROBED_AT = "probed_at"

# A probe maps (base_url, timeout=...) to ``{"health": ..., "metrics": ...}``,
# the shape of :func:`lobes._metrics.probe_backend`.
StatusProbe = Callable[..., dict]


def unknown_reading(probed_at: float | None = None) -> dict:
    """The reading of a backend whose health was not measured recently enough."""
    return {"health": HEALTH_UNKNOWN, "metrics": None, PROBED_AT: probed_at}


class StatusProbeCache:
    """Last ``{health, metrics}`` of every hosted backend, refreshed in the background.

    *targets* maps backend name to base URL. *probe* defaults to
    :func:`lobes._metrics.probe_backend`; *clock* (epoch seconds) stamps each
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
        self._probe: StatusProbe = probe or _metrics.probe_backend
        self._timeout = timeout
        self._interval = interval
        self._max_age = max_age
        self._clock = clock
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        # name -> (result, finished_at). A name absent here was never probed.
        self._value: dict[str, tuple[dict, float]] = {}
        if start:
            self.start()

    @property
    def max_age(self) -> float:
        """The oldest reading :meth:`readings` still reports as measured, in seconds."""
        return self._max_age

    def refresh_one(self, name: str) -> None:
        """Probe backend *name* once, now, and store the result with its time.

        A probe that fails at the socket level reads ``unreachable`` (the
        default probe never raises; this guards an injected one). Any other
        exception propagates: the backend's thread then ends and its reading
        ages into ``unknown``, which is the truth about it.
        """
        base_url = self._targets[name]
        try:
            result = self._probe(base_url, timeout=self._timeout)
        except (OSError, http.client.HTTPException, ValueError):
            result = {"health": "unreachable", "metrics": None}
        finished = float(self._clock())
        with self._lock:
            self._value[name] = (dict(result), finished)

    def readings(self, now: float) -> dict[str, dict]:
        """Every target's last reading as of *now*. Never probes, never blocks on one.

        Each value is ``{health, metrics, probed_at}``; ``probed_at`` is the
        epoch seconds the probe finished, or ``None`` when it never ran. A
        reading older than :attr:`max_age`, or stamped after *now*, is
        returned as ``health: "unknown"`` with ``metrics: None``.
        """
        with self._lock:
            value = dict(self._value)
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
                out[name] = {**result, PROBED_AT: finished}
        return out

    def _loop(self, name: str) -> None:
        self.refresh_one(name)
        while not self._stop.wait(self._interval):
            self.refresh_one(name)

    def start(self) -> None:
        """Start one daemon thread per backend (idempotent while they run)."""
        if any(t.is_alive() for t in self._threads):
            return
        self._stop.clear()
        self._threads = [
            threading.Thread(
                target=self._loop, args=(name,), name=f"lobes-status-probe-{name}", daemon=True
            )
            for name in self._targets
        ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        """Ask every thread to stop. Does not wait for a probe in flight (daemon threads)."""
        self._stop.set()
