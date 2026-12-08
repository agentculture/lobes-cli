"""Parse a backend's Prometheus ``/metrics`` + probe its live state (stdlib only).

Shared by the gateway's ``/status`` fan-out and ``lobes overview --live``. The
parser is pure; the probes are best-effort and **never raise** — an unreachable
backend folds into a structured result so the live view degrades gracefully
instead of erroring. vLLM serves ``/metrics`` and ``/health`` unauthenticated, so
no API key is needed for either.

**Engines other than vLLM (issue: the llama.cpp lane).** Prometheus series are
namespaced per engine: vLLM emits ``vllm:*``, llama.cpp's server emits
``llamacpp:*``. A parser keyed on ``vllm:*`` alone therefore reads a *busy*
llama.cpp backend as all-zeros — and the live view would present those zeros as
real numbers. So :func:`parse_metrics` sniffs the engine from the series names
present and parses llama.cpp's own series where they map cleanly, while naming
the fields that engine genuinely cannot report in an ``unsupported`` list and
**omitting** their keys entirely. The invariant callers can rely on: a numeric
field that is present is measured, and ``0`` always means idle — never
"unknown". Anything else is absent and named in ``unsupported``.
"""

from __future__ import annotations

import http.client
import json
import math
import time
import urllib.request

# Cap a single GET body so a misbehaving backend can't stress memory/latency. A
# vLLM /metrics scrape is well under this; /health is tiny.
_MAX_BODY_BYTES = 5 * 1024 * 1024

# The handful of vLLM series the live view reports. "busy" = running/waiting now;
# "usage" = cumulative tokens + finished requests by reason. Summed across the
# engine/model labels vLLM attaches (a single backend may expose >1 engine).
_KV = "vllm:gpu_cache_usage_perc"
_SUCCESS = "vllm:request_success_total"
# Series that are simply summed → the live-view field they accumulate into.
_SUM_FIELDS = {
    "vllm:num_requests_running": "running",
    "vllm:num_requests_waiting": "waiting",
    "vllm:prompt_tokens_total": "prompt_tokens",
    "vllm:generation_tokens_total": "generation_tokens",
}

# Engine sniffing. ``vllm`` is the historical default and its output shape is
# frozen (no ``engine``/``unsupported`` keys) so every existing consumer and
# golden stays byte-identical. Only a *recognised non-vLLM* engine, or an
# unrecognised one, grows the honesty fields.
ENGINE_VLLM = "vllm"
ENGINE_LLAMACPP = "llamacpp"
ENGINE_UNKNOWN = "unknown"
_PREFIXES = ((ENGINE_VLLM, "vllm:"), (ENGINE_LLAMACPP, "llamacpp:"))

# llama.cpp's ``llama-server --metrics`` surface. Only series verified against
# that server's own exposition are mapped; nothing is guessed. Deliberately
# UNMAPPED (see _LLAMACPP_ALWAYS_UNSUPPORTED): llama.cpp has no per-finish-reason
# success counter — no ``request_success_total`` equivalent exists — so
# ``requests_succeeded``/``by_finish_reason`` are reported unknown, not zero.
_LLAMACPP_KV = "llamacpp:kv_cache_usage_ratio"
_LLAMACPP_SUM_FIELDS = {
    "llamacpp:requests_processing": "running",
    "llamacpp:requests_deferred": "waiting",
    "llamacpp:prompt_tokens_total": "prompt_tokens",
    "llamacpp:tokens_predicted_total": "generation_tokens",
}
_LLAMACPP_ALWAYS_UNSUPPORTED = ("requests_succeeded", "by_finish_reason")

# Every live-view field, in the order ``unsupported`` lists them (deterministic
# output, so /status payloads diff cleanly).
_ALL_FIELDS = (
    "running",
    "waiting",
    "prompt_tokens",
    "generation_tokens",
    "requests_succeeded",
    "by_finish_reason",
    "kv_cache_usage",
)


def _label(label_block: str, key: str) -> str | None:
    """Extract ``key="value"`` from a Prometheus ``{...}`` label block (best-effort)."""
    needle = f'{key}="'
    start = label_block.find(needle)
    if start < 0:
        return None
    start += len(needle)
    end = label_block.find('"', start)
    return label_block[start:end] if end > start else None


def _iter_samples(text: str):
    """Yield ``(name, labels, value)`` for each finite metric sample line.

    Skips comments, blanks, malformed lines, and non-finite values (NaN/inf would
    later make ``int()`` raise — the parser is best-effort).
    """
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            left, value = line.rsplit(" ", 1)
            val = float(value)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        brace = left.find("{")
        name = left[:brace] if brace >= 0 else left
        labels = left[brace:] if brace >= 0 else ""
        yield name, labels, val


def _detect_engine(samples: list) -> str | None:
    """Sniff the engine from the series namespaces present, or ``None`` if nothing matches.

    vLLM wins a (pathological) tie: it is the incumbent, and its parse is the one
    every existing deployment depends on.
    """
    for engine, prefix in _PREFIXES:
        if any(name.startswith(prefix) for name, _labels, _val in samples):
            return engine
    return None


def _parse_vllm(samples: list) -> dict:
    """The vLLM reduction — frozen shape, no ``engine``/``unsupported`` keys."""
    sums = dict.fromkeys(_SUM_FIELDS.values(), 0.0)
    kv: float | None = None
    by_reason: dict[str, float] = {}
    for name, labels, val in samples:
        field = _SUM_FIELDS.get(name)
        if field is not None:
            sums[field] += val
        elif name == _KV:
            kv = val if kv is None else max(kv, val)
        elif name == _SUCCESS:
            reason = _label(labels, "finished_reason") or "?"
            by_reason[reason] = by_reason.get(reason, 0.0) + val
    counts = {
        "running": sums["running"],
        "waiting": sums["waiting"],
        "prompt_tokens": sums["prompt_tokens"],
        "generation_tokens": sums["generation_tokens"],
        "requests_succeeded": sum(by_reason.values()),
    }
    out: dict = {field: int(v) for field, v in counts.items() if math.isfinite(v)}
    out["by_finish_reason"] = {k: int(v) for k, v in by_reason.items() if v and math.isfinite(v)}
    if kv is not None:
        out["kv_cache_usage"] = round(kv, 3)
    # Finite samples can still SUM past the float range (issue #349: two 1e308
    # samples make inf, and int(inf) raised OverflowError out of the probe).
    # Such a total is not a measurement: its key is omitted and named in
    # ``unsupported``, the same honesty rule the other engines follow. A sane
    # scrape never takes this branch, so the historical vLLM shape is unchanged.
    overflowed = [field for field, v in counts.items() if not math.isfinite(v)]
    if overflowed:
        out["unsupported"] = overflowed
    return out


def _parse_llamacpp(samples: list) -> dict:
    """Reduce a llama.cpp ``llamacpp:*`` exposition, naming what it cannot report.

    A field is emitted **only if its series actually appeared** in the scrape, so a
    build that does not export one reads "unknown" rather than a fabricated ``0``
    — the whole point of the exercise is telling "0 because idle" apart from
    "unknown because unsupported".
    """
    sums: dict[str, float] = {}
    kv: float | None = None
    for name, _labels, val in samples:
        field = _LLAMACPP_SUM_FIELDS.get(name)
        if field is not None:
            sums[field] = sums.get(field, 0.0) + val
        elif name == _LLAMACPP_KV:
            kv = val if kv is None else max(kv, val)
    out: dict = {"engine": ENGINE_LLAMACPP}
    for field in _ALL_FIELDS:
        # A sum past the float range is not a measurement (issue #349): the
        # field is left out, so ``unsupported`` below names it.
        if field in sums and math.isfinite(sums[field]):
            out[field] = int(sums[field])
    if kv is not None:
        out["kv_cache_usage"] = round(kv, 3)
    out["unsupported"] = [f for f in _ALL_FIELDS if f not in out]
    return out


def parse_metrics(text: str) -> dict:
    """Reduce a backend ``/metrics`` exposition to the live-view numbers.

    Returns ints for counts/tokens and a ``by_finish_reason`` map; ``kv_cache_usage``
    (0..1) is included only when the gauge is present. Unknown/malformed lines are
    skipped, so a partial scrape still yields what it can.

    A **vLLM** scrape (and an empty one) yields exactly the historical dict. A
    **llama.cpp** scrape yields the same fields it can genuinely report plus
    ``engine``/``unsupported``. A scrape carrying series from neither engine
    yields ``engine: "unknown"`` and **no numbers at all** — refusing to answer
    beats answering zero.
    """
    samples = list(_iter_samples(text))
    engine = _detect_engine(samples)
    if engine == ENGINE_LLAMACPP:
        return _parse_llamacpp(samples)
    if engine is None and samples:
        # Some third engine we have never parsed: every field is unknown. (An
        # EMPTY scrape stays on the vLLM path — that is the historical
        # "nothing to report yet" shape, not a foreign engine.)
        return {"engine": ENGINE_UNKNOWN, "unsupported": list(_ALL_FIELDS)}
    return _parse_vllm(samples)


def unsupported_fields(metrics: dict | None) -> frozenset[str]:
    """The live-view fields *this* backend cannot report (empty for vLLM)."""
    return frozenset((metrics or {}).get("unsupported") or ())


def http_get_text(
    url: str,
    *,
    timeout: float = 3.0,
    max_bytes: int = _MAX_BODY_BYTES,
    total_timeout: float | None = None,
) -> str | None:
    """Best-effort GET → body text, or ``None`` if unreachable / non-2xx / oversized.

    Reads at most ``max_bytes`` (+1 to detect overflow): an over-cap body is treated
    as unavailable rather than buffered whole, so a misbehaving backend can't stress
    memory. Never raises: a response cut short mid-body (``IncompleteRead``, an
    ``http.client.HTTPException`` that is not an ``OSError``) is ``None`` too.

    *timeout* is the socket's inactivity timeout: a peer that keeps sending a
    little, often enough, never trips it. *total_timeout* (issue #349) bounds
    the whole exchange instead: once that many seconds have passed the body is
    abandoned and the answer is ``None``. The check runs between reads, so the
    call returns within *total_timeout* plus one *timeout* (name resolution
    is outside both). ``None`` keeps the single unbounded read.
    """
    deadline = None if total_timeout is None else time.monotonic() + total_timeout
    try:
        with urllib.request.urlopen(
            url, timeout=timeout
        ) as r:  # nosec B310 - http(s) only, fixed scheme
            if not (200 <= r.status < 300):
                return None
            data = _read_capped(r, max_bytes + 1, deadline)
            if data is None or len(data) > max_bytes:
                return None  # oversized or out of time → fail rather than buffer or wait
            return data.decode("utf-8", errors="replace")
    except (OSError, ValueError, http.client.HTTPException):  # URLError is an OSError
        return None


_READ_CHUNK = 65536


def _read_capped(response, limit: int, deadline: float | None) -> bytes | None:
    """Up to *limit* bytes of *response*; ``None`` when *deadline* passes first."""
    if deadline is None:
        return response.read(limit)
    chunks: list[bytes] = []
    size = 0
    while size < limit:
        if time.monotonic() > deadline:
            return None
        chunk = response.read1(min(_READ_CHUNK, limit - size))
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
    return b"".join(chunks)


def http_get_json(url: str, *, timeout: float = 3.0) -> dict | None:
    """Best-effort GET → parsed JSON dict, or ``None`` (unreachable / non-dict). Never raises."""
    text = http_get_text(url, timeout=timeout)
    if text is None:
        return None
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def health_ok(base_url: str, *, timeout: float = 3.0, total_timeout: float | None = None) -> bool:
    """True when ``<base_url>/health`` returns 2xx."""
    url = base_url.rstrip("/") + "/health"
    return http_get_text(url, timeout=timeout, total_timeout=total_timeout) is not None


def probe_backend(
    base_url: str, *, timeout: float = 3.0, total_timeout: float | None = None
) -> dict:
    """Live ``{health, metrics}`` for one backend base URL (best-effort, never raises).

    ``health`` is ``"ok"`` / ``"unreachable"``; ``metrics`` is the parsed dict, or
    ``None`` when ``/metrics`` is unreachable, cut short, too slow or cannot be
    parsed (an engine can be loading or down): the ``/health`` verdict already
    in hand is kept. *total_timeout* bounds each of the two requests as
    :func:`http_get_text` describes.
    """
    base = base_url.rstrip("/")
    if not health_ok(base, timeout=timeout, total_timeout=total_timeout):
        # Short-circuit: a down backend has no useful /metrics, so skip the second
        # request (halves the timeout cost for a dead backend).
        return {"health": "unreachable", "metrics": None}
    raw = http_get_text(base + "/metrics", timeout=timeout, total_timeout=total_timeout)
    return {"health": "ok", "metrics": _parse_or_none(raw)}


def _parse_or_none(raw: str | None) -> dict | None:
    """``parse_metrics(raw)``, or ``None`` when there is no body or it cannot be parsed.

    The ``/health`` verdict is already in hand when this runs (issue #349): a
    scrape that cannot be read must not turn a backend that answered into a
    failed probe. ``None`` is what an engine with no ``/metrics`` already
    reports; ``/status`` then marks the busy total partial.
    """
    if raw is None:
        return None
    try:
        return parse_metrics(raw)
    except (ValueError, ArithmeticError, KeyError, TypeError):
        return None
