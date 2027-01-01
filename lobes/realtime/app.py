"""The realtime container's FastAPI app — OpenAI ``/v1/audio/*`` surface plus
the ``/v1/realtime`` WebSocket session route.

Runs ONLY in the ``realtime`` fleet container (the ``[realtime]`` extra: fastapi,
uvicorn, httpx, numpy, scipy, silero-vad, torch). The offline dev/CI env has
none of those, so this module is never imported by the unit suite — its logic
lives in stdlib-only modules that ARE tested directly:
:mod:`lobes.realtime.audio_facade` (codec + request parsing),
:mod:`lobes.realtime.tts_client`, :mod:`lobes.realtime._segmenter` (the
server_vad state machine), :mod:`lobes.realtime._session` (event schema +
session bookkeeping), :mod:`lobes.realtime._pcm` (resample-decision +
frame-alignment arithmetic for ``/v1/realtime``), :mod:`lobes.realtime._wire`
(the base64 event codec), :mod:`lobes.realtime._floor` (who holds the
conversational floor), :mod:`lobes.realtime._turn` (the generate call's
shape), :mod:`lobes.realtime._timings` (how per-stage milliseconds
accumulate), and :mod:`lobes.realtime._conversation` (the bridge that wires
those five into one turn). The routes here are thin shells (``# pragma: no cover``)
that wire those modules to a real WebSocket, real Silero VAD, real scipy
resampling, and real HTTP; the live stack is exercised by the curl/WS smoke
tests documented in ``docs/realtime-pipeline.md``.

What this file is allowed to own (issue #151 t6): sockets, threads, HTTP,
asyncio tasks, and time. Not decisions. Every error code, every default,
every state transition and every piece of turn bookkeeping lives in the
stdlib modules above, so that the parts of voice-to-voice that can be wrong
are the parts CI can prove right.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import time
from typing import Annotated

import anyio
import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from scipy.signal import resample as scipy_resample

from ._conversation import (
    WATCHDOG_INTERVAL_MS,
    ConversationBridge,
    GenerateConfig,
    delivery_pause_ms,
    resolve_voice_model,
)
from ._pcm import needs_resample, resampled_frame_count, take_aligned_samples
from ._reachy_vision import (
    PollenToolEvents,
    attached_camera_result,
    image_from_message,
    vision_request,
)
from ._segmenter import Segmenter, SpeechPaused, SpeechResumed, SpeechStarted, SpeechStopped
from ._sentences import SentenceChunker
from ._session import Session, SessionConfigError, event_to_dict, parse_session_config
from ._settings import VOICE_LANE, settings
from ._speculation import LineBuffer, SegmentAudioCache, can_adopt
from ._timings import FIRST_DELTA_STAGE, StageClock
from ._turn import StreamAccumulator, ToolCallResult, TurnRequest, TurnRequestError
from ._wire import DEFAULT_DELTA_CHUNK_BYTES, InboundKind, decide_inbound_message
from .audio_facade import (
    SpeechRequestError,
    aggregate_audio_ready,
    build_stt_forward_fields,
    build_stt_forward_files,
    parse_speech_request,
    pcm_to_container,
)
from .protocol import (
    BYTES_PER_SAMPLE,
    TTS_SAMPLE_RATE,
    VAD_SAMPLE_RATE,
    gen_session_id,
    timestamp_ms,
)
from .tts_client import synthesize

log = logging.getLogger(__name__)

app = FastAPI(title="lobes realtime", version="1")


@app.get("/health")  # pragma: no cover - exercised live, not in the offline suite
async def health() -> dict:
    return {"status": "ok", "service": "model-gear-realtime"}


@app.get("/v1/health/ready")  # pragma: no cover - exercised live, not in the offline suite
async def ready() -> Response:
    """Aggregate readiness over the TTS (Chatterbox) + STT (Parakeet) backends.

    The gateway probes this so it advertises stt/tts as consumable in
    GET /capabilities only when an audio round-trip would actually succeed
    (issue #89). 200 iff both backends report ready; else 503.
    """
    tts_ok = await _probe_backend_ready(settings.tts_url)
    stt_ok = await _probe_backend_ready(settings.stt_url)
    code, body = aggregate_audio_ready(tts_ok, stt_ok)
    return JSONResponse(status_code=code, content=body)


async def _probe_backend_ready(base_url: str) -> bool:  # pragma: no cover
    url = base_url.rstrip("/") + "/v1/health/ready"
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(url)
        return resp.status_code == 200
    except httpx.HTTPError:
        return False


@app.post("/v1/audio/speech")  # pragma: no cover
async def speech(request: Request) -> Response:
    """OpenAI text-to-speech → Chatterbox. Returns a wav/pcm audio body."""
    try:
        body = await request.json()
    except ValueError:
        return _error(400, "request body must be valid JSON")
    try:
        params = parse_speech_request(body)
    except SpeechRequestError as exc:
        return _error(400, str(exc))

    pcm = await synthesize(
        params.input,
        voice=params.voice or settings.default_voice,
        speed=params.speed,
        tts_url=settings.tts_url,
    )
    if not pcm:
        return _error(502, "TTS backend returned no audio")
    data, media_type = pcm_to_container(pcm, params.response_format)
    return Response(content=data, media_type=media_type)


@app.post("/v1/audio/transcriptions")  # pragma: no cover
async def transcriptions(
    file: Annotated[UploadFile, File()],
    language: Annotated[str | None, Form()] = None,
    model: Annotated[str | None, Form()] = None,
) -> Response:
    """OpenAI speech-to-text → forwards the upload to Parakeet (already OpenAI-shaped).

    ``language`` is resolved by the same two-level rule the WebSocket lane
    uses (:func:`~lobes.realtime.audio_facade.build_stt_forward_fields`): the
    caller's own value, else ``REALTIME_LANGUAGE``, else ``en`` — so a Hebrew
    deployment transcribes batch uploads in Hebrew too, and an unconfigured
    one posts byte-for-byte what it always did.
    """
    content = await file.read()
    url = settings.stt_url.rstrip("/") + "/v1/audio/transcriptions"
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                url,
                data=build_stt_forward_fields(language, settings.language),
                files=build_stt_forward_files(
                    content,
                    file.filename or "audio.wav",
                    file.content_type or "audio/wav",
                ),
            )
    except httpx.HTTPError as exc:
        return _error(502, f"STT backend unreachable: {exc}")
    try:
        return JSONResponse(status_code=resp.status_code, content=resp.json())
    except ValueError:
        return _error(502, "STT backend returned a non-JSON response")


def _error(status: int, message: str) -> JSONResponse:  # pragma: no cover
    return JSONResponse(status_code=status, content={"error": {"message": message}})


# ---------------------------------------------------------------------------
# /v1/realtime — one server_vad session per WebSocket (issue #149 t6), plus
# the opt-in voice-to-voice conversation surface (issue #151 t6).
#
# All decisions live in stdlib modules tested offline: _session.py owns the
# event schema/config parsing/teardown, _segmenter.py owns VAD segmentation,
# _pcm.py owns the resample-needed decision and frame alignment, _wire.py owns
# the base64 codec and delta sizing, _floor.py owns the floor state machine,
# _turn.py owns the generate call's shape, and _conversation.py owns the
# translation between all of them. This block is the thin, pragma-no-cover
# glue that wires them to a real WebSocket, a real Silero model, real scipy
# resampling, and real HTTP calls.
# ---------------------------------------------------------------------------

_STT_FORWARD_TIMEOUT = 60.0
# Mirrors _STT_FORWARD_TIMEOUT, and is threaded into the floor's own generate
# deadline below so the two agree by construction rather than by coincidence.
_GENERATE_FORWARD_TIMEOUT = 60.0


class _STTForwardError(RuntimeError):
    """A committed turn's forward to Parakeet failed — never a silent drop.

    Raised by :func:`_forward_turn_to_stt` for every failure mode (unreachable
    backend, non-2xx, non-JSON, or a JSON body missing ``text``); the route
    catches it and turns it into the session's named
    ``error``/``stt_forward_failed`` event via :meth:`Session.fail_transcription`.
    """


async def _forward_turn_to_stt(
    pcm16k: bytes, language: str | None = None
) -> str:  # pragma: no cover
    """Forward one committed turn's 16 kHz PCM16 audio to Parakeet.

    Wraps the raw PCM in a WAV container (:func:`audio_facade.pcm_to_container`
    — never a hand-rolled header) and POSTs it exactly like the batch
    ``/v1/audio/transcriptions`` route above, so a WebSocket turn and a batch
    upload hit the identical backend contract. Raises :class:`_STTForwardError`
    on any failure instead of returning a sentinel, so a caller cannot
    forget to check for one.

    *language* is the SESSION's negotiated language — the connect-URL/
    ``session.update`` override if the client set one, ``REALTIME_LANGUAGE``
    otherwise. Both halves of the multipart body come from
    :mod:`~lobes.realtime.audio_facade`'s pure builders, which is what lets CI
    prove the unconfigured case still posts ``{"language": "en"}`` verbatim
    against a route it cannot import.
    """
    wav_bytes, _media_type = pcm_to_container(pcm16k, "wav", rate=VAD_SAMPLE_RATE)
    url = settings.stt_url.rstrip("/") + "/v1/audio/transcriptions"
    try:
        async with httpx.AsyncClient(timeout=_STT_FORWARD_TIMEOUT) as client:
            resp = await client.post(
                url,
                data=build_stt_forward_fields(language, settings.language),
                files=build_stt_forward_files(wav_bytes),
            )
    except httpx.HTTPError as exc:
        raise _STTForwardError(f"STT backend unreachable: {exc}") from exc
    if resp.status_code != 200:
        raise _STTForwardError(f"STT backend returned HTTP {resp.status_code}")
    try:
        body = resp.json()
    except ValueError as exc:
        raise _STTForwardError("STT backend returned a non-JSON response") from exc
    text = body.get("text") if isinstance(body, dict) else None
    if not isinstance(text, str):
        raise _STTForwardError("STT backend response missing a 'text' field")
    return text


def _load_vad_probability():  # pragma: no cover
    """Load a FRESH Silero VAD model for one session and wrap it as the
    ``Callable[[bytes], float]`` :class:`~lobes.realtime._segmenter.Segmenter`
    expects.

    Loaded per-session, never shared, and never module-level: Silero's loaded
    model object carries its own recurrent (hidden-state) attributes that
    every inference call mutates in place — sharing one instance across
    concurrent sessions would let one session's chunks corrupt another's VAD
    state (the concurrency hazard docs/specs/2026-07-21-...#149.md's s14 flags).
    A fresh load is cheap: the silero-vad wheel bundles its weights
    (``silero_vad/data/*.jit``/``.onnx``) — this makes no network request, so
    a session opens with no egress at VAD-arm time either.

    Imports torch/silero_vad lazily (inside this function, not at module
    import time) so importing ``app.py`` itself never pays torch's import/init
    cost until a session actually needs VAD; the caller runs this in a worker
    thread (``anyio.to_thread.run_sync``) so the event loop is never blocked
    by the load.
    """
    import torch
    from silero_vad import load_silero_vad

    model = load_silero_vad()

    def _probability(chunk: bytes) -> float:
        samples = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
        tensor = torch.from_numpy(samples.copy())
        with torch.no_grad():
            return float(model(tensor, VAD_SAMPLE_RATE).item())

    return _probability


def _resample_to_16k(pcm: bytes, input_rate: int) -> bytes:  # pragma: no cover
    """Resample PCM16 mono LE *pcm* from *input_rate* to 16 kHz (Silero/Parakeet's
    native rate).

    A genuine no-op passthrough when *input_rate* is already 16000 Hz — see
    :func:`lobes.realtime._pcm.needs_resample` — never a resample-to-itself
    round trip through floats. Otherwise uses scipy (already in the
    ``[realtime]`` extra), sized via
    :func:`lobes.realtime._pcm.resampled_frame_count` so the arithmetic itself
    stays covered by the offline suite.
    """
    if not needs_resample(input_rate, VAD_SAMPLE_RATE):
        return pcm
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    if samples.size == 0:
        return b""
    out_len = resampled_frame_count(samples.size, input_rate, VAD_SAMPLE_RATE)
    resampled = scipy_resample(samples, out_len)
    return np.clip(resampled, -32768, 32767).astype("<i2").tobytes()


@app.websocket("/v1/realtime")  # pragma: no cover - exercised live, not in the offline suite
async def realtime(websocket: WebSocket) -> None:
    """One ``server_vad`` session per WebSocket connection.

    Wire format
    -----------
    - **Session config** is passed as QUERY PARAMETERS on the connect URL —
      the same keys :func:`lobes.realtime._session.parse_session_config`
      accepts (``input_audio_format``, ``input_sample_rate``,
      ``input_channels``, ``turn_detection``, ``aec_mode``), e.g.
      ``wss://.../v1/realtime?input_sample_rate=16000``. An invalid config is
      rejected with the named ``error``/``invalid_session_config`` event and
      the socket is closed before any audio is accepted — no session is
      allocated for a rejected config.
    - **Input audio**: streamed as ``input_audio_buffer.append`` JSON TEXT
      events carrying base64-encoded PCM16 mono little-endian audio (see
      :mod:`lobes.realtime._wire` — :func:`~lobes.realtime._wire.decode_event`
      parses the frame, :func:`~lobes.realtime._wire.parse_append_event`
      decodes the base64 ``audio`` field to exact PCM bytes;
      :func:`~lobes.realtime._wire.decide_inbound_message` is the single
      classification point this route calls into for every received
      message). Any chunking granularity is accepted — an append event's
      audio need not align to a whole sample, let alone a whole VAD chunk;
      the server reassembles it. Raw BINARY WebSocket frames are no longer
      accepted (issue #151 — a deliberate, coordinated break with
      reachy-mini-cli, tracked in reachy-mini-cli#115, not a compatibility
      path this route preserves): one arriving now yields the named
      ``error``/``invalid_wire_event`` event instead of being read as
      audio. A well-formed JSON event whose ``type`` is neither
      ``input_audio_buffer.append`` nor ``response.create`` is silently
      ignored — this route adopts the audio-path event shapes only — never
      mistaken for a boundary/audio frame. A malformed frame (invalid JSON,
      or a missing/invalid base64 ``audio`` field) is never a silent drop
      either: it becomes the named ``error``/``invalid_wire_event`` event,
      whose message names which wire-level reason applied
      (``invalid_json`` / ``invalid_append_event`` / ``unsupported_frame_type``,
      per :class:`~lobes.realtime._wire.WireErrorCode`), and the session
      stays open to keep receiving. ``input_sample_rate`` defaults to
      **24000 Hz** (OpenAI-Realtime-compatible) — **16000 Hz is also
      accepted** (Parakeet/Silero's native rate; the server skips resampling
      entirely in that case). Any other rate is rejected as an invalid
      session config. The server resamples 24 kHz to 16 kHz itself
      (server-side, via scipy) — the client never resamples.
    - **Events** (session/boundary/transcription/response/error) are sent
      back as JSON TEXT frames using the schema in
      :mod:`lobes.realtime._session` (:func:`event_to_dict`). Boundary events
      carry the segmenter's own ``at_ms`` (32ms-quantised audio-stream time,
      a different clock from ``timestamp_ms``) and ``speech_stopped`` also
      carries ``reason`` — ``"silence"`` or the ``"max_turn"`` force-commit.
    - The server sends ``session.created`` immediately after the handshake,
      confirming the negotiated config (including the resolved
      ``input_sample_rate``) — a client that omitted every config query
      param can read the effective defaults off this event.

    Conversation is OPT-IN (issue #151)
    ------------------------------------
    A session is ears-only until the client sends a ``response.create``
    event, and a session that never sends one gets exactly the #149
    transcription-only sequence — that is the contract reachy-mini-cli
    depends on. After the trigger (idempotent; send it once at connect, or
    once per turn OpenAI-style), each committed turn's transcript is
    answered: the generate lane is called through
    ``settings.openai_base_url``, the reply text comes back as
    ``response.created``/``response.text.done``, Chatterbox synthesizes it,
    and the audio streams back on THIS connection as sequential
    ``response.audio.delta`` events (base64 PCM16 at 24 kHz — the same rate
    the client sends, so audio-out never resamples), ending in
    ``response.done``.

    Speaking during playback interrupts it: the undelivered remainder is
    never sent, the generate/TTS calls in flight are both cancelled, and
    ``response.interrupted`` goes out with its truncation marker. Every
    response stage has a deadline; on expiry the floor returns to the caller
    with a named error rather than wedging. All of that is decided in
    :mod:`lobes.realtime._floor`/:mod:`lobes.realtime._conversation` — this
    route only pumps it.

    Turn flow
    ---------
    Audio is fed through :class:`~lobes.realtime._segmenter.Segmenter` — real
    Silero VAD injected as the callable it expects (see
    :func:`_load_vad_probability`) — after resampling to 16 kHz when needed.
    A ``SpeechStarted``/``SpeechStopped`` pair becomes
    ``input_audio_buffer.speech_started``/``...speech_stopped`` on the SAME
    connection. A committed turn (``SpeechStopped``, whether reason
    ``"silence"`` or the ``vad_max_turn_ms`` force-commit) is forwarded to
    ``settings.stt_url`` (Parakeet) and completes as
    ``conversation.item.input_audio_transcription.completed`` on the SAME
    connection — or the named ``error``/``stt_forward_failed`` event on any
    forward failure (unreachable backend, non-2xx, non-JSON). A turn is
    never silently dropped.

    If Silero fails to load — or a later VAD call raises mid-session — the
    session receives the named ``error``/``vad_unavailable`` event (never an
    ordinary boundary event) and the connection is then closed: a consumer
    can always distinguish VAD-down from ordinary silence by event type
    alone (silence alone emits nothing).

    Sessions are ephemeral: disconnecting for ANY reason (idle, mid-speech,
    mid-transcription) tears down the session and releases the segmenter via
    :meth:`Session.teardown`; there is no resume — a reconnecting client
    starts a brand-new session with a brand-new id.
    """
    await websocket.accept()
    session: Session | None = None
    segmenter: Segmenter | None = None
    bridge: ConversationBridge | None = None
    tasks = _SessionTasks()
    try:
        opened = await _open_session(websocket)
        if opened is None:
            return  # the config was rejected; the named error is already sent
        session, input_rate = opened
        cancels = _ResponseCancels()
        # ONE stopwatch per session, not per response: the earliest stage
        # (stt) opens on the turn commit, long before the response task that
        # runs the later ones exists.
        clock = StageClock()
        pollen = websocket.query_params.get("client_protocol") == "pollen"
        camera_url = os.environ.get("REALTIME_LOCAL_VISION_URL", "") if pollen else ""
        bridge = _build_bridge(session, cancels, clock, local_camera_enabled=bool(camera_url))
        sender = _Sender(websocket, bridge, pollen=pollen)
        segmenter = await _arm_segmenter(websocket, session)
        if segmenter is None:
            return  # VAD is down; the named error is already sent
        await _pump_session(
            websocket, bridge, sender, cancels, segmenter, input_rate, tasks, clock, camera_url
        )
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("unhandled error in /v1/realtime session")
    finally:
        await tasks.cancel_all()
        if bridge is not None:
            # Cancels whatever generate/TTS call was in flight and drops the
            # undelivered audio. Emits nothing: a client that is already gone
            # cannot act on an interruption event.
            bridge.close()
        if segmenter is not None and segmenter.speaking:
            # Best-effort: the client is already gone by the time we get
            # here on most paths, so the flushed turn is discarded rather
            # than forwarded to STT — nothing could ever deliver its
            # transcript back. teardown() below is what actually matters.
            segmenter.flush(reason="closed")
        if session is not None:
            session.teardown(reason="client_disconnect")


# ---------------------------------------------------------------------------
# Conversation wiring (issue #151 t6): sockets, tasks, HTTP. No decisions.
# ---------------------------------------------------------------------------


def _build_bridge(  # pragma: no cover
    session: Session,
    cancels: "_ResponseCancels",
    clock: StageClock,
    local_camera_enabled: bool = False,
) -> ConversationBridge:
    """Construct this session's conversation bridge from the live settings.

    Every value here is either read straight off ``settings`` or derived by a
    stdlib module — ``resolve_voice_model`` applies the voice lane's
    ``multimodal`` default policy (which ``_turn.py`` deliberately refuses to
    hardcode), ``DEFAULT_DELTA_CHUNK_BYTES`` is the wire codec's own delta
    size (the single source of truth for outbound chunking), and the three
    stage deadlines mirror this module's own forward timeouts (and the
    operator's ``TOOL_WAIT_TIMEOUT_MS``) so the floor and the HTTP client can
    never disagree about how long is too long. The TTS deadline is left at
    the floor's default (60s), which is ``tts_client``'s own httpx read
    timeout.

    The stopwatch is attached here too: the bridge reads it once, at
    ``response.done``, so a turn's timings reach the wire without this module
    deciding anything about what a stage IS.
    """
    bridge = ConversationBridge(
        session,
        cancel_generate=cancels.generate,
        cancel_tts=cancels.tts,
        generate=GenerateConfig(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=resolve_voice_model(settings.openai_model),
            stream=settings.generate_stream,
            first_clause_min_chars=settings.reply_first_clause_min_chars,
        ),
        barge_in_window_ms=settings.barge_in_window_ms,
        continuation_window_ms=settings.continuation_window_ms,
        continuation_tool_hold_ms=settings.continuation_tool_hold_ms,
        transcribe_timeout_ms=int(_STT_FORWARD_TIMEOUT * 1000),
        generate_timeout_ms=int(_GENERATE_FORWARD_TIMEOUT * 1000),
        tool_wait_timeout_ms=settings.tool_wait_timeout_ms,
        chunk_bytes=DEFAULT_DELTA_CHUNK_BYTES,
        local_camera_enabled=local_camera_enabled,
    )
    bridge.set_timings_provider(clock.snapshot)
    return bridge


class _ActiveResponse:  # pragma: no cover
    """The two in-flight calls of ONE response, and the hooks that kill them.

    Per-response, not per-session: the floor's ``cancel_generate``/
    ``cancel_tts`` hooks are fixed at construction, so they route through
    :class:`_ResponseCancels` to whichever response is currently live. A
    response that is still unwinding after an interruption therefore cannot
    have the NEXT turn's calls cancelled out from under it.

    ``cancel_tts`` both sets ``tts_client``'s own ``cancel_event`` (checked
    before each chunk request, so a queued retry stops) AND cancels the task
    (so a synthesis already blocked on the socket stops too). Both, because
    the floor cancels both hooks from every state and cannot know which
    applies.
    """

    def __init__(self, turn_id: int, camera_request: TurnRequest | None = None) -> None:
        self.turn_id = turn_id
        self.camera_request = camera_request
        self.cancelled = False
        self.generate_task: asyncio.Task | None = None
        self.tts_task: asyncio.Task | None = None
        self.tts_cancel = asyncio.Event()
        # The hidden speculation this response may adopt (deviation d9), if any.
        self.speculation: _Speculation | None = None

    def cancel_generate(self) -> None:
        self.cancelled = True
        if self.speculation is not None:
            self.speculation.cancel()
        if self.generate_task is not None:
            self.generate_task.cancel()

    def cancel_tts(self) -> None:
        self.cancelled = True
        self.tts_cancel.set()
        if self.tts_task is not None:
            self.tts_task.cancel()


class _ResponseCancels:  # pragma: no cover
    """Indirection from the floor's fixed cancel hooks to the live response.

    The floor takes its two cancel callables once, at construction, but the
    thing they must cancel changes every turn. One of these per SESSION (a
    local, not a registry keyed by session id) holds the indirection: no
    module-level mutable state, so concurrent sessions cannot reach each
    other's calls and an abandoned entry cannot outlive its socket.
    """

    def __init__(self) -> None:
        self.active: _ActiveResponse | None = None

    def clear(self, response: _ActiveResponse) -> None:
        if self.active is response:
            self.active = None

    def generate(self) -> None:
        if self.active is not None:
            self.active.cancel_generate()

    def tts(self) -> None:
        if self.active is not None:
            self.active.cancel_tts()


class _Sender:  # pragma: no cover
    """Drains the bridge's outbox onto the socket, under one lock.

    The receive loop, the response task and the watchdog all produce events.
    Draining INSIDE the lock (not just sending inside it) is what keeps their
    payloads globally ordered: a second flusher waits, then drains what is
    there, so an interruption event can never overtake the delta that
    preceded it.
    """

    def __init__(
        self, websocket: WebSocket, bridge: ConversationBridge, *, pollen: bool = False
    ) -> None:
        self._websocket = websocket
        self._bridge = bridge
        self._lock = asyncio.Lock()
        self._pollen = PollenToolEvents() if pollen else None

    async def flush(self) -> None:
        async with self._lock:
            for payload in self._bridge.drain():
                for event in self._pollen.translate(payload) if self._pollen else [payload]:
                    await self._websocket.send_json(event)


class _SessionTasks:  # pragma: no cover
    """This session's background tasks — the watchdog and any live response."""

    def __init__(self) -> None:
        self.watchdog: asyncio.Task | None = None
        self.responses: set[asyncio.Task] = set()
        self.speculation: _Speculation | None = None
        # Continuation merge (deviation d9, layer B): the last committed
        # turn's audio, and — once the bridge has taken that commit back — the
        # audio the NEXT commit (and any speculation on it) must be prefixed with.
        self.last_commit_audio = b""
        self.continuation_audio = b""

    def ensure_watchdog(self, bridge: ConversationBridge, sender: _Sender) -> None:
        """Start the deadline watchdog once, when the session first arms.

        Lazy on purpose: an ears-only session that never opts into
        conversation spawns no extra task at all.
        """
        if self.watchdog is None:
            self.watchdog = asyncio.create_task(_watchdog(bridge, sender))

    def drop_speculation(self) -> None:
        """Throw the hidden speculation away, without trace."""
        if self.speculation is not None:
            self.speculation.cancel()
            self.speculation = None

    def track(self, task: asyncio.Task) -> None:
        self.responses.add(task)
        task.add_done_callback(self.responses.discard)

    async def cancel_all(self) -> None:
        self.drop_speculation()
        pending = [task for task in (self.watchdog, *self.responses) if task is not None]
        for task in pending:
            task.cancel()
        for task in pending:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task


async def _watchdog(bridge: ConversationBridge, sender: _Sender) -> None:  # pragma: no cover
    """Drive ``bridge.tick()`` so per-stage deadlines can actually expire.

    Deadlines expire ONLY inside ``tick``; a wedged backend is by definition
    not calling anything else, so without this loop a stuck generate or TTS
    call would strand the floor forever and the named-timeout guarantee would
    be inert.
    """
    interval_s = WATCHDOG_INTERVAL_MS / 1000
    while True:
        await asyncio.sleep(interval_s)
        if bridge.tick():
            await sender.flush()


async def _post_generate(request) -> tuple[int, bytes, dict[str, str]]:  # pragma: no cover
    """The one HTTP call of the generate stage. Shape decided by ``_turn.py``.

    The response HEADERS travel back with the body because a shed lane's
    ``Retry-After`` lives nowhere else — the bridge is what turns it into the
    client-visible message (see
    :func:`lobes.realtime._conversation.describe_generate_http_failure`), and
    it can only do that if the route hands them over.
    """
    async with httpx.AsyncClient(timeout=_GENERATE_FORWARD_TIMEOUT) as client:
        resp = await client.post(request.url, headers=request.headers, json=request.body)
    return resp.status_code, resp.content, dict(resp.headers)


# How long the delivery pump sleeps when there is nothing to send YET. Under
# streaming, "nothing right now" is the normal state between segments — the
# next one is still synthesizing — so the pump idles instead of exiting. Far
# below one 100ms delta, so a segment never waits on the poll.
_DELIVERY_IDLE_POLL_S = 0.01


class _SpeculativeStatus(Exception):  # pragma: no cover
    """The speculative generate call answered non-200 — carried to the adopter
    so the ordinary ``on_generate_response`` failure surfacing still runs."""

    def __init__(self, status_code: int, body: bytes, headers: dict[str, str]) -> None:
        super().__init__(f"speculative generate answered {status_code}")
        self.failure = (status_code, body, headers)


class _Speculation:  # pragma: no cover
    """One hidden run of the pipeline on a provisional pause (deviation d9).

    Touches NOTHING of the session: no bridge call that mutates, no event, no
    history. It owns a transcript, the request it sent, the buffered generate
    stream and a cache of pre-synthesized sentences; the real turn adopts them
    or :meth:`cancel` makes them vanish. See :mod:`._speculation`.
    """

    def __init__(self) -> None:
        self.transcript: str | None = None
        self.transcript_ready = asyncio.Event()
        self.request = None
        self.lines = LineBuffer()
        self.audio = SegmentAudioCache()
        self.tts_cancel = asyncio.Event()
        self.task: asyncio.Task | None = None
        self.synth_task: asyncio.Task | None = None
        self.started = time.monotonic()

    def cancel(self) -> None:
        self.tts_cancel.set()
        for task in (self.task, self.synth_task):
            if task is not None and not task.done():
                task.cancel()
        self.audio.cancel_pending()
        if not self.lines.closed:
            self.lines.close(error=asyncio.CancelledError())


async def _speculative_transcribe(  # pragma: no cover
    spec: _Speculation, audio: bytes, language: str | None
) -> bool:
    """Transcribe the snapshot out of sight. ``False`` means its STT failed.

    ``transcript_ready`` is set in a ``finally`` whatever happens, so an
    adopter waiting on it is never left hanging by a failed — or cancelled —
    forward.
    """
    try:
        spec.transcript = await _forward_turn_to_stt(audio, language)
    except _STTForwardError:
        return False
    finally:
        spec.transcript_ready.set()
    return True


async def _speculative_stream(  # pragma: no cover
    spec: _Speculation, request, segments: asyncio.Queue
) -> None:
    """Buffer the hidden generate stream, chunking sentences onto *segments*.

    Every line is both buffered (for the adopter to replay) and chunked into
    sentences for the pre-synthesizer. A non-200 becomes
    :class:`_SpeculativeStatus`, which the caller closes the line buffer with,
    so the adopter surfaces it through the ordinary failure path.
    """
    chunker = SentenceChunker(eager_first_min_chars=settings.reply_first_clause_min_chars)
    accumulator = StreamAccumulator()
    async with httpx.AsyncClient(timeout=_GENERATE_FORWARD_TIMEOUT) as client:
        async with client.stream(
            "POST", request.url, headers=request.headers, json=request.body
        ) as response:
            if response.status_code != 200:
                body = await response.aread()
                raise _SpeculativeStatus(response.status_code, body, dict(response.headers))
            async for line in response.aiter_lines():
                spec.lines.put(line)
                for item in accumulator.feed_line(line):
                    for sentence in chunker.feed(item.text):
                        await segments.put(sentence)
    if not accumulator.saw_tool_call:
        for sentence in chunker.flush():
            await segments.put(sentence)
    await segments.put(None)


async def _speculate(  # pragma: no cover
    spec: _Speculation, bridge: ConversationBridge, audio: bytes
) -> None:
    """STT -> streamed generate -> synthesis, all out of sight."""
    language = bridge.session.config.language
    try:
        if not await _speculative_transcribe(spec, audio, language):
            return  # the real commit will transcribe (and name any failure) itself
        request = bridge.build_speculative_request(spec.transcript or "")
        if request is None:
            return
        spec.request = request
        segments: asyncio.Queue = asyncio.Queue()
        spec.synth_task = asyncio.create_task(_speculative_synth(spec, segments, language))
        await _speculative_stream(spec, request, segments)
        spec.lines.close()
        log.info(
            "session_id=%s speculation ready in %d ms",
            bridge.session.session_id,
            int((time.monotonic() - spec.started) * 1000),
        )
    except asyncio.CancelledError:
        raise
    # Surfaces in the adopter, or nowhere.
    except Exception as exc:  # noqa: BLE001
        if not spec.lines.closed:
            spec.lines.close(error=exc)


async def _speculative_synth(  # pragma: no cover
    spec: _Speculation, segments: asyncio.Queue, language: str
) -> None:
    """Pre-synthesize sentences in order; a failure is just a cache miss."""
    while True:
        text = await segments.get()
        if text is None:
            return
        slot = spec.audio.reserve(text)
        if slot is None:
            continue
        try:
            pcm = await synthesize(
                text,
                voice=settings.default_voice,
                tts_url=settings.tts_url,
                cancel_event=spec.tts_cancel,
                lane=VOICE_LANE,
                language=language,
            )
        except asyncio.CancelledError:
            slot.cancel()
            raise
        except Exception as exc:  # noqa: BLE001
            slot.set_exception(exc)
            slot.exception()  # mark retrieved: a miss, never an "unretrieved" warning
            continue
        slot.set_result(pcm)


def _start_speculation(  # pragma: no cover
    tasks: _SessionTasks, bridge: ConversationBridge, audio: bytes
) -> None:
    tasks.drop_speculation()
    if not settings.vad_eager_ms or bridge.build_speculative_request("probe") is None:
        return  # off, unarmed, not streaming, or the floor is not listening
    spec = _Speculation()
    spec.task = asyncio.create_task(_speculate(spec, bridge, audio))
    tasks.speculation = spec


async def _replay_speculation(  # pragma: no cover
    speculation: _Speculation,
    accumulator: StreamAccumulator,
    bridge: ConversationBridge,
    turn_id: int,
    queue: asyncio.Queue,
) -> tuple[int, bytes, dict[str, str]] | None:
    """Replay the hidden stream's buffered lines, then follow it live.

    The same request was already sent at the provisional pause, so the adopter
    reads its buffer instead of opening a second connection. A
    :class:`_SpeculativeStatus` the buffer was closed with is returned as the
    ordinary ``(status, body, headers)`` failure triple, so a speculated
    non-200 surfaces byte-identically to a live one.
    """
    try:
        async for line in speculation.lines:
            for item in accumulator.feed_line(line):
                bridge.on_generate_delta(item.text, turn_id=turn_id)
            await _drain_segments(bridge, queue)
    except _SpeculativeStatus as exc:
        return exc.failure
    return None


async def _hold_tool_call(bridge: ConversationBridge, result) -> None:  # pragma: no cover
    """Hold a completed TOOL CALL while the speaker may still be carrying on.

    The one thing that cannot be taken back (deviation d9, layer B). An onset
    during the hold cancels this task, and the call is never sent.
    """
    if not isinstance(result, ToolCallResult):
        return
    hold_ms = bridge.tool_call_hold_ms()
    if hold_ms:
        await asyncio.sleep(hold_ms / 1000)


async def _stream_generate(  # pragma: no cover
    request,
    bridge: ConversationBridge,
    sender: _Sender,
    turn_id: int,
    queue: asyncio.Queue,
    speculation: _Speculation | None = None,
    local_only: bool = False,
) -> tuple[int, bytes, dict[str, str]] | None:
    """Stream the generate call, feeding sentences out as they complete.

    The streaming twin of :func:`_post_generate`, and the whole reason first
    audio stops depending on reply length: every line goes straight into
    :class:`~lobes.realtime._turn.StreamAccumulator`, every text delta into
    the bridge, and every sentence the bridge's chunker completes onto
    *queue* for the synth worker — while generation is still running.

    A NON-200 response is not a stream: the body is read whole and returned
    as ``(status, body, headers)`` for the existing
    :meth:`~lobes.realtime._conversation.ConversationBridge.on_generate_response`
    error path, so ``role_infeasible``/429/503 surfacing is byte-identical to
    the non-streaming lane. ``None`` means the stream completed and the
    bridge was told so.
    """
    accumulator = StreamAccumulator()
    if speculation is not None:
        # ADOPTED (deviation d9): the same request was already sent at the
        # provisional pause. Replay what it has buffered, then follow it live.
        failure = await _replay_speculation(speculation, accumulator, bridge, turn_id, queue)
        if failure is not None:
            return failure
    else:
        async with httpx.AsyncClient(
            timeout=_GENERATE_FORWARD_TIMEOUT, trust_env=not local_only, follow_redirects=False
        ) as client:
            async with client.stream(
                "POST", request.url, headers=request.headers, json=request.body
            ) as response:
                if response.status_code != 200:
                    body = await response.aread()
                    return response.status_code, body, dict(response.headers)
                async for line in response.aiter_lines():
                    for item in accumulator.feed_line(line):
                        bridge.on_generate_delta(item.text, turn_id=turn_id)
                    await _drain_segments(bridge, queue)
    result = accumulator.result()
    await _hold_tool_call(bridge, result)
    bridge.on_generate_stream_end(result, turn_id=turn_id)
    await _drain_segments(bridge, queue)
    await sender.flush()
    return None


async def _drain_segments(  # pragma: no cover
    bridge: ConversationBridge, queue: asyncio.Queue
) -> None:
    """Move every ready segment onto the synth worker's queue, in order."""
    while True:
        pending = bridge.take_pending_segment()
        if pending is None:
            return
        await queue.put(pending)


async def _synth_worker(  # pragma: no cover
    bridge: ConversationBridge,
    sender: _Sender,
    active: _ActiveResponse,
    queue: asyncio.Queue,
    clock: StageClock,
) -> None:
    """Synthesize queued segments, one at a time, in order.

    SEQUENTIAL by design, not by omission: ``TTS_VOICE_CONCURRENCY`` is 1 and
    the floor delivers segments in index order anyway, so a parallel worker
    would buy nothing and could starve segment N of the gate while N+1 holds
    it. The ``awaiting_tool_result`` guard comes FIRST, before any
    ``synthesize`` call, for the same reason the non-streaming path checks it:
    a tool turn must never be spoken.
    """
    tts_timings: dict[str, int] = {}
    while True:
        item = await queue.get()
        if item is None:
            return
        if bridge.awaiting_tool_result:
            return  # the reply became a tool call; nothing here is speakable
        turn_id, segment_index, text = item
        clock.start("tts")
        cached = None
        if active.speculation is not None:
            cached = await active.speculation.audio.get(text)
        if cached is not None:
            clock.stop("tts")
            bridge.on_tts_audio(cached, turn_id=turn_id, segment_index=segment_index)
            await sender.flush()
            continue
        try:
            pcm = await synthesize(
                text,
                voice=settings.default_voice,
                tts_url=settings.tts_url,
                cancel_event=active.tts_cancel,
                lane=VOICE_LANE,
                language=bridge.session.config.language,
                timings_out=tts_timings,
            )
        except httpx.TimeoutException as exc:
            bridge.fail_tts(f"{type(exc).__name__}: {exc}", turn_id=turn_id, timed_out=True)
            await sender.flush()
            return
        clock.stop("tts")
        phonikud_ms = tts_timings.get("phonikud")
        if phonikud_ms is not None:
            clock.record("phonikud", phonikud_ms)
        # Empty audio is the floor's named tts_failed — never a silent segment.
        bridge.on_tts_audio(pcm, turn_id=turn_id, segment_index=segment_index)
        await sender.flush()


async def _pump_delivery(  # pragma: no cover
    bridge: ConversationBridge, sender: _Sender, turn_id: int, clock: StageClock
) -> None:
    """Paced audio-out for a STREAMED reply, across however many segments.

    The non-streaming pump exits the moment ``deliver_next`` answers
    ``False``; here that answer usually means "the next segment is still
    synthesizing", so the loop idles instead and keeps going until the bridge
    says the response is over (``response_in_progress`` — a floor decision,
    not one this file makes). Pacing is the same
    :func:`~lobes.realtime._conversation.delivery_pause_ms` the non-streaming
    path uses, for the same reason: delivery must track the playhead, or
    barge-in is inert.
    """
    started_ms = timestamp_ms()
    chunks_sent = 0
    while bridge.response_in_progress(turn_id):
        if not bridge.deliver_next(turn_id=turn_id):
            await asyncio.sleep(_DELIVERY_IDLE_POLL_S)
            continue
        await sender.flush()
        clock.mark_first_delta()
        chunks_sent += 1
        pause_ms = delivery_pause_ms(
            chunks_sent=chunks_sent,
            chunk_bytes=DEFAULT_DELTA_CHUNK_BYTES,
            sample_rate=TTS_SAMPLE_RATE,
            elapsed_ms=timestamp_ms() - started_ms,
        )
        if pause_ms > 0:
            await asyncio.sleep(pause_ms / 1000)


def _start_pending_response(  # pragma: no cover
    bridge: ConversationBridge,
    sender: _Sender,
    cancels: _ResponseCancels,
    tasks: _SessionTasks,
    clock: StageClock,
    camera_request: TurnRequest | None = None,
) -> None:
    """Launch a response task if the bridge says one is due.

    A background task, not an inline await, precisely so the receive loop
    keeps running while the machine thinks and speaks — that is what makes a
    barge-in possible at all.

    A tool turn comes through here TWICE with the same turn id — once for the
    model's tool call, once for the follow-up generate the client's second
    ``response.create`` releases — and each leg gets its own
    :class:`_ActiveResponse`, so the cancel hooks always point at the calls
    actually in flight.
    """
    turn_id = bridge.take_pending_response()
    if turn_id is None:
        return
    active = _ActiveResponse(turn_id, camera_request)
    # Hand over whatever the pause started; the driver decides adoption.
    active.speculation, tasks.speculation = tasks.speculation, None
    cancels.active = active
    tasks.track(asyncio.create_task(_run_response(bridge, sender, cancels, active, clock)))


async def _run_response(  # pragma: no cover
    bridge: ConversationBridge,
    sender: _Sender,
    cancels: _ResponseCancels,
    active: _ActiveResponse,
    clock: StageClock,
) -> None:
    """Run one response to completion, interruption, or a named failure."""
    try:
        await _drive_response(bridge, sender, active, clock)
    except asyncio.CancelledError:
        raise
    except Exception:
        log.exception("unhandled error in /v1/realtime response")
    finally:
        cancels.clear(active)
    await sender.flush()


async def _drive_response(  # pragma: no cover
    bridge: ConversationBridge, sender: _Sender, active: _ActiveResponse, clock: StageClock
) -> None:
    """generate -> TTS -> pumped audio-out, each stage handed back to the bridge.

    Delivery is a PUMP: one chunk per iteration with an ``await`` on the
    socket between them, so the receive loop gets a turn and an interruption
    lands on the undelivered remainder instead of arriving after every byte
    is already gone.

    A reply that is a TOOL CALL ends this coroutine early — nothing is
    synthesized, the response is NOT completed, and the floor sits in its
    ``tool_wait`` stage until the client's result arrives (or the watchdog's
    ``tick`` expires the wait, which is the one thing that must keep running;
    it is a session-level task and is untouched by this return). The
    follow-up generate is the SAME turn coming back through
    :func:`_start_pending_response` when ``response.create`` releases it.

    ``GENERATE_STREAM`` (default on) routes to :func:`_drive_streamed_response`
    instead; everything below this line is the whole-reply path that
    ``GENERATE_STREAM=false`` selects, unchanged.
    """
    if bridge.request_local_camera(active.turn_id):
        if active.speculation is not None:
            active.speculation.cancel()
        clock.start("tool_wait")
        log.info("Requested one Reachy frame for an explicit look request")
        return
    if active.camera_request is not None or bridge.streaming_enabled:
        await _drive_streamed_response(bridge, sender, active, clock)
        return
    turn_id = active.turn_id
    request = bridge.build_generate_request(turn_id)
    if request is None:
        return  # the turn was interrupted or failed before we got here
    clock.start("generate")
    active.generate_task = asyncio.create_task(_post_generate(request))
    # asyncio.wait(), not `await task`. Barge-in cancels the CHILD, and wait()
    # reports that as ``task.cancelled()`` rather than raising CancelledError
    # here — while OUR OWN cancellation (session teardown cancels the tracked
    # _run_response task this runs inside) still propagates straight out of
    # wait(), with no handler that could swallow it. Awaiting the task directly
    # makes both arrive as the same exception, and telling them apart after the
    # fact is exactly the mistake that lets a torn-down session keep running.
    await asyncio.wait({active.generate_task})
    if active.generate_task.cancelled():
        return  # barge-in or teardown; the floor already emitted
    try:
        status_code, body, headers = active.generate_task.result()
    except httpx.TimeoutException as exc:
        bridge.fail_generate(f"{type(exc).__name__}: {exc}", turn_id=turn_id, timed_out=True)
        return
    except httpx.HTTPError as exc:
        bridge.fail_generate(f"generate backend unreachable: {exc}", turn_id=turn_id)
        return
    bridge.on_generate_response(status_code, body, turn_id=turn_id, headers=headers)
    clock.stop("generate")
    await sender.flush()

    if bridge.awaiting_tool_result:
        # The reply was a tool call: the client has the floor now. Do NOT
        # synthesize and do NOT complete the response — the same turn comes
        # back through _start_pending_response once the result and the next
        # `response.create` arrive, and the follow-up generate accumulates
        # into the SAME `generate` total.
        clock.start("tool_wait")
        return

    pending = bridge.take_pending_synthesis()
    if pending is None:
        return  # empty reply, stale turn, or a named failure — already emitted
    _, reply_text = pending
    # phonikud runs INSIDE synthesize (the diacritizer is not reachable from
    # here), so it reports its own elapsed milliseconds through this mapping
    # rather than the route bracketing a call it cannot see.
    tts_timings: dict[str, int] = {}
    clock.start("tts")
    active.tts_task = asyncio.create_task(
        synthesize(
            reply_text,
            voice=settings.default_voice,
            tts_url=settings.tts_url,
            cancel_event=active.tts_cancel,
            lane=VOICE_LANE,
            language=bridge.session.config.language,
            timings_out=tts_timings,
        )
    )
    # Same shape as the generate stage above, for the same reason: a cancelled
    # synthesis is barge-in's business, our own cancellation is teardown's, and
    # wait() keeps them distinguishable instead of collapsing both into one
    # CancelledError this coroutine would have to sort out by hand.
    await asyncio.wait({active.tts_task})
    if active.tts_task.cancelled():
        return
    try:
        pcm = active.tts_task.result()
    except httpx.TimeoutException as exc:
        bridge.fail_tts(f"{type(exc).__name__}: {exc}", turn_id=turn_id, timed_out=True)
        return
    clock.stop("tts")
    phonikud_ms = tts_timings.get("phonikud")
    if phonikud_ms is not None:
        # Absent for every English reply — an unmeasured stage stays off the
        # wire rather than reporting an honest-looking zero.
        clock.record("phonikud", phonikud_ms)
    # No resample: Chatterbox's PCM16 is already the client's 24 kHz wire
    # rate, so these bytes reach the socket exactly as synthesize() returned
    # them, base64 and nothing else.
    bridge.on_tts_audio(pcm, turn_id=turn_id)
    await sender.flush()
    # PACED delivery, not a drain race. Sending every chunk as fast as the
    # socket accepts it leaves SPEAKING in ~2 ms for ~8 s of audio, so a user
    # talking over the reply is talking while the floor is already LISTENING —
    # barge-in never fires and the history records a reply the user never heard
    # the end of. See delivery_pause_ms for the full reasoning and the measured
    # numbers. asyncio.sleep also yields, so the receive loop runs between
    # chunks and an onset can actually land mid-reply.
    started_ms = timestamp_ms()
    chunks_sent = 0
    while bridge.deliver_next(turn_id=turn_id):
        await sender.flush()
        # Time-to-first-audio is measured at the first chunk that actually
        # LEFT the server, not at the one that was queued — mark_first_delta
        # ignores every later call itself.
        clock.mark_first_delta()
        chunks_sent += 1
        pause_ms = delivery_pause_ms(
            chunks_sent=chunks_sent,
            chunk_bytes=DEFAULT_DELTA_CHUNK_BYTES,
            sample_rate=TTS_SAMPLE_RATE,
            elapsed_ms=timestamp_ms() - started_ms,
        )
        if pause_ms > 0:
            await asyncio.sleep(pause_ms / 1000)


async def _drive_streamed_response(  # pragma: no cover
    bridge: ConversationBridge, sender: _Sender, active: _ActiveResponse, clock: StageClock
) -> None:
    """The streamed turn: generate, synthesize and deliver, all at once.

    Three concurrent pieces, because that overlap IS the feature (approved
    deviation d7): the stream task feeds sentences out as they complete, the
    synth worker turns each into audio in order, and the delivery pump sends
    the first segment's chunks while the second is still being written. First
    audio then costs one short sentence's synthesis instead of the whole
    reply's.

    Cancellation stops all three. ``cancel_generate`` cancels the stream task
    and ``cancel_tts`` the synth worker (both wired through
    :class:`_ActiveResponse`), and the ``finally`` below cancels whatever the
    floor did not, so a barge-in cannot leave a worker speaking into the next
    turn.
    """
    turn_id = active.turn_id
    request = active.camera_request or bridge.build_generate_request(turn_id)
    if request is None:
        return  # the turn was interrupted or failed before we got here
    bridge.begin_generate_stream(turn_id)
    queue: asyncio.Queue = asyncio.Queue()
    clock.start("generate")
    spec = active.speculation
    if spec is not None and not can_adopt(spec.request, request):
        # Something changed between the pause and the commit (or the
        # speculation never got as far as a request): the ordinary path.
        spec.cancel()
        spec = active.speculation = None
    if spec is not None:
        log.info("session_id=%s speculation ADOPTED", bridge.session.session_id)
    active.generate_task = asyncio.create_task(
        _stream_generate(
            request, bridge, sender, turn_id, queue, spec, active.camera_request is not None
        )
    )
    # The synth worker IS the TTS call as far as cancellation is concerned:
    # the floor's cancel_tts hook must reach whatever synthesis is in flight.
    active.tts_task = asyncio.create_task(_synth_worker(bridge, sender, active, queue, clock))
    pump = asyncio.create_task(_pump_delivery(bridge, sender, turn_id, clock))
    try:
        # asyncio.wait(), not `await task` — the same distinction the
        # non-streaming path documents: a cancelled CHILD is barge-in, our own
        # cancellation is teardown, and collapsing both into one
        # CancelledError is exactly the mistake that keeps a torn-down
        # session running.
        await asyncio.wait({active.generate_task})
        if active.generate_task.cancelled():
            return  # barge-in or teardown; the floor already emitted
        try:
            failure = active.generate_task.result()
        except httpx.TimeoutException as exc:
            bridge.fail_generate(f"{type(exc).__name__}: {exc}", turn_id=turn_id, timed_out=True)
            return
        except httpx.HTTPError as exc:
            bridge.fail_generate(f"generate backend unreachable: {exc}", turn_id=turn_id)
            return
        except TurnRequestError as exc:
            # A malformed chunk mid-stream: the named generate failure, never
            # a half-spoken reply presented as a whole one.
            bridge.fail_generate(f"generate stream failed: {exc}", turn_id=turn_id)
            return
        clock.stop("generate")
        if failure is not None:
            status_code, body, headers = failure
            if active.camera_request is not None:
                bridge.fail_generate(f"Local vision returned HTTP {status_code}", turn_id=turn_id)
            else:
                bridge.on_generate_response(status_code, body, turn_id=turn_id, headers=headers)
            await sender.flush()
            return
        if bridge.awaiting_tool_result:
            # The stream ended in a tool call: the client has the floor. Any
            # text prefix was already discarded by the bridge.
            clock.start("tool_wait")
            return
        await queue.put(None)  # no more segments are coming
        await asyncio.wait({active.tts_task, pump})
    finally:
        # Whatever the floor did not already cancel — a failed generate leaves
        # a worker blocked on an empty queue, and a barge-in leaves the pump.
        for task in (active.tts_task, pump):
            if task is not None and not task.done():
                task.cancel()
        if active.speculation is not None:
            active.speculation.cancel()
        await sender.flush()


async def _open_session(websocket: WebSocket) -> tuple[Session, int] | None:  # pragma: no cover
    """Parse the connect-URL config and open a session.

    ``None`` means the config was rejected — the named
    ``invalid_session_config`` error has been sent and the socket closed with
    1008 (policy violation), so the caller just returns.
    """
    raw_config = dict(websocket.query_params)
    try:
        config = parse_session_config(
            raw_config,
            default_turn_detection=settings.default_turn_detection,
            default_aec_mode=settings.default_aec_mode,
            # The operator half of the system-prompt contract; a client's own
            # `system_prompt` connect-config key always overrides it.
            default_system_prompt=settings.default_system_prompt,
            # The deployment's language (REALTIME_LANGUAGE); a client's own
            # `language` connect-config key — or a later `session.update` —
            # overrides it, exactly like the system prompt above.
            default_language=settings.language,
        )
    except SessionConfigError as exc:
        await websocket.send_json(event_to_dict(exc.to_error_event(gen_session_id())))
        await websocket.close(code=1008)
        return None
    session, created_event = Session.create(config, raw_payload=raw_config)
    await websocket.send_json(event_to_dict(created_event))
    return session, config.input_sample_rate


async def _arm_segmenter(  # pragma: no cover
    websocket: WebSocket, session: Session
) -> Segmenter | None:
    """Load Silero and build this session's segmenter.

    ``None`` means the model could not be loaded — the named
    ``vad_unavailable`` error has been sent, which is what lets a consumer
    tell "VAD is down" from "nobody spoke".
    """
    try:
        vad_probability = await anyio.to_thread.run_sync(_load_vad_probability)
    except Exception as exc:
        await websocket.send_json(
            event_to_dict(session.mark_vad_unavailable(f"{type(exc).__name__}: {exc}"))
        )
        return None
    return Segmenter(
        vad_probability,
        vad_threshold=settings.vad_threshold,
        vad_silence_ms=settings.vad_silence_ms,
        vad_prefix_padding_ms=settings.vad_prefix_padding_ms,
        max_turn_ms=settings.vad_max_turn_ms,
        eager_silence_ms=settings.vad_eager_ms or None,
        min_level_pct=settings.vad_min_level_pct,
    )


async def _to_pcm16k(aligned: bytes, input_rate: int) -> bytes:  # pragma: no cover
    """Bring a chunk to Silero/Parakeet's 16 kHz, off the event loop.

    scipy is SYNCHRONOUS CPU work and the bridge runs a single uvicorn loop
    shared by every realtime session and every batch ``/v1/audio/*`` request,
    so a resample runs in a worker thread — the same way
    ``chatterbox_server.py`` offloads its own model work. At 16 kHz there is
    nothing to do and a thread hop would cost more than the passthrough.
    """
    if not needs_resample(input_rate, VAD_SAMPLE_RATE):
        return aligned
    return await anyio.to_thread.run_sync(_resample_to_16k, aligned, input_rate)


async def _emit_turn_events(  # pragma: no cover
    bridge: ConversationBridge,
    sender: _Sender,
    events: list,
    clock: StageClock,
    tasks: _SessionTasks,
) -> None:
    """Relay the segmenter's boundaries, transcribing each committed turn.

    A committed turn goes to Parakeet on this same connection; a failed
    forward becomes the named ``stt_forward_failed`` error, never a silently
    dropped turn. The STT forward stays INLINE (not a task): it is the
    #149 behaviour verbatim, and nothing is speaking yet for a barge-in to
    interrupt. Flushing after every boundary keeps the client's event stream
    live across a slow forward.

    Both segmenter timings reach the wire here — ``at_ms`` on each boundary
    and ``reason`` on the commit — and neither is passed into the floor's
    clock: they are audio-stream time, not wall-clock.
    """
    for event in events:
        if isinstance(event, SpeechPaused):
            # NOT a boundary (deviation d9): nothing goes to the wire or the
            # bridge. The turn stays open; work starts on a snapshot of it.
            _start_speculation(tasks, bridge, tasks.continuation_audio + event.audio)
        elif isinstance(event, SpeechResumed):
            tasks.drop_speculation()
        elif isinstance(event, SpeechStarted):
            tasks.drop_speculation()
            if bridge.on_speech_started(at_ms=event.at_ms):
                # The bridge took the early commit back: this turn is the
                # SAME utterance carrying on, so its audio starts with that
                # commit's. The bridge decides; the route only carries bytes.
                tasks.continuation_audio = tasks.last_commit_audio
                log.info(
                    "session_id=%s continuation: merging %d ms of the previous commit",
                    bridge.session.session_id,
                    len(tasks.continuation_audio) // (VAD_SAMPLE_RATE * BYTES_PER_SAMPLE // 1000),
                )
            else:
                tasks.continuation_audio = b""
            await sender.flush()
        elif isinstance(event, SpeechStopped):
            if event.reason != "silence":
                tasks.drop_speculation()  # max_turn/closed: not the snapshot's turn
            # The commit is where this turn's measurement starts: everything
            # the client waits for (transcription, thinking, speaking) is
            # downstream of it, and `first_delta` is the whole span.
            clock.reset()
            clock.start("stt")
            clock.start(FIRST_DELTA_STAGE)
            bridge.on_speech_stopped(at_ms=event.at_ms, reason=event.reason)
            await sender.flush()
            audio = tasks.continuation_audio + event.audio
            tasks.last_commit_audio, tasks.continuation_audio = audio, b""
            await _transcribe_turn(bridge, sender, audio, clock, tasks)


async def _transcribe_turn(  # pragma: no cover
    bridge: ConversationBridge,
    sender: _Sender,
    audio: bytes,
    clock: StageClock,
    tasks: _SessionTasks,
) -> None:
    spec = tasks.speculation
    if spec is not None:
        # The committed audio is the speculation's snapshot plus trailing
        # non-speech only, so its transcript IS this turn's transcript.
        await spec.transcript_ready.wait()
        if spec.transcript is None:
            tasks.drop_speculation()  # its STT failed: the ordinary path names it
            spec = None
    try:
        if spec is not None:
            text = spec.transcript
        else:
            text = await _forward_turn_to_stt(audio, bridge.session.config.language)
    except _STTForwardError as exc:
        bridge.on_transcription_failed(str(exc))
    else:
        bridge.on_transcript(text)
    clock.stop("stt")
    await sender.flush()


def _tool_wait_ended(
    was_awaiting_tool: bool, bridge: ConversationBridge
) -> bool:  # pragma: no cover
    """Did the control event just ACCEPT the outstanding tool result?

    A REFUSED result leaves the call outstanding, so the wait ends here — not
    at the ``response.create`` that releases the follow-up generate.
    """
    return was_awaiting_tool and not bridge.awaiting_tool_result


async def _feed_audio(  # pragma: no cover
    bridge: ConversationBridge,
    sender: _Sender,
    cancels: _ResponseCancels,
    segmenter: Segmenter,
    pending: bytearray,
    input_rate: int,
    tasks: _SessionTasks,
    clock: StageClock,
) -> bool:
    """Segment whatever whole samples *pending* holds. ``False`` ends the session.

    The only way out of a session from here is a VAD failure: ``_segmenter.py``
    deliberately lets a raising VAD callable propagate (see its module
    docstring), and translating that into the named ``vad_unavailable`` session
    error is this route's job.
    """
    aligned = take_aligned_samples(pending, BYTES_PER_SAMPLE)
    if not aligned:
        return True
    pcm16k = await _to_pcm16k(aligned, input_rate)
    try:
        # torch inference, one call per 32 ms chunk — off the loop for the
        # same reason as the resample above.
        events = await anyio.to_thread.run_sync(segmenter.feed, pcm16k)
    except Exception as exc:
        bridge.fail_vad(f"{type(exc).__name__}: {exc}")
        await sender.flush()
        return False
    await _emit_turn_events(bridge, sender, events, clock, tasks)
    _start_pending_response(bridge, sender, cancels, tasks, clock)
    await sender.flush()
    return True


async def _pump_session(  # pragma: no cover
    websocket: WebSocket,
    bridge: ConversationBridge,
    sender: _Sender,
    cancels: _ResponseCancels,
    segmenter: Segmenter,
    input_rate: int,
    tasks: _SessionTasks,
    clock: StageClock,
    camera_url: str = "",
) -> None:
    """Receive audio until the client goes away, segmenting as it arrives.

    Every received message is classified by
    :func:`~lobes.realtime._wire.decide_inbound_message` — audio (a valid
    ``input_audio_buffer.append`` event), ignorable (a well-formed event
    that is not audio), or malformed (a named ``error`` event, never a silent
    drop). An ignorable event's decoded payload is offered to
    :meth:`~lobes.realtime._conversation.ConversationBridge.on_control_event`,
    which is where ``response.create`` — and only ``response.create`` — is
    acted on. This loop is a thin dispatch over those two pure decisions;
    both are tested offline in ``tests/test_realtime_wire.py`` and
    ``tests/test_realtime_conversation.py``, since this route (like every
    route in this module) is never imported by the offline suite.
    """
    pending = bytearray()
    camera_ack: str | None = None
    camera_used: str | None = None
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            return
        decision = decide_inbound_message(message)
        if decision.kind is InboundKind.IGNORED:
            payload = decision.payload or {}
            call = bridge.outstanding_tool_call
            if camera_url and call and call.name == "camera" and not call.answered:
                if attached_camera_result(payload, call.call_id):
                    camera_ack = call.call_id
                    continue
                if camera_ack == call.call_id and camera_used != call.call_id:
                    image = image_from_message(payload)
                    if image is not None:
                        camera_used = call.call_id
                        tasks.track(
                            asyncio.create_task(
                                _answer_camera(
                                    image,
                                    camera_url,
                                    call.call_id,
                                    bridge,
                                    sender,
                                    cancels,
                                    tasks,
                                    clock,
                                )
                            )
                        )
                        continue
            was_awaiting_tool = bridge.awaiting_tool_result
            if not bridge.on_control_event(decision.payload):
                continue
            tasks.ensure_watchdog(bridge, sender)
            if _tool_wait_ended(was_awaiting_tool, bridge):
                clock.stop("tool_wait")
            await sender.flush()
            _start_pending_response(bridge, sender, cancels, tasks, clock)
            continue
        if decision.kind is InboundKind.ERROR:
            bridge.on_wire_error(decision.error)
            await sender.flush()
            continue
        audio = decision.audio

        pending.extend(audio)
        if not await _feed_audio(
            bridge, sender, cancels, segmenter, pending, input_rate, tasks, clock
        ):
            return  # VAD is down; the named error is already sent


async def _answer_camera(image, camera_url, call_id, bridge, sender, cancels, tasks, clock) -> None:
    call = bridge.outstanding_tool_call
    if call is None or call.call_id != call_id or call.answered:
        return
    request = None
    try:
        request = vision_request(
            camera_url,
            os.environ.get("REALTIME_LOCAL_VISION_MODEL", "nemotron-3.5-super-vl"),
            image,
            bridge.local_camera_question,
            bridge.session.config.language,
        )
        output = {"status": "Camera frame captured"}
        log.info("Routing a Reachy camera turn directly to local multimodal generation")
    except ValueError as exc:
        log.warning("Local vision was not configured correctly (%s)", type(exc).__name__)
        output = {"error": "The local vision model is unavailable."}
    if bridge.on_function_call_output(
        {
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": call_id,
                "output": json.dumps(output),
            },
        }
    ):
        clock.stop("tool_wait")
        bridge.arm()
        _start_pending_response(bridge, sender, cancels, tasks, clock, request)
        await sender.flush()


def main() -> None:  # pragma: no cover - process entrypoint
    logging.basicConfig(level=logging.INFO)
    log.info("starting lobes realtime on %s:%d", settings.host, settings.port)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
