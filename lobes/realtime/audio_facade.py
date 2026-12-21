"""Pure helpers for the OpenAI ``/v1/audio/*`` facade — stdlib only.

The FastAPI routes live in :mod:`lobes.realtime.app` (which needs the
``[realtime]`` extra). The *logic* — parsing a ``/v1/audio/speech`` request and
wrapping raw PCM16 in an audio container — lives here so it is importable and
unit-testable without fastapi/httpx (the offline dev env has neither).

Chatterbox returns raw PCM16 mono @ 24000 Hz. We expose two OpenAI ``response_format``
values: ``wav`` (default; a self-describing container) and ``pcm`` (raw bytes,
24000 Hz). ``mp3``/``opus``/``aac``/``flac`` need an encoder (ffmpeg) and are a
documented follow-up — they return HTTP 400 for now.
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass

from ._sentences import DEFAULT_MIN_SENTENCE_CHARS, SentenceChunker
from ._session import DEFAULT_LANGUAGE
from ._tts_text import _base_char_length
from .protocol import TTS_SAMPLE_RATE

SUPPORTED_FORMATS = ("wav", "pcm")

# The multipart file part a turn's audio travels in. A fixed name/type,
# because the turn is always the WAV container pcm_to_container built.
STT_TURN_FILENAME = "turn.wav"
STT_WAV_CONTENT_TYPE = "audio/wav"
_MEDIA_TYPE = {"wav": "audio/wav", "pcm": "audio/pcm"}

# OpenAI's documented /v1/audio/speech ``speed`` multiplier range. Out-of-range
# values are clamped (not rejected) so naive callers keep working — mirroring the
# response_format-defaults-to-wav philosophy above.
_OPENAI_SPEED_MIN = 0.25
_OPENAI_SPEED_MAX = 4.0


class SpeechRequestError(ValueError):
    """The ``/v1/audio/speech`` request was invalid or unsupported (→ HTTP 400)."""


@dataclass(frozen=True)
class SpeechParams:
    """A validated ``/v1/audio/speech`` request (voice/speed still optional)."""

    input: str
    voice: str | None
    response_format: str
    speed: int | None  # speed percentage (100 = normal); None → service default
    # Opt-in clause streaming (``stream_format: "audio"``): the route sends each
    # clause's PCM as soon as it is synthesized instead of the whole text at
    # once. False — the default — is the buffered response, byte for byte.
    stream: bool = False


# OpenAI's ``stream_format`` values. Only ``audio`` (raw audio bytes as they are
# produced) is served; ``sse`` (base64 audio in server-sent events) is not.
STREAM_FORMAT_AUDIO = "audio"
_STREAM_FORMATS = (STREAM_FORMAT_AUDIO, "sse")


def parse_speech_request(body: object) -> SpeechParams:
    """Validate an OpenAI ``/v1/audio/speech`` JSON body. Raises on bad input.

    ``input`` is required. ``response_format`` defaults to ``wav`` (OpenAI's
    default is mp3, which we cannot encode yet — defaulting to wav keeps naive
    callers working instead of 400ing them). OpenAI ``speed`` is a 0.25–4.0
    multiplier (clamped to that range here); converted to a percentage so
    ``1.0 → 100`` (accepted for API compatibility; Chatterbox ignores it).
    """
    if not isinstance(body, dict):
        raise SpeechRequestError("request body must be a JSON object")
    text = body.get("input")
    if not isinstance(text, str) or not text.strip():
        raise SpeechRequestError("'input' is required and must be a non-empty string")
    voice = body.get("voice")
    if voice is not None and not isinstance(voice, str):
        raise SpeechRequestError("'voice' must be a string")
    fmt = body.get("response_format") or "wav"
    if not isinstance(fmt, str):
        raise SpeechRequestError("'response_format' must be a string")
    fmt = fmt.lower()
    if fmt not in SUPPORTED_FORMATS:
        raise SpeechRequestError(
            f"unsupported response_format {fmt!r}; supported: {', '.join(SUPPORTED_FORMATS)} "
            "(mp3/opus/aac/flac need an encoder — not yet available)"
        )
    raw_speed = body.get("speed")
    speed: int | None = None
    if raw_speed is not None:
        try:
            multiplier = float(raw_speed)
        except (TypeError, ValueError):
            raise SpeechRequestError("'speed' must be a number") from None
        # Clamp to OpenAI's 0.25–4.0 range before converting to a percentage.
        multiplier = max(_OPENAI_SPEED_MIN, min(_OPENAI_SPEED_MAX, multiplier))
        speed = int(round(multiplier * 100))
    stream = _parse_stream_format(body.get("stream_format"), fmt)
    return SpeechParams(input=text, voice=voice, response_format=fmt, speed=speed, stream=stream)


def _parse_stream_format(raw: object, response_format: str) -> bool:
    """``stream_format`` → whether to stream clause by clause.

    Absent or null keeps the buffered response. ``audio`` streams, and only with
    ``response_format: "pcm"``: a WAV header declares the data length up front,
    which a stream does not know yet. ``sse`` is OpenAI's other value and is
    refused rather than silently answered as something else.
    """
    if raw is None:
        return False
    if not isinstance(raw, str) or raw.lower() not in _STREAM_FORMATS:
        raise SpeechRequestError(
            f"unsupported stream_format {raw!r}; supported: {STREAM_FORMAT_AUDIO!r}"
        )
    if raw.lower() != STREAM_FORMAT_AUDIO:
        raise SpeechRequestError(
            f"stream_format {raw.lower()!r} is not served; use {STREAM_FORMAT_AUDIO!r}"
        )
    if response_format != "pcm":
        raise SpeechRequestError(
            "stream_format 'audio' needs response_format 'pcm' "
            "(a WAV header declares a length a stream does not know yet)"
        )
    return True


def split_speech_clauses(text: str) -> list[str]:
    """Split one ``/v1/audio/speech`` input into the pieces a stream synthesizes.

    The same chunker the ``/v1/realtime`` replies use, fed the whole text at
    once: sentences end at ``. ! ? … :`` followed by whitespace, the FIRST one
    may also end at a comma or semicolon once it is 24 base characters long
    (that piece decides time-to-first-audio), crumbs under 12 base characters
    merge forward, and run-ons are cut at 220. Joined with spaces, the pieces
    are the input with its whitespace normalized; nothing is dropped.
    """
    chunker = SentenceChunker()
    pieces = [p for p in chunker.feed(text) + chunker.flush() if p.strip()]
    # The chunker merges a trailing crumb only when flush() itself released the
    # sentence before it; fed the whole text at once, feed() released that one,
    # so a closing "הכל טוב." would cost a synthesis of its own (~0.45 s fixed,
    # measured on the Thor) for under a second of audio. Merge it back.
    if len(pieces) > 1 and _base_char_length(pieces[-1]) < DEFAULT_MIN_SENTENCE_CHARS:
        pieces[-2:] = [f"{pieces[-2]} {pieces[-1]}"]
    return pieces


def pcm_to_container(
    pcm: bytes, response_format: str, rate: int = TTS_SAMPLE_RATE
) -> tuple[bytes, str]:
    """Wrap raw PCM16 mono bytes in the requested container.

    Returns ``(bytes, media_type)``. ``wav`` builds a self-describing RIFF/WAVE
    container (stdlib :mod:`wave`); ``pcm`` returns the raw bytes untouched.
    """
    fmt = response_format.lower()
    if fmt == "pcm":
        return pcm, _MEDIA_TYPE["pcm"]
    if fmt == "wav":
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(rate)
            wf.writeframes(pcm)
        return buf.getvalue(), _MEDIA_TYPE["wav"]
    raise SpeechRequestError(
        f"unsupported response_format {fmt!r}; supported: {', '.join(SUPPORTED_FORMATS)}"
    )


def resolve_stt_language(requested: str | None, default: str = DEFAULT_LANGUAGE) -> str:
    """The language code one STT call declares: *requested*, else *default*.

    Two levels, the same shape the session config uses: a caller's own value
    (a ``/v1/realtime`` session's negotiated ``language``, or the batch
    route's ``language`` form field) wins over the deployment default
    (``REALTIME_LANGUAGE``), which wins over the built-in ``"en"``. A blank or
    absent request is NOT a language — it falls through to the default rather
    than declaring ``""`` to Parakeet.
    """
    text = (requested or "").strip()
    return text or (default or DEFAULT_LANGUAGE)


def build_stt_forward_fields(
    language: str | None, default: str = DEFAULT_LANGUAGE
) -> dict[str, str]:
    """The multipart FORM fields of one Parakeet ``/v1/audio/transcriptions`` POST.

    Exactly one field, ``language`` — so an unconfigured deployment sends
    ``{"language": "en"}``, byte-for-byte what this route sent before the
    Hebrew work landed. Pure and stdlib-only precisely so that byte-identity
    is a test, not a claim about a route CI cannot import.
    """
    return {"language": resolve_stt_language(language, default)}


def build_stt_forward_files(
    content: bytes,
    filename: str = STT_TURN_FILENAME,
    content_type: str = STT_WAV_CONTENT_TYPE,
) -> dict[str, tuple[str, bytes, str]]:
    """The multipart FILE part of the same POST, in httpx's ``files=`` shape."""
    return {"file": (filename or STT_TURN_FILENAME, content, content_type or STT_WAV_CONTENT_TYPE)}


def aggregate_audio_ready(tts_ready: bool, stt_ready: bool) -> tuple[int, dict]:
    """Aggregate Chatterbox (TTS) + Parakeet (STT) readiness into one
    ``(http_status, body)`` for the realtime bridge's ``/v1/health/ready`` (#89).

    Returns ``(200, {"status": "ready"})`` only when BOTH backends are ready;
    otherwise ``(503, {"status": "not_ready", "not_ready": [...]})`` naming the
    side(s) that are not ready. The gateway probes this aggregate so it advertises
    stt/tts as consumable only when an audio round-trip would actually succeed.
    """
    not_ready = [name for name, ok in (("tts", tts_ready), ("stt", stt_ready)) if not ok]
    if not_ready:
        return 503, {"status": "not_ready", "not_ready": not_ready}
    return 200, {"status": "ready"}
