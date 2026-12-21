"""Opt-in clause streaming on ``POST /v1/audio/speech`` (``stream_format: "audio"``).

The TTS engines return nothing until a whole input is synthesized (BlueTTS on
the Thor, 2026-12-21: ~0.45 s fixed + ~17 ms per character), so a buffered
response's first byte waits for the whole text. With ``stream_format: "audio"``
the bridge splits the input into clauses and sends each clause's PCM as soon as
it is ready. These tests pin the request contract and the split; the route
itself is a ``pragma: no cover`` FastAPI shell.
"""

from __future__ import annotations

import pytest

from lobes.realtime._tts_text import _base_char_length
from lobes.realtime.audio_facade import (
    SpeechRequestError,
    parse_speech_request,
    split_speech_clauses,
)


def test_no_stream_format_keeps_the_buffered_response() -> None:
    assert parse_speech_request({"input": "hi", "response_format": "pcm"}).stream is False
    assert (
        parse_speech_request(
            {"input": "hi", "response_format": "pcm", "stream_format": None}
        ).stream
        is False
    )


def test_stream_format_audio_with_pcm_opts_in() -> None:
    params = parse_speech_request(
        {"input": "hi", "response_format": "pcm", "stream_format": "audio"}
    )
    assert params.stream is True
    assert params.response_format == "pcm"


def test_stream_format_is_case_insensitive() -> None:
    body = {"input": "hi", "response_format": "PCM", "stream_format": "AUDIO"}
    assert parse_speech_request(body).stream is True


def test_streaming_wav_is_refused() -> None:
    with pytest.raises(SpeechRequestError, match="needs response_format 'pcm'"):
        parse_speech_request({"input": "hi", "stream_format": "audio"})


def test_sse_is_refused_not_silently_buffered() -> None:
    with pytest.raises(SpeechRequestError, match="not served"):
        parse_speech_request({"input": "hi", "response_format": "pcm", "stream_format": "sse"})


@pytest.mark.parametrize("bad", ["chunks", 1, True, ["audio"]])
def test_unknown_stream_format_is_refused(bad: object) -> None:
    with pytest.raises(SpeechRequestError, match="unsupported stream_format"):
        parse_speech_request({"input": "hi", "response_format": "pcm", "stream_format": bad})


def test_short_input_is_one_clause() -> None:
    assert split_speech_clauses("שלום, מה שלומך?") == ["שלום, מה שלומך?"]


def test_first_clause_breaks_at_a_comma_once_long_enough() -> None:
    text = (
        "היום בבוקר הלכתי לשוק הגדול בעיר, קניתי ירקות טריים ופירות, "
        "ואחר כך חזרתי הביתה לבשל ארוחת צהריים."
    )
    clauses = split_speech_clauses(text)
    assert len(clauses) == 2
    assert clauses[0] == "היום בבוקר הלכתי לשוק הגדול בעיר,"
    # Only the FIRST clause breaks at a comma; the rest waits for a terminator.
    assert clauses[1].startswith("קניתי") and clauses[1].endswith("צהריים.")


def test_sentences_split_and_nothing_is_dropped() -> None:
    text = "First sentence is here. Second one follows!  Third? Yes, the last one."
    clauses = split_speech_clauses(text)
    assert len(clauses) > 1
    assert " ".join(clauses).split() == text.split()


def test_crumbs_merge_forward() -> None:
    clauses = split_speech_clauses("כן. זה בסדר גמור, נדבר מחר בבוקר.")
    assert all(_base_char_length(c) >= 12 for c in clauses)


def test_a_trailing_crumb_merges_into_the_clause_before_it() -> None:
    # Measured on the Thor: split in two, the 8-char crumb cost ~0.5 s of
    # synthesis for 0.6 s of audio.
    assert split_speech_clauses("שלום, מה שלומך היום? הכל טוב.") == [
        "שלום, מה שלומך היום? הכל טוב."
    ]


def test_run_on_is_cut() -> None:
    text = " ".join(["מילה"] * 120)  # ~600 base chars, no punctuation at all
    clauses = split_speech_clauses(text)
    assert len(clauses) > 1
    assert all(_base_char_length(c) <= 220 for c in clauses)
    assert " ".join(clauses).split() == text.split()


def test_blank_input_has_no_clauses() -> None:
    assert split_speech_clauses("   ") == []
