"""Local vision for explicit camera requests from Reachy Conversation App."""

from __future__ import annotations

import base64
import binascii
import json
import re
from urllib.parse import urlsplit

from ._turn import TurnRequest, build_turn_payload
from .protocol import gen_event_id, gen_response_id

_EXPRESS_LOOK = re.compile(
    r"^(?:(?:reachy|ריצ'י|ריצ׳י)[ ,]+)?(?:(?:please|בבקשה) +)?"
    r"(?:what (?:do|can) you see\b|(?:can|do) you see me\b|"
    r"look (?:at|around)\b|what am i holding\b|מה את[ה]? רואה|מה אני מחזיק[הת]?|"
    r"(?:האם )?(?:את[ה]? )?(?:יכול[ה]? לראות אותי|רואה אותי)|"
    r"תסתכל[י]? (?:על|סביב|קדימה)|תראה[י]? מה)"
)
_NEGATION = re.compile(r"\b(?:do not|don't|never|אל|לא)\b")
_JPEG = "data:image/jpeg;base64,"
_MAX_ENCODED_IMAGE = 2_000_000


def explicit_look(text: str) -> bool:
    """Require a direct supported request before asking the robot for a frame."""
    text = " ".join(text.lower().strip().split())
    return bool(_EXPRESS_LOOK.match(text) and not _NEGATION.search(text))


def image_from_message(payload: dict) -> str | None:
    """Accept one bounded inline JPEG; never fetch a URL supplied by a client."""
    item = payload.get("item")
    if payload.get("type") != "conversation.item.create" or not isinstance(item, dict):
        return None
    if item.get("type") != "message" or item.get("role") != "user":
        return None
    content = item.get("content")
    if not isinstance(content, list) or len(content) != 1 or not isinstance(content[0], dict):
        return None
    part = content[0]
    url = part.get("image_url")
    if part.get("type") != "input_image" or not isinstance(url, str) or not url.startswith(_JPEG):
        return None
    if len(url) > _MAX_ENCODED_IMAGE:
        return None
    try:
        image = base64.b64decode(url[len(_JPEG) :], validate=True)
    except (ValueError, binascii.Error):
        return None
    return url if image.startswith(b"\xff\xd8\xff") else None


def attached_camera_result(payload: dict, call_id: str) -> bool:
    item = payload.get("item")
    if payload.get("type") != "conversation.item.create" or not isinstance(item, dict):
        return False
    if item.get("type") != "function_call_output" or item.get("call_id") != call_id:
        return False
    try:
        result = json.loads(item.get("output", ""))
    except (TypeError, ValueError):
        return False
    return isinstance(result, dict) and result.get("image_attached") is True


def vision_request(url: str, model: str, image: str, question: str, language: str) -> TurnRequest:
    """Build the single multimodal generate request without persisting the frame."""
    target = urlsplit(url)
    if target.scheme != "http" or target.hostname not in {
        "localhost",
        "127.0.0.1",
        "::1",
        "mjolnir-vllm",
    }:
        raise ValueError("Realtime camera vision requires a trusted local backend")
    spoken_language = {"en": "English", "he": "Hebrew"}.get(language, language)
    return TurnRequest(
        url=url,
        headers={"Content-Type": "application/json"},
        body=build_turn_payload(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": image}},
                    ],
                }
            ],
            system_prompt=(
                f"You are Reachy. Answer the user directly in spoken {spoken_language}. "
                "Use only visible evidence. Give one or two short sentences without formatting."
            ),
            model=model,
            max_tokens=128,
            temperature=0.1,
            stream=True,
        ),
    )


class PollenToolEvents:
    """Expose tool waiting as a completed response to the stock app."""

    def __init__(self) -> None:
        self.awaiting_response: str | None = None
        self.public_response: str | None = None

    def translate(self, event: dict) -> list[dict]:
        kind = event["type"]
        response_id = event.get("response_id")
        if kind == "response.created":
            self.awaiting_response = None
            self.public_response = response_id
        events = []
        if self.awaiting_response == response_id and response_id is not None:
            if kind in {"response.interrupted", "response.done"}:
                self.awaiting_response = None
                return events  # The tool response already completed on the client.
            if kind.startswith("response."):
                self.public_response = gen_response_id()
                self.awaiting_response = None
                events.append(
                    {
                        **event,
                        "type": "response.created",
                        "event_id": gen_event_id(),
                        "response_id": self.public_response,
                    }
                )
        if response_id is not None and self.public_response is not None:
            event = {**event, "response_id": self.public_response}
        events.append(event)
        if kind == "response.function_call_arguments.done" and response_id is not None:
            self.awaiting_response = response_id
            events.append({**event, "type": "response.done", "event_id": gen_event_id()})
        return events
