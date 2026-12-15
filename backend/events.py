from __future__ import annotations

import json
from typing import Any

EVENT_TYPES: tuple[str, ...] = (
    "text_delta",
    "tool_call",
    "observation",
    "done",
    "error",
)


class EventError(ValueError):
    pass


_TEXT_DELTA_FIELDS = ("type", "channel", "step", "text")
_TOOL_CALL_FIELDS = ("type", "step", "name", "arguments")
_OBSERVATION_FIELDS = ("type", "step", "name", "content")
_DONE_FIELDS = ("type", "reply", "schedules", "memory", "candidates")
_ERROR_FIELDS = ("type", "message")


def _require_keys(event: dict[str, Any], keys: tuple[str, ...]) -> None:
    for key in keys:
        if key not in event:
            raise EventError(f"missing field: {key}")


def validate_event(event: dict) -> dict:
    if not isinstance(event, dict):
        raise EventError("event must be a dict")
    event_type = event.get("type")
    if event_type not in EVENT_TYPES:
        raise EventError(f"invalid type: {event_type!r}")

    if event_type == "text_delta":
        _require_keys(event, _TEXT_DELTA_FIELDS)
        channel = event["channel"]
        if channel not in ("thought", "reply"):
            raise EventError(f"invalid channel: {channel!r}")
        if not isinstance(event["step"], int):
            raise EventError("step must be int")
        if not isinstance(event["text"], str):
            raise EventError("text must be str")
    elif event_type == "tool_call":
        _require_keys(event, _TOOL_CALL_FIELDS)
        if not isinstance(event["step"], int):
            raise EventError("step must be int")
        if not isinstance(event["name"], str):
            raise EventError("name must be str")
        if not isinstance(event["arguments"], dict):
            raise EventError("arguments must be a JSON object")
    elif event_type == "observation":
        _require_keys(event, _OBSERVATION_FIELDS)
        if not isinstance(event["step"], int):
            raise EventError("step must be int")
        if not isinstance(event["name"], str):
            raise EventError("name must be str")
        if not isinstance(event["content"], str):
            raise EventError("content must be str")
    elif event_type == "done":
        _require_keys(event, _DONE_FIELDS)
        if not isinstance(event["reply"], str):
            raise EventError("reply must be str")
        if not isinstance(event["schedules"], list):
            raise EventError("schedules must be list")
        if not isinstance(event["memory"], str):
            raise EventError("memory must be str")
        candidates = event["candidates"]
        if candidates is not None and not isinstance(candidates, list):
            raise EventError("candidates must be list or null")
    elif event_type == "error":
        _require_keys(event, _ERROR_FIELDS)
        if not isinstance(event["message"], str):
            raise EventError("message must be str")

    return event


def encode_sse(event: dict) -> str:
    validated = validate_event(event)
    payload = json.dumps(validated, ensure_ascii=False, separators=(",", ":"))
    return f"data: {payload}\n\n"


def parse_sse(raw: str) -> list[dict]:
    events: list[dict] = []
    for frame in raw.split("\n\n"):
        stripped = frame.strip()
        if not stripped:
            continue
        data_chunks: list[str] = []
        for line in frame.splitlines():
            if not line.strip():
                continue
            if line.startswith(":"):
                continue
            if line.startswith("data:"):
                data_chunks.append(line[5:].lstrip())
        if not data_chunks:
            continue
        json_str = "\n".join(data_chunks)
        try:
            parsed = json.loads(json_str)
        except json.JSONDecodeError as exc:
            raise EventError(f"invalid JSON in SSE data: {exc}") from exc
        events.append(validate_event(parsed))
    return events