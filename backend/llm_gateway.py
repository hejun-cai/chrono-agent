from __future__ import annotations

import asyncio
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

from dotenv import load_dotenv
from openai import AsyncOpenAI

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DOTENV_LOADED = False

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_RETRY_BACKOFFS = (0.5, 1.0)
_MAX_ATTEMPTS = 3


class ConfigError(Exception):
    def __init__(self, field: str) -> None:
        self.field = field
        super().__init__(f"Missing or invalid required environment variable: {field}")


class GatewayError(Exception):
    pass


@dataclass(frozen=True)
class GatewaySettings:
    endpoint: str
    model: str
    api_key: str
    timeout: float
    max_steps: int
    fallback_model: str
    thinking: str
    reasoning_effort: str


@dataclass(frozen=True)
class ReasoningDelta:
    text: str


@dataclass(frozen=True)
class ContentDelta:
    text: str


@dataclass(frozen=True)
class ToolCallComplete:
    id: str
    name: str
    arguments: dict


@dataclass(frozen=True)
class TurnComplete:
    content: str | None
    reasoning_content: str | None
    tool_calls: list[dict]


def _ensure_dotenv_loaded() -> None:
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    env_path = _REPO_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)
    _DOTENV_LOADED = True


def _require_env(name: str, *, strip: bool = False) -> str:
    raw = os.environ.get(name)
    if raw is None:
        raise ConfigError(name)
    value = raw.strip() if strip else raw
    if not value:
        raise ConfigError(name)
    return value


def _base_url_from_endpoint(endpoint: str) -> str:
    endpoint = endpoint.rstrip("/")
    suffix = "/chat/completions"
    if endpoint.endswith(suffix):
        base = endpoint[: -len(suffix)].rstrip("/")
        return base if base else endpoint
    return endpoint


def _thinking_extra_body(settings: GatewaySettings) -> dict[str, Any]:
    thinking_type = "enabled" if settings.thinking.strip().lower() == "enabled" else "disabled"
    return {
        "thinking": {"type": thinking_type},
        "reasoning_effort": settings.reasoning_effort,
    }


def load_settings() -> GatewaySettings:
    _ensure_dotenv_loaded()

    endpoint = _require_env("LLM_ENDPOINT", strip=True)
    model = _require_env("LLM_MODEL", strip=True)
    api_key = _require_env("LLM_API_KEY", strip=True)

    timeout = float(os.environ.get("LLM_TIMEOUT", "60"))
    max_steps = int(os.environ.get("LLM_MAX_STEPS", "6"))
    fallback_model = os.environ.get("LLM_FALLBACK_MODEL", "")
    thinking = os.environ.get("LLM_THINKING", "enabled")
    reasoning_effort = os.environ.get("LLM_REASONING_EFFORT", "low")

    return GatewaySettings(
        endpoint=endpoint,
        model=model,
        api_key=api_key,
        timeout=timeout,
        max_steps=max_steps,
        fallback_model=fallback_model,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
    )


def _is_retryable(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if status is not None and int(status) in RETRYABLE_STATUS_CODES:
        return True
    name = type(exc).__name__
    if "Timeout" in name or "timeout" in str(exc).lower():
        return True
    response = getattr(exc, "response", None)
    if response is not None:
        code = getattr(response, "status_code", None)
        if code is not None and int(code) in RETRYABLE_STATUS_CODES:
            return True
    return False


def _reasoning_text_from_delta(delta: Any) -> str | None:
    text = getattr(delta, "reasoning_content", None)
    if text:
        return text
    extra = getattr(delta, "model_extra", None)
    if isinstance(extra, dict):
        nested = extra.get("reasoning_content")
        if nested:
            return nested
    return None


def _make_client(settings: GatewaySettings) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=settings.api_key,
        base_url=_base_url_from_endpoint(settings.endpoint),
        timeout=settings.timeout,
    )


async def stream_chat(
    settings: GatewaySettings,
    messages: list[dict],
    tools: list[dict] | None = None,
    *,
    client: AsyncOpenAI | None = None,
) -> AsyncIterator[ReasoningDelta | ContentDelta | ToolCallComplete | TurnComplete]:
    owned_client = client is None
    if owned_client:
        client = _make_client(settings)

    create_kwargs: dict[str, Any] = {
        "model": settings.model,
        "messages": messages,
        "stream": True,
        "extra_body": _thinking_extra_body(settings),
    }
    if tools is not None:
        create_kwargs["tools"] = tools

    try:
        for attempt in range(_MAX_ATTEMPTS):
            yielded_any = False
            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            tool_buffers: dict[int, dict[str, str | None]] = defaultdict(
                lambda: {"id": None, "name": None, "arguments": ""}
            )

            try:
                stream = await client.chat.completions.create(**create_kwargs)
                async for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta

                    reasoning_piece = _reasoning_text_from_delta(delta)
                    if reasoning_piece:
                        reasoning_parts.append(reasoning_piece)
                        yielded_any = True
                        yield ReasoningDelta(text=reasoning_piece)

                    if delta.content:
                        content_parts.append(delta.content)
                        yielded_any = True
                        yield ContentDelta(text=delta.content)

                    if delta.tool_calls:
                        for tc in delta.tool_calls:
                            idx = tc.index if tc.index is not None else 0
                            slot = tool_buffers[idx]
                            if tc.id:
                                slot["id"] = tc.id
                            fn = tc.function
                            if fn is not None:
                                if fn.name:
                                    slot["name"] = fn.name
                                if fn.arguments:
                                    slot["arguments"] = (slot["arguments"] or "") + fn.arguments

                completed_tools: list[tuple[str, str, dict, str]] = []
                for idx in sorted(tool_buffers):
                    slot = tool_buffers[idx]
                    tool_id = slot["id"]
                    tool_name = slot["name"]
                    args_raw = slot["arguments"] or ""
                    if not tool_id and not tool_name and not args_raw:
                        continue
                    if not tool_id or not tool_name:
                        raise GatewayError("Incomplete tool call metadata in stream")
                    try:
                        args_dict = json.loads(args_raw)
                    except json.JSONDecodeError as exc:
                        raise GatewayError("Tool call arguments are not valid JSON") from exc
                    if not isinstance(args_dict, dict):
                        raise GatewayError("Tool call arguments must be a JSON object")
                    completed_tools.append((tool_id, tool_name, args_dict, args_raw))

                message_tool_calls: list[dict] = []
                for tool_id, tool_name, args_dict, args_raw in completed_tools:
                    yielded_any = True
                    yield ToolCallComplete(id=tool_id, name=tool_name, arguments=args_dict)
                    message_tool_calls.append(
                        {
                            "id": tool_id,
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": args_raw,
                            },
                        }
                    )

                full_reasoning = "".join(reasoning_parts) if reasoning_parts else None
                full_content = "".join(content_parts) if content_parts else None
                yield TurnComplete(
                    content=full_content,
                    reasoning_content=full_reasoning,
                    tool_calls=message_tool_calls,
                )
                return

            except Exception as exc:
                if yielded_any:
                    raise GatewayError("LLM stream failed after partial output") from exc
                if attempt < _MAX_ATTEMPTS - 1 and _is_retryable(exc):
                    await asyncio.sleep(_RETRY_BACKOFFS[attempt])
                    continue
                raise GatewayError("LLM request failed") from exc
    finally:
        if owned_client and client is not None:
            await client.close()