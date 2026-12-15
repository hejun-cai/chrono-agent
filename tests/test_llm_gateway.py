from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import backend.llm_gateway as gw
from backend.llm_gateway import (
    ConfigError,
    ContentDelta,
    GatewayError,
    GatewaySettings,
    ReasoningDelta,
    ToolCallComplete,
    TurnComplete,
    load_settings,
    stream_chat,
)


@pytest.fixture(autouse=True)
def _reset_dotenv_flag():
    gw._DOTENV_LOADED = False
    with patch.object(gw, "load_dotenv"):
        yield
    gw._DOTENV_LOADED = False


def _settings(**overrides) -> GatewaySettings:
    base = dict(
        endpoint="https://api.example.com/chat/completions",
        model="test-model",
        api_key="sk-test",
        timeout=60.0,
        max_steps=6,
        fallback_model="",
        thinking="enabled",
        reasoning_effort="low",
    )
    base.update(overrides)
    return GatewaySettings(**base)


def _chunk(*, content=None, reasoning_content=None, tool_calls=None, model_extra=None):
    delta = SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
        tool_calls=tool_calls,
        model_extra=model_extra,
    )
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


async def _aiter(*items):
    for item in items:
        yield item


class _RetryableHTTPError(Exception):
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}")


async def _broken_stream_gen():
    yield _chunk(content="partial")
    raise RuntimeError("stream broke")


def test_config_error_missing_api_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_ENDPOINT", "https://api.example.com/chat/completions")
    monkeypatch.setenv("LLM_MODEL", "m")
    with pytest.raises(ConfigError) as exc_info:
        load_settings()
    assert "LLM_API_KEY" in str(exc_info.value)


def test_config_error_missing_endpoint(monkeypatch):
    monkeypatch.delenv("LLM_ENDPOINT", raising=False)
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("LLM_API_KEY", "k")
    with pytest.raises(ConfigError) as exc_info:
        load_settings()
    assert "LLM_ENDPOINT" in str(exc_info.value)


def test_config_error_missing_model(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("LLM_ENDPOINT", "https://api.example.com/chat/completions")
    monkeypatch.setenv("LLM_API_KEY", "k")
    with pytest.raises(ConfigError) as exc_info:
        load_settings()
    assert "LLM_MODEL" in str(exc_info.value)


@pytest.mark.asyncio
async def test_stream_event_order_and_tool_call_parsing():
    tool_calls_1 = [
        SimpleNamespace(
            index=0,
            id="call_abc",
            function=SimpleNamespace(name="demo_tool", arguments='{"a":'),
        )
    ]
    tool_calls_2 = [
        SimpleNamespace(
            index=0,
            id=None,
            function=SimpleNamespace(name=None, arguments="1}"),
        )
    ]
    chunks = [
        _chunk(reasoning_content="think-1"),
        _chunk(reasoning_content="think-2"),
        _chunk(tool_calls=tool_calls_1),
        _chunk(tool_calls=tool_calls_2),
        _chunk(content="hello"),
    ]

    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_aiter(*chunks))
    client.close = AsyncMock()

    events = []
    async for ev in stream_chat(_settings(), [{"role": "user", "content": "hi"}], client=client):
        events.append(ev)

    assert [type(e) for e in events] == [
        ReasoningDelta,
        ReasoningDelta,
        ContentDelta,
        ToolCallComplete,
        TurnComplete,
    ]
    assert events[0].text == "think-1"
    assert events[1].text == "think-2"
    assert events[2].text == "hello"
    assert events[3].arguments == {"a": 1}
    turn: TurnComplete = events[4]
    assert turn.reasoning_content == "think-1think-2"
    assert turn.content == "hello"
    assert turn.tool_calls[0]["function"]["arguments"] == '{"a":1}'


@pytest.mark.asyncio
async def test_retries_once_on_500_before_any_yield():
    ok_chunks = [_chunk(content="ok")]

    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        side_effect=[_RetryableHTTPError(500), _aiter(*ok_chunks)]
    )
    client.close = AsyncMock()

    sleep_mock = AsyncMock()
    with patch.object(gw.asyncio, "sleep", sleep_mock):
        events = []
        async for ev in stream_chat(_settings(), [{"role": "user", "content": "x"}], client=client):
            events.append(ev)

    assert client.chat.completions.create.await_count == 2
    sleep_mock.assert_awaited_once_with(0.5)
    assert isinstance(events[-1], TurnComplete)
    assert events[-1].content == "ok"


@pytest.mark.asyncio
async def test_no_retry_after_partial_content_delta():
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=_broken_stream_gen())
    client.close = AsyncMock()

    with pytest.raises(GatewayError):
        collected = []
        async for ev in stream_chat(_settings(), [{"role": "user", "content": "x"}], client=client):
            collected.append(ev)

    client.chat.completions.create.assert_awaited_once()
    assert len(collected) == 1
    assert isinstance(collected[0], ContentDelta)