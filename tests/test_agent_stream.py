"""Tests for backend.agent.run_turn streaming ReAct loop."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from unittest.mock import patch

import pytest

from backend import agent as agent_mod
from backend import db
from backend import tools as tools_mod
from backend.agent import run_turn
from backend.llm_gateway import (
    ContentDelta,
    GatewayError,
    ReasoningDelta,
    ToolCallComplete,
    TurnComplete,
)

_MEMORY_TEMPLATE = """# 用户习惯

## 默认时长

## 作息边界

## 联系人
"""

_ERROR_MESSAGE = "这一轮没有完成回复。已经执行的操作已保留，还没执行的写入没有落库。"


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "agent.db")


@pytest.fixture
def memory_path(tmp_path):
    path = tmp_path / "habits.md"
    path.write_text(_MEMORY_TEMPLATE, encoding="utf-8")
    return str(path)


async def _collect(gen):
    events = []
    async for ev in gen:
        events.append(ev)
    return events


@pytest.mark.asyncio
async def test_list_then_update_only_after_observation(db_path, memory_path):
    db.init_db(db_path)
    conn = db.connect(db_path)
    with conn:
        row = db.insert_schedule(
            conn,
            title="待改",
            start_time="2026-09-10T10:00:00",
        )
    sid = row["id"]
    conn.close()

    call_idx = 0
    update_started_before_list_obs = False
    title_at_list_obs: str | None = None

    async def complete(messages, tools):
        nonlocal call_idx
        if call_idx == 0:
            call_idx += 1
            yield ToolCallComplete(
                id="c_list", name="list_schedules", arguments={}
            )
            yield TurnComplete(
                content="我先查一下",
                reasoning_content=None,
                tool_calls=[
                    {
                        "id": "c_list",
                        "type": "function",
                        "function": {"name": "list_schedules", "arguments": "{}"},
                    }
                ],
            )
        elif call_idx == 1:
            call_idx += 1
            yield ToolCallComplete(
                id="c_upd",
                name="update_schedule",
                arguments={"schedule_id": sid, "updates": {"title": "已改"}},
            )
            yield TurnComplete(
                content="",
                reasoning_content=None,
                tool_calls=[
                    {
                        "id": "c_upd",
                        "type": "function",
                        "function": {
                            "name": "update_schedule",
                            "arguments": json.dumps(
                                {"schedule_id": sid, "updates": {"title": "已改"}},
                                ensure_ascii=False,
                            ),
                        },
                    }
                ],
            )
        else:
            call_idx += 1
            yield ContentDelta(text="好了。")
            yield TurnComplete(content="好了。", reasoning_content=None, tool_calls=[])

    events = []
    list_obs_seen = False

    original_execute = tools_mod.execute_tool

    def tracking_execute(name, arguments, *, db_path=None, memory_path=None):
        nonlocal update_started_before_list_obs
        if name == "update_schedule" and not list_obs_seen:
            update_started_before_list_obs = True
        return original_execute(
            name, arguments, db_path=db_path, memory_path=memory_path
        )

    with patch.object(agent_mod, "execute_tool", side_effect=tracking_execute):
        async for ev in run_turn(
            "帮我把那条改成已改",
            "2026-09-10T09:00:00",
            session_id="s1",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete,
        ):
            events.append(ev)
            if ev["type"] == "observation" and ev["name"] == "list_schedules":
                list_obs_seen = True
                c = db.connect(db_path)
                row_now = db.get_schedule(c, sid)
                c.close()
                title_at_list_obs = row_now["title"]

    assert not update_started_before_list_obs
    assert title_at_list_obs == "待改"

    list_obs_idx = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "observation" and e["name"] == "list_schedules"
    )
    upd_call_idx = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "tool_call" and e["name"] == "update_schedule"
    )
    assert list_obs_idx < upd_call_idx
    assert events[-1]["type"] == "done"
    conn = db.connect(db_path)
    assert db.get_schedule(conn, sid)["title"] == "已改"
    conn.close()


@pytest.mark.asyncio
async def test_text_delta_channels_and_order(db_path, memory_path):
    call_idx = 0

    async def complete(messages, tools):
        nonlocal call_idx
        if call_idx == 0:
            call_idx += 1
            yield ReasoningDelta(text="想-")
            yield ContentDelta(text="查一下")
            yield ToolCallComplete(id="t1", name="list_schedules", arguments={})
            yield TurnComplete(
                content="查一下",
                reasoning_content="想-",
                tool_calls=[
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "list_schedules", "arguments": "{}"},
                    }
                ],
            )
        else:
            call_idx += 1
            yield ContentDelta(text="结-")
            yield ContentDelta(text="束")
            yield TurnComplete(content="结-束", reasoning_content=None, tool_calls=[])

    deltas = []
    async for ev in run_turn(
        "看看日程",
        "2026-09-10T09:00:00",
        db_path=db_path,
        memory_path=memory_path,
        complete=complete,
    ):
        if ev["type"] == "text_delta":
            deltas.append((ev["channel"], ev["text"], ev["step"]))

    assert deltas[:3] == [
        ("thought", "想-", 1),
        ("thought", "查一下", 1),
        ("reply", "结-", 2),
    ]
    assert deltas[3] == ("reply", "束", 2)

    events = []
    call_idx = 0

    async def complete2(messages, tools):
        nonlocal call_idx
        if call_idx == 0:
            call_idx += 1
            yield ReasoningDelta(text="想-")
            yield ContentDelta(text="查一下")
            yield ToolCallComplete(id="t1", name="list_schedules", arguments={})
            yield TurnComplete(
                content="查一下",
                reasoning_content="想-",
                tool_calls=[
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "list_schedules", "arguments": "{}"},
                    }
                ],
            )
        else:
            call_idx += 1
            yield ContentDelta(text="结-")
            yield ContentDelta(text="束")
            yield TurnComplete(content="结-束", reasoning_content=None, tool_calls=[])

    async for ev in run_turn(
        "看看日程",
        "2026-09-11T09:00:00",
        session_id="s-order",
        db_path=db_path,
        memory_path=memory_path,
        complete=complete2,
    ):
        events.append(ev)

    done_ev = next(e for e in events if e["type"] == "done")
    assert done_ev["reply"] == "结-束"
    text_events = [e for e in events if e["type"] == "text_delta"]
    assert all(e["channel"] != "reply" for e in text_events if e["step"] == 1)


@pytest.mark.asyncio
async def test_max_steps_one_blocks_create(db_path, memory_path):
    call_idx = 0

    async def complete(messages, tools):
        nonlocal call_idx
        call_idx += 1
        yield ToolCallComplete(
            id="c1",
            name="create_schedule",
            arguments={
                "title": "不该出现",
                "start_time": "2026-09-12T10:00:00",
            },
        )
        yield TurnComplete(
            content="",
            reasoning_content=None,
            tool_calls=[
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "create_schedule",
                        "arguments": json.dumps(
                            {
                                "title": "不该出现",
                                "start_time": "2026-09-12T10:00:00",
                            },
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        )

    events = await _collect(
        run_turn(
            "加个会议",
            "2026-09-12T09:00:00",
            max_steps=1,
            db_path=db_path,
            memory_path=memory_path,
            complete=complete,
        )
    )

    assert not any(e["type"] == "tool_call" for e in events)
    assert not any(e["type"] == "done" for e in events)
    assert events[-1] == {"type": "error", "message": _ERROR_MESSAGE}

    conn = db.connect(db_path)
    assert len(db.list_schedules(conn)) == 0
    msgs = db.list_messages(conn, "default", limit=10)
    conn.close()
    assistant = next(m for m in msgs if m["role"] == "assistant")
    assert assistant["content"] == _ERROR_MESSAGE
    trace = json.loads(assistant["trace_json"])
    assert trace["tools"] == []


@pytest.mark.asyncio
async def test_max_steps_two_create_then_block_update(db_path, memory_path):
    call_idx = 0

    async def complete(messages, tools):
        nonlocal call_idx
        if call_idx == 0:
            call_idx += 1
            create_args = {
                "title": "会留下",
                "start_time": "2026-09-13T10:00:00",
                "end_time": "2026-09-13T11:00:00",
            }
            yield ToolCallComplete(
                id="c_list", name="list_schedules", arguments={}
            )
            yield ToolCallComplete(
                id="c1",
                name="create_schedule",
                arguments=create_args,
            )
            yield TurnComplete(
                content="",
                tool_calls=[
                    {
                        "id": "c_list",
                        "type": "function",
                        "function": {"name": "list_schedules", "arguments": "{}"},
                    },
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "create_schedule",
                            "arguments": json.dumps(create_args, ensure_ascii=False),
                        },
                    },
                ],
                reasoning_content=None,
            )
        else:
            call_idx += 1
            yield ToolCallComplete(
                id="c2",
                name="update_schedule",
                arguments={"schedule_id": 1, "updates": {"title": "不会写上"}},
            )
            yield TurnComplete(
                content="",
                tool_calls=[
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {
                            "name": "update_schedule",
                            "arguments": json.dumps(
                                {"schedule_id": 1, "updates": {"title": "不会写上"}},
                                ensure_ascii=False,
                            ),
                        },
                    }
                ],
                reasoning_content=None,
            )

    events = await _collect(
        run_turn(
            "开会",
            "2026-09-13T09:00:00",
            max_steps=2,
            db_path=db_path,
            memory_path=memory_path,
            complete=complete,
        )
    )

    assert events[-1]["type"] == "error"
    assert sum(1 for e in events if e["type"] == "tool_call" and e["name"] == "update_schedule") == 0
    conn = db.connect(db_path)
    rows = db.list_schedules(conn)
    assert len(rows) == 1
    assert rows[0]["title"] == "会留下"
    assistant = next(
        m for m in db.list_messages(conn, "default", limit=10) if m["role"] == "assistant"
    )
    trace = json.loads(assistant["trace_json"])
    assert [t["name"] for t in trace["tools"]] == [
        "list_schedules",
        "create_schedule",
    ]
    conn.close()


@pytest.mark.asyncio
async def test_gateway_error_after_create_keeps_row(db_path, memory_path):
    call_idx = 0

    async def complete(messages, tools):
        nonlocal call_idx
        if call_idx == 0:
            call_idx += 1
            create_args = {
                "title": "持久",
                "start_time": "2026-09-14T11:00:00",
                "end_time": "2026-09-14T12:00:00",
            }
            yield ToolCallComplete(
                id="c_list", name="list_schedules", arguments={}
            )
            yield ToolCallComplete(
                id="c1",
                name="create_schedule",
                arguments=create_args,
            )
            yield TurnComplete(
                content="",
                tool_calls=[
                    {
                        "id": "c_list",
                        "type": "function",
                        "function": {"name": "list_schedules", "arguments": "{}"},
                    },
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "create_schedule",
                            "arguments": json.dumps(create_args, ensure_ascii=False),
                        },
                    },
                ],
                reasoning_content=None,
            )
        raise GatewayError("broken")

    events = await _collect(
        run_turn(
            "创建",
            "2026-09-14T09:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete,
        )
    )

    assert events[-1]["type"] == "error"
    conn = db.connect(db_path)
    assert len(db.list_schedules(conn)) == 1
    assistant = next(
        m for m in db.list_messages(conn, "default", limit=10) if m["role"] == "assistant"
    )
    trace = json.loads(assistant["trace_json"])
    assert [t["name"] for t in trace["tools"]] == [
        "list_schedules",
        "create_schedule",
    ]
    conn.close()


@pytest.mark.asyncio
async def test_second_turn_includes_history_and_tool_records(db_path, memory_path):
    captured_messages: list = []

    async def complete_first(messages, tools):
        yield ContentDelta(text="已查到。")
        yield TurnComplete(content="已查到。", reasoning_content=None, tool_calls=[])

    await _collect(
        run_turn(
            "第一轮",
            "2026-09-15T08:00:00",
            session_id="sess-hist",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete_first,
        )
    )

    conn = db.connect(db_path)
    assistant_rows = [
        m for m in db.list_messages(conn, "sess-hist", limit=10) if m["role"] == "assistant"
    ]
    assert assistant_rows
    assistant_rows[-1]["trace_json"] = json.dumps(
        {
            "tools": [
                {
                    "name": "list_schedules",
                    "observation": json.dumps(
                        {"ok": True, "schedules": []}, ensure_ascii=False
                    ),
                }
            ]
        },
        ensure_ascii=False,
    )
    with conn:
        conn.execute(
            "UPDATE messages SET trace_json = ? WHERE id = ?",
            (assistant_rows[-1]["trace_json"], assistant_rows[-1]["id"]),
        )
    conn.close()

    async def complete_second(messages, tools):
        captured_messages.extend(messages)
        yield ContentDelta(text="第二轮回复")
        yield TurnComplete(content="第二轮回复", reasoning_content=None, tool_calls=[])

    await _collect(
        run_turn(
            "第二轮",
            "2026-09-16T09:00:00",
            session_id="sess-hist",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete_second,
        )
    )

    system = captured_messages[0]["content"]
    assert "list_schedules" in system
    assert '{"ok": true, "schedules": []}' in system or '"ok": true' in system

    roles_contents = [
        (m["role"], m.get("content"), m.get("reasoning_content"), m.get("tool_calls"))
        for m in captured_messages
    ]
    assert any(
        rc[0] == "assistant" and rc[1] == "已查到。" and rc[2] == "" and rc[3] is None
        for rc in roles_contents
    )
    assert captured_messages[-1] == {"role": "user", "content": "第二轮"}
    assert any(
        m["role"] == "system" and "2026-09-16T09:00:00" in m["content"]
        for m in captured_messages
    )


@pytest.mark.asyncio
async def test_cancelled_error_propagates_without_error_event(db_path, memory_path):
    async def complete(_messages, _tools):
        raise asyncio.CancelledError()
        yield  # pragma: no cover — makes this an async generator

    events = []
    with pytest.raises(asyncio.CancelledError):
        async for ev in run_turn(
            "取消",
            "2026-09-16T10:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete,
        ):
            events.append(ev)

    assert not any(e.get("type") == "error" for e in events)


@pytest.mark.asyncio
async def test_aclose_after_done_persists_reply_not_interruption(db_path, memory_path):
    async def complete(_messages, _tools):
        yield ContentDelta(text="最终答复")
        yield TurnComplete(content="最终答复", reasoning_content=None, tool_calls=[])

    gen = run_turn(
        "你好",
        "2026-09-17T09:00:00",
        db_path=db_path,
        memory_path=memory_path,
        complete=complete,
    )
    reply = ""
    try:
        async for ev in gen:
            if ev["type"] == "done":
                reply = ev["reply"]
                await gen.aclose()
                break
    finally:
        await gen.aclose()

    assert reply == "最终答复"
    conn = db.connect(db_path)
    assistant = next(
        m for m in db.list_messages(conn, "default", limit=10) if m["role"] == "assistant"
    )
    conn.close()
    assert assistant["content"] == "最终答复"
    assert assistant["content"] != _ERROR_MESSAGE