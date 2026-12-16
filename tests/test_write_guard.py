"""Tests for run_turn write guard (list / end_time / overlap)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from backend import db
from backend.agent import run_turn
from backend.llm_gateway import ContentDelta, ToolCallComplete, TurnComplete

_MEMORY_TEMPLATE = """# 用户习惯

## 默认时长

## 作息边界

## 联系人
"""

_PROMPT_PATH = Path(__file__).resolve().parent.parent / "backend" / "prompts" / "system.md"


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "guard.db")
    db.init_db(path)
    return path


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


def _obs_payload(events, name: str) -> dict:
    obs = next(
        e for e in events if e["type"] == "observation" and e["name"] == name
    )
    return json.loads(obs["content"])


@pytest.mark.asyncio
async def test_create_without_list_blocked_can_finish(db_path, memory_path):
    call_idx = 0

    async def complete(messages, tools):
        nonlocal call_idx
        if call_idx == 0:
            call_idx += 1
            yield ToolCallComplete(
                id="c1",
                name="create_schedule",
                arguments={
                    "title": "无列表",
                    "start_time": "2026-09-20T10:00:00",
                    "end_time": "2026-09-20T11:00:00",
                },
            )
            yield TurnComplete(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "create_schedule",
                            "arguments": json.dumps(
                                {
                                    "title": "无列表",
                                    "start_time": "2026-09-20T10:00:00",
                                    "end_time": "2026-09-20T11:00:00",
                                },
                                ensure_ascii=False,
                            ),
                        },
                    }
                ],
                reasoning_content=None,
            )
        else:
            call_idx += 1
            yield ContentDelta(text="好的。")
            yield TurnComplete(content="好的。", reasoning_content=None, tool_calls=[])

    events = await _collect(
        run_turn(
            "加个会",
            "2026-09-20T09:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete,
        )
    )

    payload = _obs_payload(events, "create_schedule")
    assert payload == {"ok": False, "error": "本轮尚未查询日程，未写入。"}
    assert not any(e["type"] == "error" for e in events)
    assert events[-1]["type"] == "done"

    conn = db.connect(db_path)
    assert len(db.list_schedules(conn)) == 0
    conn.close()


@pytest.mark.asyncio
async def test_create_without_list_precedes_end_time_check(db_path, memory_path):
    async def complete(messages, tools):
        yield ToolCallComplete(
            id="c1",
            name="create_schedule",
            arguments={
                "title": "无结束",
                "start_time": "2026-09-21T10:00:00",
            },
        )
        yield TurnComplete(
            content="",
            tool_calls=[
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "create_schedule",
                        "arguments": json.dumps(
                            {
                                "title": "无结束",
                                "start_time": "2026-09-21T10:00:00",
                            },
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
            reasoning_content=None,
        )

    events = await _collect(
        run_turn(
            "写周报",
            "2026-09-21T09:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete,
        )
    )

    payload = _obs_payload(events, "create_schedule")
    assert payload["error"] == "本轮尚未查询日程，未写入。"
    assert payload["error"] != "缺少结束时间，未写入。"


@pytest.mark.asyncio
async def test_list_then_create_without_end_time_blocked(db_path, memory_path):
    async def complete(messages, tools):
        yield ToolCallComplete(id="l1", name="list_schedules", arguments={})
        yield ToolCallComplete(
            id="c1",
            name="create_schedule",
            arguments={
                "title": "缺结束",
                "start_time": "2026-09-22T10:00:00",
            },
        )
        yield TurnComplete(
            content="",
            tool_calls=[
                {
                    "id": "l1",
                    "type": "function",
                    "function": {"name": "list_schedules", "arguments": "{}"},
                },
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "create_schedule",
                        "arguments": json.dumps(
                            {
                                "title": "缺结束",
                                "start_time": "2026-09-22T10:00:00",
                            },
                            ensure_ascii=False,
                        ),
                    },
                },
            ],
            reasoning_content=None,
        )

    events = await _collect(
        run_turn(
            "安排",
            "2026-09-22T09:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete,
        )
    )

    payload = _obs_payload(events, "create_schedule")
    assert payload == {"ok": False, "error": "缺少结束时间，未写入。"}
    conn = db.connect(db_path)
    assert len(db.list_schedules(conn)) == 0
    conn.close()


@pytest.mark.asyncio
async def test_overlap_create_blocked_with_conflicts(db_path, memory_path):
    conn = db.connect(db_path)
    with conn:
        existing = db.insert_schedule(
            conn,
            title="已有",
            start_time="2026-09-23T10:00:00",
            end_time="2026-09-23T11:00:00",
        )
    eid = existing["id"]
    conn.close()

    async def complete(messages, tools):
        yield ToolCallComplete(id="l1", name="list_schedules", arguments={})
        yield ToolCallComplete(
            id="c1",
            name="create_schedule",
            arguments={
                "title": "撞车",
                "start_time": "2026-09-23T10:30:00",
                "end_time": "2026-09-23T11:30:00",
            },
        )
        yield TurnComplete(
            content="",
            tool_calls=[
                {
                    "id": "l1",
                    "type": "function",
                    "function": {"name": "list_schedules", "arguments": "{}"},
                },
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "create_schedule",
                        "arguments": json.dumps(
                            {
                                "title": "撞车",
                                "start_time": "2026-09-23T10:30:00",
                                "end_time": "2026-09-23T11:30:00",
                            },
                            ensure_ascii=False,
                        ),
                    },
                },
            ],
            reasoning_content=None,
        )

    events = await _collect(
        run_turn(
            "再加一个",
            "2026-09-23T09:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete,
        )
    )

    payload = _obs_payload(events, "create_schedule")
    assert payload["error"] == "与已有日程重叠，未写入。"
    assert len(payload["conflicts"]) == 1
    c0 = payload["conflicts"][0]
    assert c0["id"] == eid
    assert c0["title"] == "已有"
    assert c0["start_time"] == "2026-09-23T10:00:00"
    assert c0["end_time"] == "2026-09-23T11:00:00"

    conn = db.connect(db_path)
    assert len(db.list_schedules(conn)) == 1
    conn.close()


@pytest.mark.asyncio
async def test_touching_endpoint_allowed(db_path, memory_path):
    conn = db.connect(db_path)
    with conn:
        db.insert_schedule(
            conn,
            title="前一段",
            start_time="2026-09-24T10:00:00",
            end_time="2026-09-24T11:00:00",
        )
    conn.close()

    async def complete(messages, tools):
        yield ToolCallComplete(id="l1", name="list_schedules", arguments={})
        yield ToolCallComplete(
            id="c1",
            name="create_schedule",
            arguments={
                "title": "接上",
                "start_time": "2026-09-24T11:00:00",
                "end_time": "2026-09-24T12:00:00",
            },
        )
        yield TurnComplete(
            content="",
            tool_calls=[
                {
                    "id": "l1",
                    "type": "function",
                    "function": {"name": "list_schedules", "arguments": "{}"},
                },
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "create_schedule",
                        "arguments": json.dumps(
                            {
                                "title": "接上",
                                "start_time": "2026-09-24T11:00:00",
                                "end_time": "2026-09-24T12:00:00",
                            },
                            ensure_ascii=False,
                        ),
                    },
                },
            ],
            reasoning_content=None,
        )

    events = await _collect(
        run_turn(
            "紧挨着加",
            "2026-09-24T09:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete,
        )
    )

    payload = _obs_payload(events, "create_schedule")
    assert payload.get("ok") is True
    conn = db.connect(db_path)
    assert len(db.list_schedules(conn)) == 2
    conn.close()


@pytest.mark.asyncio
async def test_point_schedule_overlap_rules(db_path, memory_path):
    conn = db.connect(db_path)
    with conn:
        db.insert_schedule(
            conn,
            title="十一点时刻",
            start_time="2026-09-25T11:00:00",
        )
    conn.close()

    async def complete_touching(messages, tools):
        yield ToolCallComplete(id="l1", name="list_schedules", arguments={})
        yield ToolCallComplete(
            id="c1",
            name="create_schedule",
            arguments={
                "title": "不撞点",
                "start_time": "2026-09-25T10:30:00",
                "end_time": "2026-09-25T11:00:00",
            },
        )
        yield TurnComplete(
            content="",
            tool_calls=[
                {
                    "id": "l1",
                    "type": "function",
                    "function": {"name": "list_schedules", "arguments": "{}"},
                },
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "create_schedule",
                        "arguments": json.dumps(
                            {
                                "title": "不撞点",
                                "start_time": "2026-09-25T10:30:00",
                                "end_time": "2026-09-25T11:00:00",
                            },
                            ensure_ascii=False,
                        ),
                    },
                },
            ],
            reasoning_content=None,
        )

    events = await _collect(
        run_turn(
            "加一段到十一点",
            "2026-09-25T09:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete_touching,
        )
    )
    assert _obs_payload(events, "create_schedule").get("ok") is True

    conn = db.connect(db_path)
    assert len(db.list_schedules(conn)) == 2
    conn.close()

    async def complete_overlap(messages, tools):
        yield ToolCallComplete(id="l2", name="list_schedules", arguments={})
        yield ToolCallComplete(
            id="c2",
            name="create_schedule",
            arguments={
                "title": "越过点",
                "start_time": "2026-09-25T10:30:00",
                "end_time": "2026-09-25T11:30:00",
            },
        )
        yield TurnComplete(
            content="",
            tool_calls=[
                {
                    "id": "l2",
                    "type": "function",
                    "function": {"name": "list_schedules", "arguments": "{}"},
                },
                {
                    "id": "c2",
                    "type": "function",
                    "function": {
                        "name": "create_schedule",
                        "arguments": json.dumps(
                            {
                                "title": "越过点",
                                "start_time": "2026-09-25T10:30:00",
                                "end_time": "2026-09-25T11:30:00",
                            },
                            ensure_ascii=False,
                        ),
                    },
                },
            ],
            reasoning_content=None,
        )

    events2 = await _collect(
        run_turn(
            "再加越过十一点",
            "2026-09-25T09:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete_overlap,
        )
    )
    assert _obs_payload(events2, "create_schedule")["error"] == "与已有日程重叠，未写入。"


@pytest.mark.asyncio
async def test_update_title_only_after_list(db_path, memory_path):
    conn = db.connect(db_path)
    with conn:
        row = db.insert_schedule(
            conn,
            title="原标题",
            start_time="2026-09-26T10:00:00",
            end_time="2026-09-26T11:00:00",
        )
        db.insert_schedule(
            conn,
            title="占位",
            start_time="2026-09-26T10:30:00",
            end_time="2026-09-26T11:30:00",
        )
    sid = row["id"]
    conn.close()

    async def complete(messages, tools):
        yield ToolCallComplete(id="l1", name="list_schedules", arguments={})
        yield ToolCallComplete(
            id="u1",
            name="update_schedule",
            arguments={"schedule_id": sid, "updates": {"title": "新标题"}},
        )
        yield TurnComplete(
            content="",
            tool_calls=[
                {
                    "id": "l1",
                    "type": "function",
                    "function": {"name": "list_schedules", "arguments": "{}"},
                },
                {
                    "id": "u1",
                    "type": "function",
                    "function": {
                        "name": "update_schedule",
                        "arguments": json.dumps(
                            {"schedule_id": sid, "updates": {"title": "新标题"}},
                            ensure_ascii=False,
                        ),
                    },
                },
            ],
            reasoning_content=None,
        )

    events = await _collect(
        run_turn(
            "改标题",
            "2026-09-26T09:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete,
        )
    )

    assert _obs_payload(events, "update_schedule").get("ok") is True
    conn = db.connect(db_path)
    assert db.get_schedule(conn, sid)["title"] == "新标题"
    conn.close()


@pytest.mark.asyncio
async def test_update_move_into_overlap_blocked(db_path, memory_path):
    conn = db.connect(db_path)
    with conn:
        a = db.insert_schedule(
            conn,
            title="A",
            start_time="2026-09-27T10:00:00",
            end_time="2026-09-27T11:00:00",
        )
        db.insert_schedule(
            conn,
            title="B",
            start_time="2026-09-27T14:00:00",
            end_time="2026-09-27T15:00:00",
        )
    aid = a["id"]
    conn.close()

    async def complete(messages, tools):
        yield ToolCallComplete(id="l1", name="list_schedules", arguments={})
        yield ToolCallComplete(
            id="u1",
            name="update_schedule",
            arguments={
                "schedule_id": aid,
                "updates": {
                    "start_time": "2026-09-27T14:00:00",
                    "end_time": "2026-09-27T15:00:00",
                },
            },
        )
        yield TurnComplete(
            content="",
            tool_calls=[
                {
                    "id": "l1",
                    "type": "function",
                    "function": {"name": "list_schedules", "arguments": "{}"},
                },
                {
                    "id": "u1",
                    "type": "function",
                    "function": {
                        "name": "update_schedule",
                        "arguments": json.dumps(
                            {
                                "schedule_id": aid,
                                "updates": {
                                    "start_time": "2026-09-27T14:00:00",
                                    "end_time": "2026-09-27T15:00:00",
                                },
                            },
                            ensure_ascii=False,
                        ),
                    },
                },
            ],
            reasoning_content=None,
        )

    events = await _collect(
        run_turn(
            "挪时间",
            "2026-09-27T09:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete,
        )
    )

    assert _obs_payload(events, "update_schedule")["error"] == "与已有日程重叠，未写入。"
    conn = db.connect(db_path)
    row = db.get_schedule(conn, aid)
    assert row["start_time"] == "2026-09-27T10:00:00"
    assert row["end_time"] == "2026-09-27T11:00:00"
    conn.close()


@pytest.mark.asyncio
async def test_delete_requires_list(db_path, memory_path):
    conn = db.connect(db_path)
    with conn:
        row = db.insert_schedule(
            conn,
            title="待删",
            start_time="2026-09-28T10:00:00",
        )
    sid = row["id"]
    conn.close()

    async def complete_block(messages, tools):
        yield ToolCallComplete(
            id="d1",
            name="delete_schedule",
            arguments={"schedule_ids": [sid]},
        )
        yield TurnComplete(
            content="",
            tool_calls=[
                {
                    "id": "d1",
                    "type": "function",
                    "function": {
                        "name": "delete_schedule",
                        "arguments": json.dumps(
                            {"schedule_ids": [sid]}, ensure_ascii=False
                        ),
                    },
                }
            ],
            reasoning_content=None,
        )

    events = await _collect(
        run_turn(
            "删掉",
            "2026-09-28T09:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete_block,
        )
    )
    assert _obs_payload(events, "delete_schedule")["error"] == "本轮尚未查询日程，未写入。"
    conn = db.connect(db_path)
    assert db.get_schedule(conn, sid) is not None
    conn.close()

    async def complete_ok(messages, tools):
        yield ToolCallComplete(id="l1", name="list_schedules", arguments={})
        yield ToolCallComplete(
            id="d2",
            name="delete_schedule",
            arguments={"schedule_ids": [sid]},
        )
        yield TurnComplete(
            content="",
            tool_calls=[
                {
                    "id": "l1",
                    "type": "function",
                    "function": {"name": "list_schedules", "arguments": "{}"},
                },
                {
                    "id": "d2",
                    "type": "function",
                    "function": {
                        "name": "delete_schedule",
                        "arguments": json.dumps(
                            {"schedule_ids": [sid]}, ensure_ascii=False
                        ),
                    },
                },
            ],
            reasoning_content=None,
        )

    events2 = await _collect(
        run_turn(
            "再删",
            "2026-09-28T09:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete_ok,
        )
    )
    assert _obs_payload(events2, "delete_schedule").get("ok") is True
    conn = db.connect(db_path)
    assert db.get_schedule(conn, sid) is None
    conn.close()


@pytest.mark.asyncio
async def test_undo_and_memory_skip_list_guard(db_path, memory_path):
    conn = db.connect(db_path)
    with conn:
        db.insert_schedule(
            conn,
            title="可撤销",
            start_time="2026-09-29T10:00:00",
            end_time="2026-09-29T11:00:00",
        )
    conn.close()

    from backend import tools as tools_mod

    created = tools_mod.create_schedule(
        title="第二条",
        start_time="2026-09-29T14:00:00",
        end_time="2026-09-29T15:00:00",
        db_path=db_path,
    )
    assert created["ok"]

    async def complete_undo(messages, tools):
        yield ToolCallComplete(id="u1", name="undo_last_operation", arguments={})
        yield TurnComplete(
            content="",
            tool_calls=[
                {
                    "id": "u1",
                    "type": "function",
                    "function": {
                        "name": "undo_last_operation",
                        "arguments": "{}",
                    },
                }
            ],
            reasoning_content=None,
        )

    events = await _collect(
        run_turn(
            "撤销",
            "2026-09-29T09:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete_undo,
        )
    )
    assert _obs_payload(events, "undo_last_operation").get("ok") is True

    async def complete_mem(messages, tools):
        yield ToolCallComplete(
            id="m1",
            name="update_user_memory",
            arguments={"heading": "默认时长", "body": "会议默认 60 分钟"},
        )
        yield TurnComplete(
            content="",
            tool_calls=[
                {
                    "id": "m1",
                    "type": "function",
                    "function": {
                        "name": "update_user_memory",
                        "arguments": json.dumps(
                            {"heading": "默认时长", "body": "会议默认 60 分钟"},
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
            reasoning_content=None,
        )

    events2 = await _collect(
        run_turn(
            "记住习惯",
            "2026-09-29T09:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete_mem,
        )
    )
    assert _obs_payload(events2, "update_user_memory").get("ok") is True
    assert "会议默认 60 分钟" in Path(memory_path).read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_same_turn_create_a_then_blocked_b(db_path, memory_path):
    call_idx = 0

    async def complete(messages, tools):
        nonlocal call_idx
        if call_idx == 0:
            call_idx += 1
            a_args = {
                "title": "A",
                "start_time": "2026-09-30T10:00:00",
                "end_time": "2026-09-30T11:00:00",
            }
            b_args = {
                "title": "B",
                "start_time": "2026-09-30T10:30:00",
                "end_time": "2026-09-30T11:30:00",
            }
            yield ToolCallComplete(id="l1", name="list_schedules", arguments={})
            yield ToolCallComplete(id="cA", name="create_schedule", arguments=a_args)
            yield ToolCallComplete(id="cB", name="create_schedule", arguments=b_args)
            yield TurnComplete(
                content="",
                tool_calls=[
                    {
                        "id": "l1",
                        "type": "function",
                        "function": {"name": "list_schedules", "arguments": "{}"},
                    },
                    {
                        "id": "cA",
                        "type": "function",
                        "function": {
                            "name": "create_schedule",
                            "arguments": json.dumps(a_args, ensure_ascii=False),
                        },
                    },
                    {
                        "id": "cB",
                        "type": "function",
                        "function": {
                            "name": "create_schedule",
                            "arguments": json.dumps(b_args, ensure_ascii=False),
                        },
                    },
                ],
                reasoning_content=None,
            )
        else:
            call_idx += 1
            yield ContentDelta(text="说明冲突")
            yield TurnComplete(
                content="说明冲突", reasoning_content=None, tool_calls=[]
            )

    events = await _collect(
        run_turn(
            "连续加两条",
            "2026-09-30T09:00:00",
            db_path=db_path,
            memory_path=memory_path,
            complete=complete,
        )
    )

    create_obs = [
        json.loads(e["content"])
        for e in events
        if e["type"] == "observation" and e["name"] == "create_schedule"
    ]
    assert len(create_obs) == 2
    assert create_obs[0].get("ok") is True
    assert create_obs[1]["error"] == "与已有日程重叠，未写入。"
    assert not any(e["type"] == "error" for e in events)
    assert events[-1]["type"] == "done"

    conn = db.connect(db_path)
    titles = [r["title"] for r in db.list_schedules(conn)]
    conn.close()
    assert titles == ["A"]


def test_system_prompt_contains_guard_phrases():
    text = _PROMPT_PATH.read_text(encoding="utf-8")
    assert "重叠无法保存" in text
    assert "要改时间就先挪开旧日程，再添加新日程" in text
    assert "记忆里没有这类事的默认时长时，不要编造结束时间" in text