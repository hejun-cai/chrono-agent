"""Tests for backend.app HTTP routes."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend import db
from backend.events import parse_sse
from backend.llm_gateway import (
    ContentDelta,
    GatewayError,
    GatewaySettings,
    ToolCallComplete,
    TurnComplete,
)
from backend.memory_store import read_memory

_ERROR_MESSAGE = "这一轮没有完成回复。已经执行的操作已保留，还没执行的写入没有落库。"


def _dummy_settings() -> GatewaySettings:
    return GatewaySettings(
        endpoint="http://test.local/v1/chat/completions",
        model="test-model",
        api_key="test-key",
        timeout=60.0,
        max_steps=6,
        fallback_model="",
        thinking="disabled",
        reasoning_effort="low",
    )


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = str(tmp_path / "app_test.db")
    monkeypatch.setenv("SQLITE_PATH", path)
    db.init_db(path)
    return path


@pytest.fixture
def client(db_path):
    from backend import app as app_module

    return TestClient(app_module.app)


@pytest.fixture
def gateway_patches():
    with (
        patch("backend.agent.llm_gateway.load_settings", return_value=_dummy_settings()),
        patch("backend.agent.llm_gateway.stream_chat") as stream_mock,
    ):
        yield stream_mock


def test_chat_missing_message(client, db_path):
    res = client.post(
        "/api/chat",
        json={"current_datetime": "2026-09-04T12:00:00"},
    )
    assert res.status_code == 400
    assert "message" in res.json()["message"]


def test_chat_missing_current_datetime(client, db_path):
    res = client.post(
        "/api/chat",
        json={"message": "明天下午有空吗？"},
    )
    assert res.status_code == 400
    assert "current_datetime" in res.json()["message"]


def test_chat_stream_reply_done(client, db_path, gateway_patches):
    async def stream_chat(settings, messages, tools=None, *, client=None):
        yield ContentDelta(text="你")
        yield ContentDelta(text="好")
        yield TurnComplete(content="你好", reasoning_content=None, tool_calls=[])

    gateway_patches.side_effect = stream_chat

    res = client.post(
        "/api/chat",
        json={
            "message": "你好",
            "current_datetime": "2026-09-04T12:00:00",
        },
    )
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(res.text)
    reply_deltas = [e for e in events if e["type"] == "text_delta" and e["channel"] == "reply"]
    assert [e["text"] for e in reply_deltas] == ["你", "好"]
    assert events[-1]["type"] == "done"
    assert events[-1]["reply"] == "你好"

    conn = db.connect(db_path)
    try:
        expected = db.list_schedules(conn)
    finally:
        conn.close()
    assert events[-1]["schedules"] == expected


def test_chat_second_post_includes_history(client, db_path, gateway_patches):
    first_reply = "第一轮助手回复"

    async def stream_first(settings, messages, tools=None, *, client=None):
        yield ContentDelta(text=first_reply)
        yield TurnComplete(content=first_reply, reasoning_content=None, tool_calls=[])

    gateway_patches.side_effect = stream_first

    res1 = client.post(
        "/api/chat",
        json={
            "message": "第一轮用户",
            "current_datetime": "2026-09-04T12:00:00",
        },
    )
    assert res1.status_code == 200
    assert parse_sse(res1.text)[-1]["reply"] == first_reply

    second_dt = "2026-09-05T08:30:00"
    captured_messages: list[dict] = []

    async def stream_second(settings, messages, tools=None, *, client=None):
        captured_messages.extend(messages)
        yield ContentDelta(text="第二轮")
        yield TurnComplete(content="第二轮", reasoning_content=None, tool_calls=[])

    gateway_patches.side_effect = stream_second

    res2 = client.post(
        "/api/chat",
        json={
            "message": "第二轮用户",
            "current_datetime": second_dt,
        },
    )
    assert res2.status_code == 200
    assert captured_messages, "second stream_chat call should receive messages"

    assistant_msgs = [m for m in captured_messages if m.get("role") == "assistant"]
    assert any(m.get("content") == first_reply for m in assistant_msgs)
    assert all(m.get("reasoning_content") == "" for m in assistant_msgs)
    assert all("tool_calls" not in m for m in assistant_msgs)
    assert any(
        m.get("role") == "system" and second_dt in m.get("content", "")
        for m in captured_messages
    )


def test_chat_gateway_error_keeps_seeded_schedule(client, db_path, gateway_patches):
    conn = db.connect(db_path)
    try:
        with conn:
            db.insert_schedule(
                conn,
                title="已存在",
                start_time="2026-09-05T09:00:00",
            )
    finally:
        conn.close()

    async def stream_chat(settings, messages, tools=None, *, client=None):
        raise GatewayError("upstream failed")
        yield  # pragma: no cover — async generator

    gateway_patches.side_effect = stream_chat

    res = client.post(
        "/api/chat",
        json={
            "message": "查日程",
            "current_datetime": "2026-09-04T12:00:00",
        },
    )
    assert res.status_code == 200
    events = parse_sse(res.text)
    assert events[-1]["type"] == "error"
    assert events[-1]["message"] == _ERROR_MESSAGE
    assert not any(e["type"] == "done" for e in events)

    listed = client.get("/api/schedules").json()["schedules"]
    assert len(listed) == 1
    assert listed[0]["title"] == "已存在"


def test_chat_create_then_gateway_error_keeps_create(client, db_path, gateway_patches):
    call_idx = 0
    create_args = {
        "title": "HTTP测试会议",
        "start_time": "2026-09-07T14:00:00",
        "end_time": "2026-09-07T15:00:00",
    }

    async def stream_chat(settings, messages, tools=None, *, client=None):
        nonlocal call_idx
        if call_idx == 0:
            call_idx += 1
            yield ToolCallComplete(id="tc0", name="list_schedules", arguments={})
            yield ToolCallComplete(id="tc1", name="create_schedule", arguments=create_args)
            yield TurnComplete(
                content="",
                reasoning_content=None,
                tool_calls=[
                    {
                        "id": "tc0",
                        "type": "function",
                        "function": {"name": "list_schedules", "arguments": "{}"},
                    },
                    {
                        "id": "tc1",
                        "type": "function",
                        "function": {
                            "name": "create_schedule",
                            "arguments": json.dumps(create_args, ensure_ascii=False),
                        },
                    },
                ],
            )
        raise GatewayError("second call failed")
        yield  # pragma: no cover

    gateway_patches.side_effect = stream_chat

    res = client.post(
        "/api/chat",
        json={
            "message": "加个会议",
            "current_datetime": "2026-09-07T10:00:00",
        },
    )
    assert res.status_code == 200
    events = parse_sse(res.text)

    create_calls = [e for e in events if e["type"] == "tool_call" and e["name"] == "create_schedule"]
    assert len(create_calls) == 1
    create_obs = [e for e in events if e["type"] == "observation" and e["name"] == "create_schedule"]
    assert len(create_obs) == 1
    assert not any(e["type"] == "tool_call" and e["name"] == "update_schedule" for e in events)
    assert not any(e["type"] == "done" for e in events)
    assert events[-1]["type"] == "error"

    listed = client.get("/api/schedules").json()["schedules"]
    assert len(listed) == 1
    assert listed[0]["title"] == create_args["title"]


def test_api_schedules(client, db_path):
    conn = db.connect(db_path)
    try:
        with conn:
            db.insert_schedule(
                conn,
                title="Stand-up",
                start_time="2026-09-05T09:00:00",
            )
    finally:
        conn.close()

    res = client.get("/api/schedules")
    assert res.status_code == 200
    body = res.json()
    assert len(body["schedules"]) == 1
    assert body["schedules"][0]["title"] == "Stand-up"


def test_api_memory(client, db_path):
    res = client.get("/api/memory")
    assert res.status_code == 200
    assert res.json()["memory"] == read_memory()


def test_api_last_operation_empty(client, db_path):
    res = client.get("/api/last-operation")
    assert res.status_code == 200
    assert res.json() == {"operation": None}


def test_api_last_operation_after_create(client, db_path):
    from backend.tools import create_schedule

    title = "周会准备"
    create_schedule(
        title=title,
        start_time="2026-09-07T10:00:00",
        db_path=db_path,
    )

    res = client.get("/api/last-operation")
    assert res.status_code == 200
    body = res.json()
    assert body["operation"]["kind"] == "create"
    assert body["operation"]["summary"] == f"添加了「{title}」"
    assert body["operation"]["created_at"]


def test_api_last_operation_after_undo_create(client, db_path):
    from backend.tools import create_schedule

    create_schedule(
        title="临时",
        start_time="2026-09-07T11:00:00",
        db_path=db_path,
    )
    assert client.post("/api/undo").status_code == 200

    res = client.get("/api/last-operation")
    assert res.status_code == 200
    assert res.json() == {"operation": None}


def test_api_last_operation_batch_delete(client, db_path):
    from backend.tools import delete_schedule

    conn = db.connect(db_path)
    try:
        with conn:
            a = db.insert_schedule(
                conn,
                title="A",
                start_time="2026-09-01T08:00:00",
            )
            b = db.insert_schedule(
                conn,
                title="B",
                start_time="2026-09-01T09:00:00",
            )
            id_a, id_b = a["id"], b["id"]
    finally:
        conn.close()

    deleted = delete_schedule(
        [id_a, id_b],
        confirm_batch=True,
        db_path=db_path,
    )
    assert deleted["ok"] is True

    res = client.get("/api/last-operation")
    assert res.status_code == 200
    op = res.json()["operation"]
    assert op["kind"] == "delete"
    assert op["summary"] == "删除了 2 条日程"


def test_api_undo_removes_last_schedule(client, db_path):
    try:
        from backend.tools import create_schedule
    except ImportError as exc:
        pytest.skip(f"backend.tools not available: {exc}")

    created = create_schedule(
        title="临时会议",
        start_time="2026-09-07T14:00:00",
        db_path=db_path,
    )
    assert created.get("ok"), created

    res = client.post("/api/undo")
    assert res.status_code == 200
    active_ids = {
        s["id"] for s in res.json()["schedules"] if not s.get("is_deleted")
    }
    assert created["schedule"]["id"] not in active_ids

    listed = client.get("/api/schedules").json()["schedules"]
    assert all(s["id"] != created["schedule"]["id"] for s in listed)


def test_api_undo_writes_synthetic_messages(client, db_path):
    from backend.tools import create_schedule

    create_schedule(
        title="临时会议",
        start_time="2026-09-07T14:00:00",
        db_path=db_path,
    )

    res = client.post("/api/undo")
    assert res.status_code == 200

    conn = db.connect(db_path)
    try:
        msgs = db.list_messages(conn, "default", limit=10)
    finally:
        conn.close()

    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"] == "撤销刚才的操作"
    assert msgs[0]["session_id"] == "default"
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["content"] == "已撤销最近一次操作，相关日程已恢复。"
    assert msgs[1]["reasoning_content"] == ""
    trace = json.loads(msgs[1]["trace_json"])
    assert len(trace["tools"]) == 1
    assert trace["tools"][0]["name"] == "undo_last_operation"
    obs = json.loads(trace["tools"][0]["observation"])
    assert obs.get("ok") is True


def test_api_undo_404_writes_no_messages(client, db_path):
    res = client.post("/api/undo")
    assert res.status_code == 404

    conn = db.connect(db_path)
    try:
        msgs = db.list_messages(conn, "default", limit=10)
    finally:
        conn.close()
    assert msgs == []


def test_api_undo_returns_full_visible_schedules(client, db_path):
    from backend.tools import create_schedule

    conn = db.connect(db_path)
    try:
        with conn:
            seeded = db.insert_schedule(
                conn,
                title="晨会",
                start_time="2026-09-05T09:00:00",
            )
            seeded_id = seeded["id"]
    finally:
        conn.close()

    created = create_schedule(
        title="临时会议",
        start_time="2026-09-07T14:00:00",
        db_path=db_path,
    )
    assert created.get("ok"), created
    created_id = created["schedule"]["id"]

    res = client.post("/api/undo")
    assert res.status_code == 200
    titles = {s["title"] for s in res.json()["schedules"]}
    ids = {s["id"] for s in res.json()["schedules"]}
    assert "晨会" in titles
    assert seeded_id in ids
    assert created_id not in ids


def test_chat_without_session_id_stores_on_default(client, db_path, gateway_patches):
    reply = "默认会话回复"

    async def stream_chat(settings, messages, tools=None, *, client=None):
        yield ContentDelta(text=reply)
        yield TurnComplete(content=reply, reasoning_content=None, tool_calls=[])

    gateway_patches.side_effect = stream_chat

    res = client.post(
        "/api/chat",
        json={
            "message": "你好默认",
            "current_datetime": "2026-09-04T12:00:00",
        },
    )
    assert res.status_code == 200
    assert parse_sse(res.text)[-1]["reply"] == reply

    conn = db.connect(db_path)
    try:
        default_msgs = db.list_messages(conn, "default", limit=10)
        other_msgs = db.list_messages(conn, "s-other", limit=10)
    finally:
        conn.close()
    assert len(default_msgs) == 2
    assert default_msgs[0]["content"] == "你好默认"
    assert other_msgs == []


def test_chat_with_session_id_isolated_history(client, db_path, gateway_patches):
    first_reply = "其它会话助手回复"
    user_text = "这是另一条会话的第一轮用户消息"

    async def stream_first(settings, messages, tools=None, *, client=None):
        yield ContentDelta(text=first_reply)
        yield TurnComplete(content=first_reply, reasoning_content=None, tool_calls=[])

    gateway_patches.side_effect = stream_first

    res1 = client.post(
        "/api/chat",
        json={
            "message": user_text,
            "current_datetime": "2026-09-04T12:00:00",
            "session_id": "s-other",
        },
    )
    assert res1.status_code == 200
    assert parse_sse(res1.text)[-1]["reply"] == first_reply

    captured_messages: list[dict] = []

    async def stream_second(settings, messages, tools=None, *, client=None):
        captured_messages.extend(messages)
        yield ContentDelta(text="续聊")
        yield TurnComplete(content="续聊", reasoning_content=None, tool_calls=[])

    gateway_patches.side_effect = stream_second

    res2 = client.post(
        "/api/chat",
        json={
            "message": "第二轮",
            "current_datetime": "2026-09-05T08:30:00",
            "session_id": "s-other",
        },
    )
    assert res2.status_code == 200
    assistant_msgs = [m for m in captured_messages if m.get("role") == "assistant"]
    assert any(m.get("content") == first_reply for m in assistant_msgs)

    conn = db.connect(db_path)
    try:
        default_msgs = db.list_messages(conn, "default", limit=10)
    finally:
        conn.close()
    assert default_msgs == []


def test_api_sessions_lists_other_session_with_title(client, db_path, gateway_patches):
    user_text = "周日团建讨论"

    async def stream_chat(settings, messages, tools=None, *, client=None):
        yield ContentDelta(text="好的")
        yield TurnComplete(content="好的", reasoning_content=None, tool_calls=[])

    gateway_patches.side_effect = stream_chat

    client.post(
        "/api/chat",
        json={
            "message": user_text,
            "current_datetime": "2026-09-04T12:00:00",
            "session_id": "s-other",
        },
    )

    res = client.get("/api/sessions")
    assert res.status_code == 200
    sessions = res.json()["sessions"]
    other = next(s for s in sessions if s["session_id"] == "s-other")
    assert other["title"] == user_text[:24]
    assert other["updated_at"]


def test_api_session_messages_returns_ordered_pair(client, db_path, gateway_patches):
    user_text = "查一下明天"
    reply = "明天有空"

    async def stream_chat(settings, messages, tools=None, *, client=None):
        yield ContentDelta(text=reply)
        yield TurnComplete(content=reply, reasoning_content=None, tool_calls=[])

    gateway_patches.side_effect = stream_chat

    client.post(
        "/api/chat",
        json={
            "message": user_text,
            "current_datetime": "2026-09-04T12:00:00",
            "session_id": "s-other",
        },
    )

    res = client.get("/api/sessions/s-other/messages")
    assert res.status_code == 200
    msgs = res.json()["messages"]
    assert [m["role"] for m in msgs if m["role"] in ("user", "assistant")] == [
        "user",
        "assistant",
    ]
    assert msgs[0]["content"] == user_text
    assert msgs[1]["content"] == reply


def test_api_undo_with_session_id_writes_other_not_default(client, db_path):
    from backend.tools import create_schedule

    create_schedule(
        title="临时会议",
        start_time="2026-09-07T14:00:00",
        db_path=db_path,
    )

    res = client.post("/api/undo", json={"session_id": "s-other"})
    assert res.status_code == 200

    conn = db.connect(db_path)
    try:
        default_msgs = db.list_messages(conn, "default", limit=10)
        other_msgs = db.list_messages(conn, "s-other", limit=10)
    finally:
        conn.close()

    assert default_msgs == []
    assert len(other_msgs) == 2
    assert other_msgs[0]["role"] == "user"
    assert other_msgs[0]["content"] == "撤销刚才的操作"
    assert other_msgs[1]["role"] == "assistant"
    assert other_msgs[1]["content"] == "已撤销最近一次操作，相关日程已恢复。"


def test_api_session_pin_and_delete(client, db_path):
    conn = db.connect(db_path)
    try:
        db.insert_message(
            conn,
            session_id="s-older",
            role="user",
            content="较旧会话",
        )
        db.insert_message(
            conn,
            session_id="s-newer",
            role="user",
            content="较新会话",
        )
        db.insert_schedule(
            conn,
            title="保留日程",
            start_time="2026-09-09T11:00:00",
        )
        conn.commit()
    finally:
        conn.close()

    res = client.post("/api/sessions/s-older/pin", json={"pinned": True})
    assert res.status_code == 200
    assert res.json() == {"ok": True, "pinned": True}

    res = client.get("/api/sessions")
    sessions = res.json()["sessions"]
    assert sessions[0]["session_id"] == "s-older"
    assert sessions[0]["pinned"] is True
    assert sessions[1]["pinned"] is False

    res = client.post("/api/sessions/s-older/pin", json={"pinned": False})
    assert res.status_code == 200
    sessions = client.get("/api/sessions").json()["sessions"]
    assert sessions[0]["session_id"] == "s-newer"
    assert sessions[0]["pinned"] is True
    assert sessions[1]["pinned"] is False

    res = client.delete("/api/sessions/s-older")
    assert res.status_code == 200
    assert res.json() == {"ok": True}

    session_ids = [s["session_id"] for s in client.get("/api/sessions").json()["sessions"]]
    assert "s-older" not in session_ids
    assert client.get("/api/sessions/s-older/messages").json()["messages"] == []
    assert "s-newer" in session_ids

    schedules = client.get("/api/schedules").json()["schedules"]
    assert any(s["title"] == "保留日程" for s in schedules)


def test_api_session_pin_validation(client):
    res = client.post("/api/sessions/s-any/pin", json={})
    assert res.status_code == 400
    res = client.post("/api/sessions/s-any/pin", json={"pinned": "yes"})
    assert res.status_code == 400