"""Tests for backend.app HTTP routes."""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from backend import db
from backend.events import parse_sse
from backend.memory_store import read_memory

DONE_SCHEDULE = {
    "id": 1,
    "user_id": "default",
    "title": "与老王开会",
    "start_time": "2026-09-06T10:00:00",
    "end_time": "2026-09-06T11:00:00",
    "location": "会议室A",
    "participants": ["老王"],
    "flexibility": "rigid",
    "is_deleted": 0,
    "created_at": "2026-09-04T09:00:00",
    "updated_at": "2026-09-04T09:00:00",
}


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


def test_chat_missing_message(client, db_path):
    from backend import app as app_module

    app_module.REPLAY_FRAME_DELAY = 0
    res = client.post(
        "/api/chat",
        json={"current_datetime": "2026-09-04T12:00:00"},
    )
    assert res.status_code == 400
    assert "message" in res.json()["message"]


def test_chat_missing_current_datetime(client, db_path):
    from backend import app as app_module

    app_module.REPLAY_FRAME_DELAY = 0
    res = client.post(
        "/api/chat",
        json={"message": "明天下午有空吗？"},
    )
    assert res.status_code == 400
    assert "current_datetime" in res.json()["message"]


def test_chat_replay_sse(client, db_path):
    from backend import app as app_module

    app_module.REPLAY_FRAME_DELAY = 0
    res = client.post(
        "/api/chat",
        json={
            "message": "明天下午有空吗？",
            "current_datetime": "2026-09-04T12:00:00",
        },
    )
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(res.text)
    assert len(events) == 7
    assert events[-1]["type"] == "done"
    assert events[-1]["schedules"] == [DONE_SCHEDULE]

    conn = db.connect(db_path)
    try:
        count = conn.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"]
    finally:
        conn.close()
    assert count == 0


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