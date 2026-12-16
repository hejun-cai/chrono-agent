"""Tests for backend.db."""

from __future__ import annotations

import pytest

from backend import db


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test.db")


@pytest.fixture
def conn(db_path):
    init_conn = db.connect(db_path)
    db.init_db(db_path)
    init_conn.close()
    connection = db.connect(db_path)
    yield connection
    connection.close()


def test_init_db_creates_three_tables(db_path):
    db.init_db(db_path)
    conn = db.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        names = {r["name"] for r in rows}
        assert names >= {"schedules", "messages", "operation_logs"}
    finally:
        conn.close()


def test_insert_list_and_soft_delete(conn):
    with conn:
        inserted = db.insert_schedule(
            conn,
            title="Team sync",
            start_time="2026-09-05T15:00:00",
            location="Room A",
            participants=["Alice", "Bob"],
        )
    assert inserted["title"] == "Team sync"
    assert inserted["participants"] == ["Alice", "Bob"]
    assert inserted["is_deleted"] == 0

    listed = db.list_schedules(conn)
    assert len(listed) == 1
    assert listed[0]["id"] == inserted["id"]

    with conn:
        db.soft_delete(conn, inserted["id"])

    assert db.list_schedules(conn) == []
    deleted_visible = db.list_schedules(conn, include_deleted=True)
    assert len(deleted_visible) == 1
    assert deleted_visible[0]["is_deleted"] == 1


def test_update_only_changes_given_fields(conn):
    with conn:
        row = db.insert_schedule(
            conn,
            title="Original",
            start_time="2026-09-10T09:00:00",
            end_time="2026-09-10T10:00:00",
            location="Office",
            flexibility="rigid",
        )
    schedule_id = row["id"]
    created_at = row["created_at"]

    with conn:
        updated = db.update_schedule(
            conn,
            schedule_id,
            {"title": "Renamed", "location": "Cafe"},
        )

    assert updated["title"] == "Renamed"
    assert updated["location"] == "Cafe"
    assert updated["start_time"] == "2026-09-10T09:00:00"
    assert updated["end_time"] == "2026-09-10T10:00:00"
    assert updated["flexibility"] == "rigid"
    assert updated["created_at"] == created_at
    assert updated["updated_at"] >= created_at


def test_restore_schedule_from_log_including_is_deleted(conn):
    with conn:
        before_row = db.insert_schedule(
            conn,
            title="Keep me",
            start_time="2026-09-12T14:00:00",
            location="Lab",
            participants=["Sam"],
            flexibility="flexible",
        )
    schedule_id = before_row["id"]
    before_snapshot = db.get_schedule(conn, schedule_id, include_deleted=True)

    with conn:
        log = db.insert_operation_log(
            conn,
            operation="update",
            schedule_id=schedule_id,
            before_state=before_snapshot,
            after_state={**before_snapshot, "title": "Changed"},
        )

    with conn:
        db.update_schedule(
            conn,
            schedule_id,
            {"title": "Changed", "location": "Elsewhere"},
        )
        db.soft_delete(conn, schedule_id)

    assert db.get_schedule(conn, schedule_id) is None

    with conn:
        restored = db.restore_schedule_from_log(conn, log["id"])

    assert restored["title"] == before_snapshot["title"]
    assert restored["location"] == before_snapshot["location"]
    assert restored["is_deleted"] == 0
    assert restored["participants"] == ["Sam"]
    assert db.list_schedules(conn)[0]["id"] == schedule_id


def test_list_messages_recent_ten_in_order(conn):
    session_a = "sess-a"
    session_b = "sess-b"
    with conn:
        for i in range(12):
            db.insert_message(
                conn,
                session_id=session_a,
                role="user",
                content=f"msg-{i}",
            )
        db.insert_message(
            conn,
            session_id=session_b,
            role="user",
            content="other-session",
        )
        db.insert_message(
            conn,
            session_id=session_a,
            role="assistant",
            content="answer",
            reasoning_content="think\nstep two",
        )

    messages = db.list_messages(conn, session_a, limit=10)
    assert len(messages) == 10
    contents = [m["content"] for m in messages]
    assert contents == [f"msg-{i}" for i in range(3, 12)] + ["answer"]
    assert messages[-1]["reasoning_content"] == "think\nstep two"
    assert all(m["session_id"] == session_a for m in messages)


def test_operation_log_roundtrip_and_latest(conn):
    with conn:
        s = db.insert_schedule(
            conn,
            title="Log test",
            start_time="2026-09-01T08:00:00",
        )
    before = {"title": "Log test", "is_deleted": 0}
    after = {"title": "Log test updated", "is_deleted": 0}
    with conn:
        log = db.insert_operation_log(
            conn,
            operation="update",
            schedule_id=s["id"],
            before_state=before,
            after_state=after,
        )
    fetched = db.get_operation_log(conn, log["id"])
    assert fetched is not None
    assert fetched["before_state"] == before
    assert fetched["after_state"] == after
    assert db.latest_operation_log(conn)["id"] == log["id"]


def test_list_schedules_time_and_keyword_filters(conn):
    with conn:
        db.insert_schedule(conn, title="Morning run", start_time="2026-09-05T07:00:00")
        db.insert_schedule(
            conn,
            title="Lunch",
            start_time="2026-09-05T12:00:00",
            location="Cafe",
            participants=["lee"],
        )
        db.insert_schedule(conn, title="Night", start_time="2026-09-06T22:00:00")

    window = db.list_schedules(
        conn,
        start="2026-09-05T00:00:00",
        end="2026-09-06T00:00:00",
    )
    assert len(window) == 2
    assert window[0]["title"] == "Morning run"

    by_kw = db.list_schedules(conn, keyword="CAFE")
    assert len(by_kw) == 1
    assert by_kw[0]["title"] == "Lunch"


def test_list_sessions_pin_sort_and_unpin(conn):
    session_old = "sess-old"
    session_new = "sess-new"
    with conn:
        db.insert_message(
            conn,
            session_id=session_old,
            role="user",
            content="older chat",
        )
        db.insert_message(
            conn,
            session_id=session_new,
            role="user",
            content="newer chat",
        )

    sessions = db.list_sessions(conn)
    assert len(sessions) == 2
    assert sessions[0]["session_id"] == session_new
    assert sessions[0]["pinned"] is True
    assert sessions[1]["session_id"] == session_old
    assert sessions[1]["pinned"] is False

    with conn:
        db.set_session_pinned(conn, session_old, True)
        db.set_session_pinned(conn, session_new, True)

    sessions = db.list_sessions(conn)
    assert sessions[0]["session_id"] == session_new
    assert sessions[0]["pinned"] is True
    assert sessions[1]["session_id"] == session_old
    assert sessions[1]["pinned"] is False
    pins = conn.execute("SELECT session_id FROM session_pins").fetchall()
    assert [row["session_id"] for row in pins] == [session_new]

    with conn:
        db.set_session_pinned(conn, session_new, False)

    sessions = db.list_sessions(conn)
    assert sessions[0]["session_id"] == session_new
    assert sessions[0]["pinned"] is True
    assert sessions[1]["pinned"] is False


def test_delete_pinned_session_pins_newest_remaining(conn):
    with conn:
        db.insert_message(conn, session_id="sess-old", role="user", content="old")
        db.insert_message(conn, session_id="sess-mid", role="user", content="mid")
        db.insert_message(conn, session_id="sess-new", role="user", content="new")
        db.set_session_pinned(conn, "sess-mid", True)

    with conn:
        db.delete_session(conn, "sess-mid")

    sessions = db.list_sessions(conn)
    assert [s["session_id"] for s in sessions] == ["sess-new", "sess-old"]
    assert sessions[0]["pinned"] is True
    assert sessions[1]["pinned"] is False


def test_list_sessions_collapses_extra_pins(conn):
    with conn:
        db.insert_message(conn, session_id="sess-a", role="user", content="a")
        db.insert_message(conn, session_id="sess-b", role="user", content="b")
        conn.execute(
            "INSERT INTO session_pins (session_id, pinned_at) VALUES (?, ?)",
            ("sess-a", "2026-09-01T00:00:00"),
        )
        conn.execute(
            "INSERT INTO session_pins (session_id, pinned_at) VALUES (?, ?)",
            ("sess-b", "2026-09-02T00:00:00"),
        )

    sessions = db.list_sessions(conn)
    pinned = [s["session_id"] for s in sessions if s["pinned"]]
    assert pinned == ["sess-b"]


def test_delete_session_removes_messages_and_pin_not_schedules(conn):
    session_del = "sess-del"
    session_keep = "sess-keep"
    with conn:
        db.insert_message(
            conn,
            session_id=session_del,
            role="user",
            content="delete me",
        )
        db.insert_message(
            conn,
            session_id=session_keep,
            role="user",
            content="keep me",
        )
        db.insert_schedule(
            conn,
            title="Survives",
            start_time="2026-09-08T10:00:00",
        )
        db.set_session_pinned(conn, session_del, True)

    with conn:
        db.delete_session(conn, session_del)

    assert db.list_session_messages(conn, session_del) == []
    assert len(db.list_session_messages(conn, session_keep)) == 1
    assert db.list_schedules(conn)[0]["title"] == "Survives"
    sessions = db.list_sessions(conn)
    assert [s["session_id"] for s in sessions] == [session_keep]
    assert sessions[0]["pinned"] is True
    row = conn.execute(
        "SELECT 1 FROM session_pins WHERE session_id = ?", (session_del,)
    ).fetchone()
    assert row is None