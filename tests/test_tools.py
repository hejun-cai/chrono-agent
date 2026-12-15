"""Tests for backend.tools."""

from __future__ import annotations

import pytest

from backend import db
from backend import tools

_MEMORY_TEMPLATE = """# 用户习惯

## 默认时长

## 作息边界

## 联系人
"""


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "tools.db")


@pytest.fixture
def memory_path(tmp_path):
    path = tmp_path / "habits.md"
    path.write_text(_MEMORY_TEMPLATE, encoding="utf-8")
    return str(path)


def _seed(conn, **kwargs):
    with conn:
        return db.insert_schedule(conn, **kwargs)


def test_list_inclusive_day_and_keyword(db_path):
    conn = db.connect(db_path)
    db.init_db(db_path)
    with conn:
        _seed(
            conn,
            title="Friday",
            start_time="2026-09-05T15:00:00",
            participants=["张三"],
        )
        _seed(conn, title="Midnight", start_time="2026-09-06T00:00:00")
    conn.close()

    inside = tools.list_schedules(
        start_date="2026-09-05",
        end_date="2026-09-05",
        db_path=db_path,
    )
    assert inside["ok"] is True
    assert len(inside["schedules"]) == 1
    assert inside["schedules"][0]["title"] == "Friday"

    by_participant = tools.list_schedules(keyword="张三", db_path=db_path)
    assert by_participant["ok"] is True
    assert len(by_participant["schedules"]) == 1


def test_create_list_and_operation_log(db_path):
    created = tools.create_schedule(
        title="新建会议",
        start_time="2026-09-08T10:00:00",
        db_path=db_path,
    )
    assert created["ok"] is True
    listed = tools.list_schedules(db_path=db_path)
    assert len(listed["schedules"]) == 1
    assert listed["schedules"][0]["title"] == "新建会议"

    conn = db.connect(db_path)
    log = db.latest_operation_log(conn)
    conn.close()
    assert log is not None
    assert log["operation"] == "create"
    assert log["before_state"] is None
    assert log["group_id"] is not None


def test_update_partial_fields_and_log(db_path):
    created = tools.create_schedule(
        title="原样",
        start_time="2026-09-09T09:00:00",
        location="A",
        flexibility="rigid",
        db_path=db_path,
    )
    sid = created["schedule"]["id"]
    updated = tools.update_schedule(
        sid,
        {"title": "新标题", "location": "B"},
        db_path=db_path,
    )
    assert updated["ok"] is True
    row = updated["schedule"]
    assert row["title"] == "新标题"
    assert row["location"] == "B"
    assert row["start_time"] == "2026-09-09T09:00:00"
    assert row["flexibility"] == "rigid"

    conn = db.connect(db_path)
    log = db.latest_operation_log(conn)
    conn.close()
    assert log["operation"] == "update"
    assert log["before_state"]["title"] == "原样"
    assert log["after_state"]["title"] == "新标题"


def test_update_deleted_schedule_does_not_write(db_path):
    created = tools.create_schedule(
        title="已删",
        start_time="2026-09-03T10:00:00",
        db_path=db_path,
    )
    sid = created["schedule"]["id"]
    assert tools.delete_schedule([sid], db_path=db_path)["ok"] is True

    result = tools.update_schedule(sid, {"title": "不该写上"}, db_path=db_path)
    assert result["ok"] is False

    conn = db.connect(db_path)
    row = db.get_schedule(conn, sid, include_deleted=True)
    log_count = conn.execute("SELECT COUNT(*) AS c FROM operation_logs").fetchone()["c"]
    latest = db.latest_operation_log(conn)
    conn.close()
    assert row["title"] == "已删"
    assert log_count == 2
    assert latest["operation"] == "delete"


def test_delete_batch_without_confirm_writes_nothing(db_path):
    conn = db.connect(db_path)
    db.init_db(db_path)
    with conn:
        a = _seed(conn, title="A", start_time="2026-09-01T08:00:00")
        b = _seed(conn, title="B", start_time="2026-09-01T09:00:00")
    conn.close()

    result = tools.delete_schedule(
        [a["id"], b["id"]],
        confirm_batch=False,
        db_path=db_path,
    )
    assert result["ok"] is False

    conn = db.connect(db_path)
    assert len(db.list_schedules(conn)) == 2
    assert conn.execute("SELECT COUNT(*) AS c FROM operation_logs").fetchone()["c"] == 0
    conn.close()


def test_delete_batch_undo_restores_both(db_path):
    conn = db.connect(db_path)
    db.init_db(db_path)
    with conn:
        a = _seed(conn, title="A", start_time="2026-09-01T08:00:00")
        b = _seed(conn, title="B", start_time="2026-09-01T09:00:00")
    conn.close()

    deleted = tools.delete_schedule(
        [a["id"], b["id"]],
        confirm_batch=True,
        db_path=db_path,
    )
    assert deleted["ok"] is True

    conn = db.connect(db_path)
    logs = conn.execute(
        "SELECT group_id FROM operation_logs ORDER BY id"
    ).fetchall()
    conn.close()
    assert len(logs) == 2
    assert logs[0]["group_id"] == logs[1]["group_id"]

    undone = tools.undo_last_operation(db_path=db_path)
    assert undone["ok"] is True
    rows = {r["id"]: r for r in undone["schedules"]}
    assert rows[a["id"]]["is_deleted"] == 0
    assert rows[b["id"]]["is_deleted"] == 0

    conn = db.connect(db_path)
    assert (
        conn.execute("SELECT COUNT(*) AS c FROM operation_logs").fetchone()["c"] == 0
    )
    conn.close()


def test_undo_create_hides_from_list(db_path):
    created = tools.create_schedule(
        title="临时",
        start_time="2026-09-02T12:00:00",
        db_path=db_path,
    )
    assert tools.undo_last_operation(db_path=db_path)["ok"] is True
    listed = tools.list_schedules(db_path=db_path)
    assert listed["schedules"] == []


def test_undo_empty_stack(db_path):
    db.init_db(db_path)
    second = tools.undo_last_operation(db_path=db_path)
    assert second["ok"] is False


def test_update_user_memory_sections(memory_path):
    first = tools.update_user_memory(
        "默认时长",
        "写周报默认 1 小时",
        path=memory_path,
    )
    assert first["ok"] is True
    assert "写周报默认 1 小时" in first["memory"]
    assert "1 小时" in first["memory"]

    second = tools.update_user_memory(
        "默认时长",
        "站会默认 15 分钟",
        path=memory_path,
    )
    assert second["ok"] is True
    assert "站会默认 15 分钟" in second["memory"]
    assert "写周报" not in second["memory"]

    cleared = tools.update_user_memory("默认时长", "", path=memory_path)
    assert cleared["ok"] is True
    assert "## 默认时长" in cleared["memory"]
    assert "站会" not in cleared["memory"]


def test_invalid_create_rejected(db_path):
    db.init_db(db_path)
    bad_time = tools.create_schedule(
        title="x",
        start_time="2026-99-01T00:00:00",
        db_path=db_path,
    )
    assert bad_time["ok"] is False

    bad_flex = tools.create_schedule(
        title="y",
        start_time="2026-09-01T10:00:00",
        flexibility="maybe",
        db_path=db_path,
    )
    assert bad_flex["ok"] is False

    conn = db.connect(db_path)
    assert len(db.list_schedules(conn)) == 0
    assert conn.execute("SELECT COUNT(*) AS c FROM operation_logs").fetchone()["c"] == 0
    conn.close()