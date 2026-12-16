"""SQLite persistence for schedules, messages, and operation logs."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from typing import Any

_SCHEDULE_COLUMNS = frozenset(
    {
        "user_id",
        "title",
        "start_time",
        "end_time",
        "location",
        "participants",
        "flexibility",
        "is_deleted",
        "created_at",
        "updated_at",
    }
)
_UPDATE_ALLOWED = frozenset(
    {"title", "start_time", "end_time", "location", "participants", "flexibility"}
)


def _default_path() -> str:
    return os.environ.get("SQLITE_PATH", "data/app.db")


def _now_iso() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def connect(path: str | None = None) -> sqlite3.Connection:
    db_path = path if path is not None else _default_path()
    conn = sqlite3.connect(db_path, timeout=5)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(path: str | None = None) -> None:
    db_path = path if path is not None else _default_path()
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = connect(path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS schedules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL DEFAULT 'default',
                title TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT,
                location TEXT,
                participants TEXT,
                flexibility TEXT,
                is_deleted INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_schedules_start_time ON schedules(start_time);

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT,
                reasoning_content TEXT,
                tool_calls_json TEXT,
                tool_call_id TEXT,
                trace_json TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session_id_id ON messages(session_id, id);

            CREATE TABLE IF NOT EXISTS session_pins (
                session_id TEXT PRIMARY KEY,
                pinned_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS operation_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                operation TEXT NOT NULL,
                schedule_id INTEGER,
                before_state TEXT,
                after_state TEXT,
                group_id TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(operation_logs)").fetchall()
        }
        if columns and "group_id" not in columns:
            conn.execute("ALTER TABLE operation_logs ADD COLUMN group_id TEXT")
        conn.commit()
    finally:
        conn.close()


def _participants_to_json(participants: list | None) -> str:
    if participants is None:
        participants = []
    return json.dumps(participants, ensure_ascii=False)


def _parse_participants(raw: str | None) -> list:
    if raw is None or raw == "":
        return []
    return json.loads(raw)


def _schedule_row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["participants"] = _parse_participants(d.get("participants"))
    return d


def _json_state_to_db(state: dict | None) -> str | None:
    if state is None:
        return None
    return json.dumps(state, ensure_ascii=False)


def _parse_json_state(raw: str | None) -> dict | None:
    if raw is None or raw == "":
        return None
    return json.loads(raw)


def _operation_log_row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["before_state"] = _parse_json_state(d.get("before_state"))
    d["after_state"] = _parse_json_state(d.get("after_state"))
    return d


def insert_schedule(
    conn: sqlite3.Connection,
    *,
    title: str,
    start_time: str,
    end_time: str | None = None,
    location: str | None = None,
    participants: list | None = None,
    flexibility: str | None = None,
    user_id: str = "default",
) -> dict:
    now = _now_iso()
    participants_json = _participants_to_json(participants)
    cur = conn.execute(
        """
        INSERT INTO schedules (
            user_id, title, start_time, end_time, location, participants,
            flexibility, is_deleted, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
        """,
        (
            user_id,
            title,
            start_time,
            end_time,
            location,
            participants_json,
            flexibility,
            now,
            now,
        ),
    )
    schedule_id = cur.lastrowid
    row = conn.execute("SELECT * FROM schedules WHERE id = ?", (schedule_id,)).fetchone()
    assert row is not None
    return _schedule_row_to_dict(row)


def get_schedule(
    conn: sqlite3.Connection,
    schedule_id: int,
    *,
    include_deleted: bool = False,
) -> dict | None:
    row = conn.execute("SELECT * FROM schedules WHERE id = ?", (schedule_id,)).fetchone()
    if row is None:
        return None
    if not include_deleted and row["is_deleted"]:
        return None
    return _schedule_row_to_dict(row)


def list_schedules(
    conn: sqlite3.Connection,
    *,
    start: str | None = None,
    end: str | None = None,
    keyword: str | None = None,
    include_deleted: bool = False,
) -> list[dict]:
    conditions: list[str] = []
    params: list[Any] = []

    if not include_deleted:
        conditions.append("is_deleted = 0")
    if start is not None:
        conditions.append("start_time >= ?")
        params.append(start)
    if end is not None:
        conditions.append("start_time < ?")
        params.append(end)
    if keyword is not None:
        pattern = f"%{keyword.lower()}%"
        conditions.append(
            "(LOWER(title) LIKE ? OR LOWER(COALESCE(location, '')) LIKE ? "
            "OR LOWER(COALESCE(participants, '')) LIKE ?)"
        )
        params.extend([pattern, pattern, pattern])

    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"SELECT * FROM schedules {where} ORDER BY start_time ASC"
    rows = conn.execute(sql, params).fetchall()
    return [_schedule_row_to_dict(r) for r in rows]


def update_schedule(
    conn: sqlite3.Connection,
    schedule_id: int,
    updates: dict,
) -> dict:
    row = conn.execute("SELECT * FROM schedules WHERE id = ?", (schedule_id,)).fetchone()
    if row is None or row["is_deleted"]:
        raise LookupError(schedule_id)

    set_parts: list[str] = []
    params: list[Any] = []
    for key, value in updates.items():
        if key not in _UPDATE_ALLOWED:
            continue
        if key == "participants":
            value = _participants_to_json(value)
        set_parts.append(f"{key} = ?")
        params.append(value)

    if not set_parts:
        return _schedule_row_to_dict(row)

    set_parts.append("updated_at = ?")
    params.append(_now_iso())
    params.append(schedule_id)
    conn.execute(
        f"UPDATE schedules SET {', '.join(set_parts)} WHERE id = ?",
        params,
    )
    updated = conn.execute("SELECT * FROM schedules WHERE id = ?", (schedule_id,)).fetchone()
    assert updated is not None
    return _schedule_row_to_dict(updated)


def soft_delete(conn: sqlite3.Connection, schedule_id: int) -> dict:
    row = conn.execute("SELECT * FROM schedules WHERE id = ?", (schedule_id,)).fetchone()
    if row is None:
        raise LookupError(schedule_id)
    now = _now_iso()
    conn.execute(
        "UPDATE schedules SET is_deleted = 1, updated_at = ? WHERE id = ?",
        (now, schedule_id),
    )
    deleted = conn.execute("SELECT * FROM schedules WHERE id = ?", (schedule_id,)).fetchone()
    assert deleted is not None
    return _schedule_row_to_dict(deleted)


def insert_message(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    role: str,
    content: str | None = None,
    reasoning_content: str | None = None,
    tool_calls_json: str | None = None,
    tool_call_id: str | None = None,
    trace_json: str | None = None,
) -> dict:
    now = _now_iso()
    cur = conn.execute(
        """
        INSERT INTO messages (
            session_id, role, content, reasoning_content, tool_calls_json,
            tool_call_id, trace_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session_id,
            role,
            content,
            reasoning_content,
            tool_calls_json,
            tool_call_id,
            trace_json,
            now,
        ),
    )
    msg_id = cur.lastrowid
    row = conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
    assert row is not None
    return dict(row)


def _format_session_title(raw: str | None) -> str:
    if raw is None:
        return "新对话"
    text = " ".join(raw.strip().split())
    if not text:
        return "新对话"
    if len(text) > 24:
        return text[:24]
    return text


def ensure_single_pin(conn: sqlite3.Connection) -> None:
    """Keep one pinned session. If none is pinned, pin the most recently active one."""
    conn.execute(
        """
        DELETE FROM session_pins
        WHERE session_id NOT IN (SELECT DISTINCT session_id FROM messages)
        """
    )
    rows = conn.execute(
        "SELECT session_id FROM session_pins ORDER BY pinned_at DESC, session_id ASC"
    ).fetchall()
    if len(rows) > 1:
        keep = rows[0]["session_id"]
        conn.execute("DELETE FROM session_pins WHERE session_id != ?", (keep,))
        return
    if rows:
        return
    top = conn.execute(
        """
        SELECT session_id FROM messages
        GROUP BY session_id
        ORDER BY MAX(id) DESC
        LIMIT 1
        """
    ).fetchone()
    if top is None:
        return
    conn.execute(
        "INSERT INTO session_pins (session_id, pinned_at) VALUES (?, ?)",
        (top["session_id"], _now_iso()),
    )


def list_sessions(conn: sqlite3.Connection) -> list[dict]:
    ensure_single_pin(conn)
    rows = conn.execute(
        """
        SELECT m.session_id, MAX(m.id) AS max_id, MAX(m.created_at) AS updated_at,
               p.pinned_at
        FROM messages m
        LEFT JOIN session_pins p ON m.session_id = p.session_id
        GROUP BY m.session_id
        ORDER BY p.pinned_at DESC, max_id DESC
        """
    ).fetchall()
    sessions: list[dict] = []
    for row in rows:
        sid = row["session_id"]
        first_user = conn.execute(
            """
            SELECT content FROM messages
            WHERE session_id = ? AND role = 'user'
            ORDER BY id ASC
            LIMIT 1
            """,
            (sid,),
        ).fetchone()
        content = first_user["content"] if first_user is not None else None
        sessions.append(
            {
                "session_id": sid,
                "title": _format_session_title(content),
                "updated_at": row["updated_at"],
                "pinned": row["pinned_at"] is not None,
            }
        )
    return sessions


def set_session_pinned(conn: sqlite3.Connection, session_id: str, pinned: bool) -> None:
    if pinned:
        now = _now_iso()
        conn.execute("DELETE FROM session_pins")
        conn.execute(
            "INSERT INTO session_pins (session_id, pinned_at) VALUES (?, ?)",
            (session_id, now),
        )
        return
    conn.execute("DELETE FROM session_pins WHERE session_id = ?", (session_id,))
    ensure_single_pin(conn)


def delete_session(conn: sqlite3.Connection, session_id: str) -> None:
    conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    conn.execute("DELETE FROM session_pins WHERE session_id = ?", (session_id,))
    ensure_single_pin(conn)


def list_session_messages(conn: sqlite3.Connection, session_id: str) -> list[dict]:
    rows = conn.execute(
        """
        SELECT role, content FROM messages
        WHERE session_id = ?
        ORDER BY id ASC
        """,
        (session_id,),
    ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def list_messages(
    conn: sqlite3.Connection,
    session_id: str,
    *,
    limit: int = 10,
) -> list[dict]:
    rows = conn.execute(
        """
        SELECT * FROM (
            SELECT * FROM messages
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
        ) ORDER BY id ASC
        """,
        (session_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def insert_operation_log(
    conn: sqlite3.Connection,
    *,
    operation: str,
    schedule_id: int,
    before_state: dict | None,
    after_state: dict | None,
    group_id: str | None = None,
) -> dict:
    now = _now_iso()
    cur = conn.execute(
        """
        INSERT INTO operation_logs (
            operation, schedule_id, before_state, after_state, group_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            operation,
            schedule_id,
            _json_state_to_db(before_state),
            _json_state_to_db(after_state),
            group_id,
            now,
        ),
    )
    log_id = cur.lastrowid
    row = conn.execute("SELECT * FROM operation_logs WHERE id = ?", (log_id,)).fetchone()
    assert row is not None
    return _operation_log_row_to_dict(row)


def get_operation_log(conn: sqlite3.Connection, log_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM operation_logs WHERE id = ?", (log_id,)).fetchone()
    if row is None:
        return None
    return _operation_log_row_to_dict(row)


def latest_operation_log(conn: sqlite3.Connection) -> dict | None:
    row = conn.execute(
        "SELECT * FROM operation_logs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    if row is None:
        return None
    return _operation_log_row_to_dict(row)


def operation_logs_for_latest_group(conn: sqlite3.Connection) -> list[dict]:
    latest = latest_operation_log(conn)
    if latest is None:
        return []
    gid = latest.get("group_id")
    if not gid:
        return [latest]
    rows = conn.execute(
        "SELECT * FROM operation_logs WHERE group_id = ? ORDER BY id ASC",
        (gid,),
    ).fetchall()
    return [_operation_log_row_to_dict(r) for r in rows]


def restore_schedule_from_log(conn: sqlite3.Connection, log_id: int) -> dict:
    log = get_operation_log(conn, log_id)
    if log is None or log.get("before_state") is None:
        raise LookupError(log_id)

    before = log["before_state"]
    schedule_id = log["schedule_id"]
    if schedule_id is None:
        raise LookupError(log_id)

    existing = conn.execute("SELECT id FROM schedules WHERE id = ?", (schedule_id,)).fetchone()
    if existing is None:
        raise LookupError(schedule_id)

    set_parts: list[str] = []
    params: list[Any] = []
    for key in _SCHEDULE_COLUMNS:
        if key not in before:
            continue
        value = before[key]
        if key == "participants":
            if isinstance(value, list):
                value = _participants_to_json(value)
            elif isinstance(value, str):
                pass
            else:
                value = _participants_to_json(None)
        set_parts.append(f"{key} = ?")
        params.append(value)

    if not set_parts:
        raise LookupError(log_id)

    params.append(schedule_id)
    conn.execute(
        f"UPDATE schedules SET {', '.join(set_parts)} WHERE id = ?",
        params,
    )
    restored = conn.execute("SELECT * FROM schedules WHERE id = ?", (schedule_id,)).fetchone()
    assert restored is not None
    return _schedule_row_to_dict(restored)