"""Agent-facing schedule and memory tools with OpenAI function schemas."""

from __future__ import annotations

import json
import re
import secrets
from datetime import date, datetime, timedelta
from typing import Any, Callable

from backend import db
from backend import memory_store

_DATETIME_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")
_FLEXIBILITY_VALUES = frozenset({None, "rigid", "flexible"})
_UPDATE_KEYS = frozenset(
    {"title", "start_time", "end_time", "location", "participants", "flexibility"}
)


def _parse_iso_datetime(value: str) -> datetime | None:
    if not _DATETIME_PATTERN.match(value):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _parse_calendar_day(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _fail(error: str) -> dict:
    return {"ok": False, "error": error}


def _operation_log_dict(row: Any) -> dict:
    d = dict(row)
    for key in ("before_state", "after_state"):
        raw = d.get(key)
        if raw is None or raw == "":
            d[key] = None
        else:
            d[key] = json.loads(raw)
    return d


def _run_db(db_path: str | None, work: Callable[[Any], dict]) -> dict:
    conn = db.connect(db_path)
    try:
        db.init_db(db_path)
        result = work(conn)
        if result.get("ok"):
            conn.commit()
        else:
            conn.rollback()
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _validate_participants(participants: Any) -> list[str] | None:
    if participants is None:
        return None
    if not isinstance(participants, list) or not all(
        isinstance(p, str) for p in participants
    ):
        return None
    return participants


def _validate_flexibility(flexibility: Any) -> str | None | bool:
    if flexibility not in _FLEXIBILITY_VALUES:
        return False
    return flexibility


def _validate_create_fields(
    *,
    title: Any,
    start_time: Any,
    end_time: Any = None,
    location: Any = None,
    participants: Any = None,
    flexibility: Any = None,
) -> dict | tuple[str, Any, Any, Any, list | None, Any]:
    if not isinstance(title, str) or not title.strip():
        return _fail("标题不能为空")
    start_dt = _parse_iso_datetime(start_time) if isinstance(start_time, str) else None
    if start_dt is None:
        return _fail("开始时间格式无效")
    end_val: str | None = None
    if end_time is not None:
        if not isinstance(end_time, str):
            return _fail("结束时间格式无效")
        end_dt = _parse_iso_datetime(end_time)
        if end_dt is None:
            return _fail("结束时间格式无效")
        if end_dt < start_dt:
            return _fail("结束时间不能早于开始时间")
        end_val = end_time
    if location is not None and not isinstance(location, str):
        return _fail("地点格式无效")
    parts = _validate_participants(participants)
    if participants is not None and parts is None:
        return _fail("参与者格式无效")
    flex = _validate_flexibility(flexibility)
    if flex is False:
        return _fail("灵活度取值无效")
    return (title.strip(), start_time, end_val, location, parts, flex)


def list_schedules(
    start_date: str | None = None,
    end_date: str | None = None,
    keyword: str | None = None,
    include_deleted: bool = False,
    *,
    db_path: str | None = None,
) -> dict:
    start_bound: str | None = None
    end_bound: str | None = None
    if start_date is not None and start_date != "":
        day = _parse_calendar_day(start_date)
        if day is None:
            return _fail("开始日期格式无效")
        start_bound = f"{day.isoformat()}T00:00:00"
    if end_date is not None and end_date != "":
        day = _parse_calendar_day(end_date)
        if day is None:
            return _fail("结束日期格式无效")
        end_bound = f"{(day + timedelta(days=1)).isoformat()}T00:00:00"
    kw: str | None = None
    if keyword is not None and keyword != "":
        kw = keyword

    def work(conn):
        rows = db.list_schedules(
            conn,
            start=start_bound,
            end=end_bound,
            keyword=kw,
            include_deleted=include_deleted,
        )
        return {"ok": True, "schedules": rows}

    return _run_db(db_path, work)


def create_schedule(
    title: str,
    start_time: str,
    end_time: str | None = None,
    location: str | None = None,
    participants: list[str] | None = None,
    flexibility: str | None = None,
    *,
    db_path: str | None = None,
) -> dict:
    validated = _validate_create_fields(
        title=title,
        start_time=start_time,
        end_time=end_time,
        location=location,
        participants=participants,
        flexibility=flexibility,
    )
    if isinstance(validated, dict):
        return validated
    title_v, start_v, end_v, loc_v, parts_v, flex_v = validated

    def work(conn):
        row = db.insert_schedule(
            conn,
            title=title_v,
            start_time=start_v,
            end_time=end_v,
            location=loc_v,
            participants=parts_v,
            flexibility=flex_v,
        )
        group_id = secrets.token_hex(8)
        db.insert_operation_log(
            conn,
            operation="create",
            schedule_id=row["id"],
            before_state=None,
            after_state=row,
            group_id=group_id,
        )
        return {"ok": True, "schedule": row}

    return _run_db(db_path, work)


def update_schedule(
    schedule_id: int,
    updates: dict,
    *,
    db_path: str | None = None,
) -> dict:
    if not isinstance(schedule_id, int):
        return _fail("日程 ID 无效")
    if not isinstance(updates, dict):
        return _fail("更新内容无效")
    allowed_present = {k for k in updates if k in _UPDATE_KEYS}
    if not allowed_present:
        return _fail("没有可更新的字段")

    patch: dict[str, Any] = {}
    for key in allowed_present:
        value = updates[key]
        if key == "title":
            if not isinstance(value, str) or not value.strip():
                return _fail("标题不能为空")
            patch[key] = value.strip()
        elif key in ("start_time", "end_time"):
            if not isinstance(value, str):
                return _fail("时间格式无效")
            if _parse_iso_datetime(value) is None:
                return _fail("时间格式无效")
            patch[key] = value
        elif key == "location":
            if value is not None and not isinstance(value, str):
                return _fail("地点格式无效")
            patch[key] = value
        elif key == "participants":
            parts = _validate_participants(value)
            if parts is None:
                return _fail("参与者格式无效")
            patch[key] = parts
        elif key == "flexibility":
            flex = _validate_flexibility(value)
            if flex is False:
                return _fail("灵活度取值无效")
            patch[key] = flex

    if "start_time" in patch and "end_time" in patch:
        if _parse_iso_datetime(patch["end_time"]) < _parse_iso_datetime(
            patch["start_time"]
        ):
            return _fail("结束时间不能早于开始时间")
    elif "start_time" in patch or "end_time" in patch:
        pass

    def work(conn):
        before = db.get_schedule(conn, schedule_id, include_deleted=True)
        if before is None or before["is_deleted"]:
            return _fail("日程不存在或已删除")
        start_ref = patch.get("start_time", before["start_time"])
        end_ref = patch.get("end_time", before["end_time"])
        if end_ref is not None:
            if _parse_iso_datetime(end_ref) < _parse_iso_datetime(start_ref):
                return _fail("结束时间不能早于开始时间")

        after = db.update_schedule(conn, schedule_id, patch)
        group_id = secrets.token_hex(8)
        db.insert_operation_log(
            conn,
            operation="update",
            schedule_id=schedule_id,
            before_state=before,
            after_state=after,
            group_id=group_id,
        )
        return {"ok": True, "schedule": after}

    return _run_db(db_path, work)


def delete_schedule(
    schedule_ids: list[int],
    confirm_batch: bool = False,
    *,
    db_path: str | None = None,
) -> dict:
    if not isinstance(schedule_ids, list) or len(schedule_ids) == 0:
        return _fail("未指定要删除的日程")
    if not all(isinstance(i, int) for i in schedule_ids):
        return _fail("日程 ID 无效")
    if len(schedule_ids) > 1 and not confirm_batch:
        return _fail("批量删除需要确认")

    def work(conn):
        before_rows: list[dict] = []
        for sid in schedule_ids:
            row = db.get_schedule(conn, sid, include_deleted=True)
            if row is None or row["is_deleted"]:
                return _fail("部分日程不存在或已删除")
            before_rows.append(row)

        group_id = secrets.token_hex(8)
        deleted: list[dict] = []
        for before in before_rows:
            sid = before["id"]
            after = db.soft_delete(conn, sid)
            db.insert_operation_log(
                conn,
                operation="delete",
                schedule_id=sid,
                before_state=before,
                after_state=after,
                group_id=group_id,
            )
            deleted.append(after)
        return {"ok": True, "schedules": deleted}

    return _run_db(db_path, work)


def _logs_for_target(conn, operation_id: str | None) -> list[dict]:
    if operation_id is not None:
        rows = conn.execute(
            "SELECT * FROM operation_logs WHERE group_id = ? ORDER BY id ASC",
            (operation_id,),
        ).fetchall()
        return [_operation_log_dict(r) for r in rows]
    latest = db.latest_operation_log(conn)
    if latest is None:
        return []
    gid = latest.get("group_id")
    if gid:
        rows = conn.execute(
            "SELECT * FROM operation_logs WHERE group_id = ? ORDER BY id ASC",
            (gid,),
        ).fetchall()
        return [_operation_log_dict(r) for r in rows]
    return [latest]


def undo_last_operation(operation_id: str | None = None, *, db_path: str | None = None) -> dict:
    def work(conn):
        logs = _logs_for_target(conn, operation_id)
        if not logs:
            return _fail("没有可撤销的操作")

        restored: list[dict] = []
        for log in sorted(logs, key=lambda x: x["id"], reverse=True):
            if log.get("before_state") is None:
                sid = log["schedule_id"]
                if sid is None:
                    return _fail("没有可撤销的操作")
                try:
                    row = db.soft_delete(conn, sid)
                except LookupError:
                    return _fail("没有可撤销的操作")
                restored.append(row)
            else:
                try:
                    row = db.restore_schedule_from_log(conn, log["id"])
                except LookupError:
                    return _fail("没有可撤销的操作")
                restored.append(row)

        ids = [log["id"] for log in logs]
        placeholders = ",".join("?" * len(ids))
        conn.execute(
            f"DELETE FROM operation_logs WHERE id IN ({placeholders})",
            ids,
        )
        out: list[dict] = []
        seen: set[int] = set()
        for row in restored:
            sid = row["id"]
            if sid in seen:
                continue
            seen.add(sid)
            full = db.get_schedule(conn, sid, include_deleted=True)
            if full is not None:
                out.append(full)
        return {"ok": True, "schedules": out}

    return _run_db(db_path, work)


def update_user_memory(heading: str, body: str, *, path: str | None = None) -> dict:
    mem_path = memory_store.DEFAULT_PATH if path is None else path
    try:
        memory_store.update_section(mem_path, heading, body)
        text = memory_store.read_memory(mem_path)
    except (ValueError, OSError):
        return _fail("更新用户记忆失败")
    return {"ok": True, "heading": heading, "memory": text}


_TOOL_SCHEMAS_RAW: list[dict] = [
    {
        "name": "list_schedules",
        "description": "按日期范围和关键词查询日程列表",
        "parameters": {
            "type": "object",
            "properties": {
                "start_date": {"type": "string", "description": "开始日期 YYYY-MM-DD（含）"},
                "end_date": {"type": "string", "description": "结束日期 YYYY-MM-DD（含）"},
                "keyword": {"type": "string", "description": "搜索标题、地点、参与者"},
                "include_deleted": {
                    "type": "boolean",
                    "description": "是否包含已删除日程",
                },
            },
        },
    },
    {
        "name": "create_schedule",
        "description": "创建新日程",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "start_time": {
                    "type": "string",
                    "description": "开始时间 YYYY-MM-DDTHH:MM:SS",
                },
                "end_time": {"type": "string"},
                "location": {"type": "string"},
                "participants": {"type": "array", "items": {"type": "string"}},
                "flexibility": {"type": "string", "enum": ["rigid", "flexible"]},
            },
            "required": ["title", "start_time"],
        },
    },
    {
        "name": "update_schedule",
        "description": "更新已有日程的字段",
        "parameters": {
            "type": "object",
            "properties": {
                "schedule_id": {"type": "integer"},
                "updates": {"type": "object"},
            },
            "required": ["schedule_id", "updates"],
        },
    },
    {
        "name": "delete_schedule",
        "description": "软删除一个或多个日程",
        "parameters": {
            "type": "object",
            "properties": {
                "schedule_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                },
                "confirm_batch": {"type": "boolean"},
            },
            "required": ["schedule_ids"],
        },
    },
    {
        "name": "undo_last_operation",
        "description": "撤销最近一次操作或指定操作组",
        "parameters": {
            "type": "object",
            "properties": {
                "operation_id": {
                    "type": "string",
                    "description": "操作组 ID（group_id）",
                },
            },
        },
    },
    {
        "name": "update_user_memory",
        "description": "更新用户习惯记忆中的一个章节",
        "parameters": {
            "type": "object",
            "properties": {
                "heading": {"type": "string"},
                "body": {"type": "string"},
            },
            "required": ["heading", "body"],
        },
    },
]

TOOL_SCHEMAS: list[dict] = [
    {"type": "function", "function": spec} for spec in _TOOL_SCHEMAS_RAW
]

_DISPATCH: dict[str, Callable[..., dict]] = {
    "list_schedules": list_schedules,
    "create_schedule": create_schedule,
    "update_schedule": update_schedule,
    "delete_schedule": delete_schedule,
    "undo_last_operation": undo_last_operation,
    "update_user_memory": update_user_memory,
}


def execute_tool(
    name: str,
    arguments: dict,
    *,
    db_path: str | None = None,
    memory_path: str | None = None,
) -> dict:
    if name not in _DISPATCH:
        return _fail("未知工具")
    fn = _DISPATCH[name]
    args = dict(arguments or {})
    if name == "update_user_memory":
        if memory_path is not None:
            args["path"] = memory_path
        return fn(**args)
    return fn(**args, db_path=db_path)