"""FastAPI HTTP surface for the task scheduler UI."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from backend import db
from backend.agent import run_turn
from backend.events import encode_sse
from backend.memory_store import read_memory
from backend.tools import undo_last_operation

_REPO_ROOT = Path(__file__).resolve().parent.parent
_INDEX_HTML = _REPO_ROOT / "web" / "index.html"

_CHAT_STREAM_ERROR = "这一轮没有完成回复。已经执行的操作已保留，还没执行的写入没有落库。"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    env_path = _REPO_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)
    db.init_db()
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(_INDEX_HTML)


@app.get("/api/schedules")
def api_schedules() -> dict:
    db.init_db()
    conn = db.connect()
    try:
        schedules = db.list_schedules(conn)
    finally:
        conn.close()
    return {"schedules": schedules}


@app.get("/api/memory")
def api_memory() -> dict:
    return {"memory": read_memory()}


@app.get("/api/sessions")
def api_sessions() -> dict:
    db.init_db()
    conn = db.connect()
    try:
        with conn:
            sessions = db.list_sessions(conn)
    finally:
        conn.close()
    return {"sessions": sessions}


@app.get("/api/sessions/{session_id}/messages")
def api_session_messages(session_id: str) -> dict:
    db.init_db()
    conn = db.connect()
    try:
        messages = db.list_session_messages(conn, session_id)
    finally:
        conn.close()
    return {"messages": messages}


@app.post("/api/sessions/{session_id}/pin", response_model=None)
async def api_session_pin(session_id: str, request: Request):
    if not session_id:
        return JSONResponse(
            status_code=400,
            content={"message": "session_id 无效"},
        )
    try:
        body = await request.json()
    except Exception:
        return _chat_validation_error("pinned")

    if not isinstance(body, dict):
        return _chat_validation_error("pinned")

    pinned = body.get("pinned")
    if not isinstance(pinned, bool):
        return _chat_validation_error("pinned")

    db.init_db()
    conn = db.connect()
    try:
        with conn:
            db.set_session_pinned(conn, session_id, pinned)
    finally:
        conn.close()
    return {"ok": True, "pinned": pinned}


@app.delete("/api/sessions/{session_id}", response_model=None)
def api_session_delete(session_id: str):
    if not session_id:
        return JSONResponse(
            status_code=400,
            content={"message": "session_id 无效"},
        )
    db.init_db()
    conn = db.connect()
    try:
        with conn:
            db.delete_session(conn, session_id)
    finally:
        conn.close()
    return {"ok": True}


def _schedule_title_from_log(log: dict) -> str:
    state = log.get("after_state") or log.get("before_state")
    if isinstance(state, dict) and state.get("title"):
        return str(state["title"])
    return "一条日程"


def _operation_api_payload(logs: list[dict]) -> dict:
    newest = max(logs, key=lambda row: row["id"])
    created_at = newest["created_at"]
    kinds = {log.get("operation") for log in logs}
    n = len(logs)

    if n == 1:
        kind = newest["operation"]
        title = _schedule_title_from_log(newest)
        if kind == "create":
            summary = f"添加了「{title}」"
        elif kind == "update":
            summary = f"修改了「{title}」"
        else:
            summary = f"删除了「{title}」"
    elif len(kinds) > 1:
        kind = newest["operation"]
        summary = f"处理了 {n} 条日程"
    else:
        kind = next(iter(kinds))
        if kind == "create":
            summary = f"添加了 {n} 条日程"
        elif kind == "update":
            summary = f"修改了 {n} 条日程"
        else:
            summary = f"删除了 {n} 条日程"

    return {"kind": kind, "summary": summary, "created_at": created_at}


@app.get("/api/last-operation")
def api_last_operation() -> dict:
    db.init_db()
    conn = db.connect()
    try:
        logs = db.operation_logs_for_latest_group(conn)
    finally:
        conn.close()
    if not logs:
        return {"operation": None}
    return {"operation": _operation_api_payload(logs)}


@app.post("/api/undo", response_model=None)
async def api_undo(request: Request):
    session_id = "default"
    try:
        body = await request.json()
        if isinstance(body, dict):
            sid = body.get("session_id")
            if isinstance(sid, str) and sid:
                session_id = sid
    except Exception:
        pass

    result = undo_last_operation()
    if not result.get("ok"):
        return JSONResponse(
            status_code=404,
            content={"message": result.get("error", "没有可撤销的操作")},
        )
    db.init_db()
    conn = db.connect()
    try:
        observation = json.dumps(result, ensure_ascii=False)
        trace = json.dumps(
            {"tools": [{"name": "undo_last_operation", "observation": observation}]},
            ensure_ascii=False,
        )
        with conn:
            db.insert_message(
                conn,
                session_id=session_id,
                role="user",
                content="撤销刚才的操作",
            )
            db.insert_message(
                conn,
                session_id=session_id,
                role="assistant",
                content="已撤销最近一次操作，相关日程已恢复。",
                reasoning_content="",
                trace_json=trace,
            )
            schedules = db.list_schedules(conn)
            conn.commit()
    finally:
        conn.close()
    return {"schedules": schedules}


def _chat_validation_error(field: str) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"message": f"缺少 {field} 字段或类型无效"},
    )


@app.post("/api/chat", response_model=None)
async def api_chat(request: Request):
    try:
        body = await request.json()
    except Exception:
        return _chat_validation_error("message")

    if not isinstance(body, dict):
        return _chat_validation_error("message")

    message = body.get("message")
    current_datetime = body.get("current_datetime")

    if not isinstance(message, str):
        return _chat_validation_error("message")
    if not isinstance(current_datetime, str):
        return _chat_validation_error("current_datetime")

    session_id = "default"
    raw_session = body.get("session_id")
    if isinstance(raw_session, str) and raw_session:
        session_id = raw_session

    async def event_stream():
        try:
            async for event in run_turn(message, current_datetime, session_id=session_id):
                yield encode_sse(event)
        except Exception:
            yield encode_sse({"type": "error", "message": _CHAT_STREAM_ERROR})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )