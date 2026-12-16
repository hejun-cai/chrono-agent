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


@app.post("/api/undo", response_model=None)
def api_undo():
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
                session_id="default",
                role="user",
                content="撤销刚才的操作",
            )
            db.insert_message(
                conn,
                session_id="default",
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

    async def event_stream():
        try:
            async for event in run_turn(message, current_datetime):
                yield encode_sse(event)
        except Exception:
            yield encode_sse({"type": "error", "message": _CHAT_STREAM_ERROR})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )