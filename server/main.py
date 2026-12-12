"""AssembleGuide session API, data_format.md v3.
Run from repository root: python -m uvicorn server.main:app --host 127.0.0.1 --port 8000
Track 2 phone stream: WebSocket /ws/frames?design=D01&device=phone (server/stream.py)
Set ASSEMBLEGUIDE_DB to use a separate demo/test database.
"""

import json
import os
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.environ.get("ASSEMBLEGUIDE_DB", str(ROOT / "data" / "assembleguide.sqlite3")))
if not DB_PATH.is_absolute():
    DB_PATH = ROOT / DB_PATH
KST = timezone(timedelta(hours=9))


def now_kst():
    return datetime.now(KST).isoformat(timespec="milliseconds")


@contextmanager
def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with db() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            design_id TEXT NOT NULL,
            participant TEXT NOT NULL,
            mode TEXT NOT NULL CHECK (mode IN ('ar', 'paper')),
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS step_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL REFERENCES sessions(session_id),
            step INTEGER NOT NULL,
            received_at TEXT NOT NULL,
            payload TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_step_events_session
          ON step_events(session_id, event_id);
        """)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="AssembleGuide API", version="0.1.0", lifespan=lifespan)

# 트랙 2: 폰 프레임 스트림 → 판정 (server/stream.py). torch·mediapipe 는 연결될 때 불러옴
from server.stream import router as stream_router  # noqa: E402

app.include_router(stream_router)

# 폰 앱 현장 few-shot 등록 (server/register.py, 트러블슈팅 56)
from server.register import router as register_router  # noqa: E402

app.include_router(register_router)

from server.access import AccessKeyMiddleware

app.add_middleware(AccessKeyMiddleware)


class SessionCreate(BaseModel):
    design_id: str = Field(min_length=1, max_length=100)
    participant: str = Field(min_length=1, max_length=100)
    mode: Literal["ar", "paper"]


class StepEvent(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    method: Literal["single", "hand_mask", "fixed_wait", "settle", "final"]
    step: int = Field(ge=1)
    t: float = Field(ge=0, allow_inf_nan=False)
    state: Literal["idle", "hand_in", "settling", "judge"]
    hand_present: bool
    pred_block: str | None = None
    pred_score: float | None = Field(default=None, allow_inf_nan=False)
    pred_x_mm: float | None = Field(default=None, allow_inf_nan=False)
    pred_y_mm: float | None = Field(default=None, allow_inf_nan=False)
    pred_rot: Literal[0, 90] | None = None
    pred_layer: int | None = Field(default=None, ge=1)
    verdict: Literal["ok", "error", "pending"]
    error_type: Literal["none", "block", "position", "rotation", "layer", "skip"] | None = None
    latency_s: float | None = Field(default=None, allow_inf_nan=False)


def fail(status, code, message):
    raise HTTPException(status_code=status, detail={"error": code, "message": message})


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    detail = (
        exc.detail
        if isinstance(exc.detail, dict)
        else {"error": "http_error", "message": str(exc.detail)}
    )
    return JSONResponse(status_code=exc.status_code, content=detail, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    message = "; ".join(".".join(str(p) for p in e["loc"]) + ": " + e["msg"] for e in exc.errors())
    return JSONResponse(status_code=422, content={"error": "validation_error", "message": message})


@app.get("/health")
def health():
    with db() as conn:
        conn.execute("SELECT 1").fetchone()
    return {"status": "ok"}


@app.post("/sessions", status_code=201)
def create_session(body: SessionCreate):
    session_id = uuid4().hex
    with db() as conn:
        conn.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?)",
            (session_id, body.design_id, body.participant, body.mode, now_kst()),
        )
    return {"session_id": session_id}


def require_session(conn, session_id):
    row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
    if row is None:
        fail(404, "session_not_found", "Unknown session ID")
    return row


@app.post("/sessions/{id}/steps", status_code=201)
def create_step(id: str, body: StepEvent):
    if id != body.session_id:
        fail(400, "session_id_mismatch", "Path and body session_id must match")
    with db() as conn:
        require_session(conn, id)
        cur = conn.execute(
            "INSERT INTO step_events (session_id, step, received_at, payload) VALUES (?, ?, ?, ?)",
            (id, body.step, now_kst(), body.model_dump_json()),
        )
        event_id = cur.lastrowid
    return {"event_id": event_id, "session_id": id}


@app.get("/sessions")
def list_sessions():
    with db() as conn:
        rows = conn.execute(
            "SELECT * FROM sessions ORDER BY created_at DESC, session_id"
        ).fetchall()
        return [dict(row) for row in rows]


@app.get("/sessions/{id}/steps")
def list_steps(id: str):
    with db() as conn:
        require_session(conn, id)
        rows = conn.execute(
            "SELECT event_id, received_at, payload FROM step_events WHERE session_id = ? ORDER BY event_id",
            (id,),
        ).fetchall()
        return [
            {
                **json.loads(row["payload"]),
                "event_id": row["event_id"],
                "received_at": row["received_at"],
            }
            for row in rows
        ]
