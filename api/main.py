import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from db.database import get_pool, close_pool
from db.thread_repository import ensure_threads_table
from graph.builder import build_graph
from api.routes.chat import router as chat_router
from api.routes.auth import router as auth_router
from api.routes.threads import router as threads_router
from api.routes.voice import router as voice_router, close_voice_sessions
from kapruka_mcp.mcp_client import RateLimitError, McpError
from config.settings import settings
from utils.logger import get_logger

log = get_logger("Server")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Existing asyncpg pool (profiles, episodes, logs, auth) - unchanged
    await get_pool()
    await ensure_threads_table()         # NEW: sidebar index of chats (idempotent)

    # 2. psycopg pool for the LangGraph checkpointer (separate driver)
    pg_pool = AsyncConnectionPool(
        conninfo=settings.database_url,
        min_size=1,
        max_size=5,
        open=False,
        kwargs={
            "autocommit": True,          # required: setup() runs CREATE INDEX CONCURRENTLY
            "prepare_threshold": None,   # required behind Supabase's transaction pooler (6543)
            "row_factory": dict_row,     # required by the Postgres saver
        },
    )
    await pg_pool.open()

    checkpointer = AsyncPostgresSaver(pg_pool)
    await checkpointer.setup()           # creates checkpoint tables on first run (idempotent)

    app.state.graph = build_graph(checkpointer)
    log.info(
        f"Kapruka agent started | env={settings.env} | "
        f"model={settings.groq_orchestrator_model} | graph=ready"
    )

    try:
        yield
    finally:
        await close_voice_sessions()
        await pg_pool.close()
        await close_pool()


app = FastAPI(title="Kapruka Agent", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router, prefix="/api/chat")
app.include_router(auth_router, prefix="/api/auth")
app.include_router(threads_router, prefix="/api/threads")      # NEW
app.include_router(voice_router, prefix="/api/voice")


@app.get("/health")
async def health():
    return {"status": "ok", "env": settings.env}


# Serve the UI
ui_path = os.path.join(os.path.dirname(__file__), "..", "ui")
if os.path.isdir(ui_path):
    app.mount("/", StaticFiles(directory=ui_path, html=True), name="ui")


@app.exception_handler(RateLimitError)
async def rate_limit_handler(request: Request, exc: RateLimitError):
    return JSONResponse(status_code=429, content={
        "error": "Rate limit reached",
        "retry_after_ms": exc.retry_after_ms,
        "message": str(exc),
    })


@app.exception_handler(McpError)
async def mcp_error_handler(request: Request, exc: McpError):
    return JSONResponse(status_code=502, content={
        "error": "Kapruka MCP error",
        "message": str(exc),
        "status": exc.status,
    })


@app.exception_handler(Exception)
async def generic_handler(request: Request, exc: Exception):
    log.error(f"Unhandled error: {exc}")
    return JSONResponse(status_code=500, content={
        "error": "Internal server error",
        "message": str(exc) if settings.is_dev else "Something went wrong",
    })
