import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request

from app.core.db import close_pool, open_pool
from app.core.logging import setup_logging
from app.routers import documents, generate, health, jobs, search, workflows


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    open_pool()
    try:
        yield
    finally:
        close_pool()


app = FastAPI(title="product-card-generator", lifespan=lifespan)
logger = structlog.get_logger()


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "http_request_completed",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
        )
        return response
    finally:
        structlog.contextvars.clear_contextvars()


app.include_router(health.router)
app.include_router(generate.router)
app.include_router(jobs.router)
app.include_router(workflows.router)
app.include_router(documents.router)
app.include_router(search.router)
