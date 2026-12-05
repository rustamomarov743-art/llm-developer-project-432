from contextlib import asynccontextmanager

from fastapi import FastAPI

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
app.include_router(health.router)
app.include_router(generate.router)
app.include_router(jobs.router)
app.include_router(workflows.router)
app.include_router(documents.router)
app.include_router(search.router)
