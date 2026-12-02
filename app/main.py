from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.db import close_pool, open_pool
from app.core.logging import setup_logging
from app.routers import health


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
