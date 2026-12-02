from fastapi import APIRouter
from fastapi.responses import JSONResponse
from psycopg import Error

from app.core.db import connection

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/ready")
def readiness() -> JSONResponse:
    try:
        with connection() as conn:
            row = conn.execute(
                "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
            ).fetchone()
    except Error:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "database": "unavailable",
                "vector": False,
            },
        )

    vector = bool(row and row[0])
    if not vector:
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable", "database": "ok", "vector": False},
        )
    return JSONResponse(
        status_code=200,
        content={"status": "ok", "database": "ok", "vector": True},
    )
