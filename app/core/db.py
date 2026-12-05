from collections.abc import Iterator
from contextlib import contextmanager

from psycopg import Connection
from psycopg_pool import ConnectionPool

from app.core.config import settings

_pool: ConnectionPool | None = None


def open_pool() -> None:
    global _pool
    if _pool is not None:
        return

    _pool = ConnectionPool(
        settings.database_url,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        timeout=settings.db_connection_timeout,
        open=False,
        kwargs={"autocommit": True},
    )
    _pool.open(wait=False)


def close_pool() -> None:
    global _pool
    if _pool is None:
        return

    _pool.close()
    _pool = None


def pool() -> ConnectionPool:
    if _pool is None:
        raise RuntimeError("Database pool is not initialized")
    return _pool


@contextmanager
def connection() -> Iterator[Connection]:
    if _pool is None:
        open_pool()
    with pool().connection() as conn:
        yield conn
