import os

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg_pool import ConnectionPool

from app.core.db import connection, pool
from app.main import app


@pytest.fixture
def postgres_available() -> None:
    base_url = os.environ.get(
        "DATABASE_URL", "postgresql://card:card@localhost:5432/card"
    )
    params = conninfo_to_dict(base_url)
    params["connect_timeout"] = "2"
    try:
        with psycopg.connect(make_conninfo(**params)):
            pass
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL is not available")


def test_pool_lives_for_the_application_and_lends_connections(
    postgres_available: None,
) -> None:
    with TestClient(app):
        assert isinstance(pool(), ConnectionPool)
        with connection() as conn:
            assert conn.execute("SELECT 1").fetchone() == (1,)

    with pytest.raises(RuntimeError, match="not initialized"):
        pool()
