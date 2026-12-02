import os
import subprocess
import sys
import uuid
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo


@pytest.fixture
def empty_database() -> Iterator[str]:
    base_url = os.environ.get(
        "DATABASE_URL", "postgresql://card:card@localhost:5432/card"
    )
    params = conninfo_to_dict(base_url)
    params["connect_timeout"] = "2"
    base_url = make_conninfo(**params)
    database_name = f"migration_test_{uuid.uuid4().hex}"

    try:
        admin = psycopg.connect(base_url, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL is not available")
        return

    with admin:
        admin.execute(
            sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database_name))
        )
        params = conninfo_to_dict(base_url)
        params["dbname"] = database_name
        database_url = make_conninfo(**params)

        try:
            yield database_url
        finally:
            admin.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(
                    sql.Identifier(database_name)
                )
            )


def run_migrations(database_url: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "app.core.migrate"],
        env={**os.environ, "DATABASE_URL": database_url},
        capture_output=True,
        text=True,
        check=False,
    )


def test_migrations_apply_once(empty_database: str) -> None:
    first = run_migrations(empty_database)
    second = run_migrations(empty_database)

    assert first.returncode == 0, first.stderr
    assert "Applied 001_enable_vector.sql" in first.stdout
    assert second.returncode == 0, second.stderr
    assert "No new migrations" in second.stdout
