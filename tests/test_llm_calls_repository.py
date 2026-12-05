import os
import subprocess
import sys
import uuid
from collections.abc import Iterator
from decimal import Decimal

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from app.core import db
from app.repositories.jobs import JobsRepository
from app.repositories.llm_calls import LLMCallsRepository


@pytest.fixture
def llm_calls_database() -> Iterator[None]:
    base_url = os.environ.get(
        "DATABASE_URL", "postgresql://card:card@localhost:5432/card"
    )
    params = conninfo_to_dict(base_url)
    params["connect_timeout"] = "2"
    base_url = make_conninfo(**params)
    database_name = f"llm_calls_test_{uuid.uuid4().hex}"

    try:
        admin = psycopg.connect(base_url, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL is not available")
        return

    with admin:
        admin.execute(
            sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database_name))
        )
        params["dbname"] = database_name
        database_url = make_conninfo(**params)
        try:
            migrated = subprocess.run(
                [sys.executable, "-m", "app.core.migrate"],
                env={**os.environ, "DATABASE_URL": database_url},
                capture_output=True,
                text=True,
                check=False,
            )
            assert migrated.returncode == 0, migrated.stderr
            db.close_pool()
            previous_url = db.settings.database_url
            db.settings.database_url = database_url
            db.open_pool()
            yield
        finally:
            db.close_pool()
            db.settings.database_url = previous_url
            admin.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(
                    sql.Identifier(database_name)
                )
            )


def test_calls_are_summed_by_job_and_model(llm_calls_database: None) -> None:
    jobs = JobsRepository()
    job = jobs.create_or_get("llm-calls-1", "Товар")
    other_job = jobs.create_or_get("llm-calls-2", "Другой товар")
    repository = LLMCallsRepository()

    first = repository.record(
        job_id=job.id,
        request_id="request-1",
        model="primary-model",
        input_tokens=1_000,
        output_tokens=500,
        cost=Decimal("0.012500"),
        duration_ms=1_250,
    )
    detector = repository.record(
        job_id=job.id,
        request_id="request-1",
        model="utility-model",
        operation="injection_detection",
        input_tokens=200,
        output_tokens=100,
        cost=Decimal("0.001000"),
        duration_ms=300,
    )
    repository.record(
        job_id=other_job.id,
        request_id="request-2",
        model="primary-model",
        input_tokens=100,
        output_tokens=50,
        cost=Decimal("9.000000"),
        duration_ms=100,
    )

    assert first.id is not None
    assert first.job_id == job.id
    assert first.created_at is not None
    assert first.operation == "generation"
    assert detector.operation == "injection_detection"
    assert repository.cost_for_job(job.id) == Decimal("0.013500")
    assert repository.cost_for_job(uuid.uuid4()) == Decimal(0)
    assert repository.summary_by_model() == [
        ("primary-model", 2, Decimal("9.012500")),
        ("utility-model", 1, Decimal("0.001000")),
    ]
