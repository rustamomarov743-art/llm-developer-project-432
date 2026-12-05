import os
import subprocess
import sys
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from app.core import db
from app.repositories.jobs import IdempotencyConflictError, JobsRepository


@pytest.fixture
def jobs_database() -> Iterator[None]:
    base_url = os.environ.get(
        "DATABASE_URL", "postgresql://card:card@localhost:5432/card"
    )
    params = conninfo_to_dict(base_url)
    params["connect_timeout"] = "2"
    base_url = make_conninfo(**params)
    database_name = f"jobs_test_{uuid.uuid4().hex}"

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


def test_create_and_get_job(jobs_database: None) -> None:
    repository = JobsRepository()

    created = repository.create_or_get("request-1", "Чайник на 12 В")
    loaded = repository.get(created.id)

    assert created.status == "pending"
    assert created.input_text == "Чайник на 12 В"
    assert created.workflow_id == f"job-{created.id}"
    assert loaded == created


def test_create_document_job_persists_documents_and_hint(jobs_database: None) -> None:
    repository = JobsRepository()
    document_id = uuid.uuid4()

    created = repository.create_or_get(
        "documents-request-1",
        document_ids=[document_id],
        hint="Чайник KTL-1700",
    )

    assert created.input_text == ""
    assert created.document_ids == [document_id]
    assert created.hint == "Чайник KTL-1700"
    assert repository.get(created.id) == created


def test_same_idempotency_key_returns_original_job(jobs_database: None) -> None:
    repository = JobsRepository()

    first = repository.create_or_get("request-2", "Товар")
    second = repository.create_or_get("request-2", "Товар")

    assert second == first


def test_same_key_with_different_text_conflicts(jobs_database: None) -> None:
    repository = JobsRepository()
    repository.create_or_get("request-3", "Первый текст")

    with pytest.raises(IdempotencyConflictError):
        repository.create_or_get("request-3", "Другой текст")


def test_update_job_persists_status_and_result(jobs_database: None) -> None:
    repository = JobsRepository()
    job = repository.create_or_get("request-4", "Товар")

    updated = repository.update(
        job.id,
        "awaiting_confirmation",
        result={"title": "Чайник"},
        review_comments=["Проверить объём"],
        revision_count=2,
    )

    assert updated.status == "awaiting_confirmation"
    assert updated.result == {"title": "Чайник"}
    assert updated.review_comments == ["Проверить объём"]
    assert updated.revision_count == 2
    assert repository.get(job.id) == updated
    assert updated.updated_at > job.updated_at


def test_concurrent_idempotent_creation_returns_one_job(jobs_database: None) -> None:
    repository = JobsRepository()

    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = list(
            executor.map(
                lambda _: repository.create_or_get("request-5", "Товар"),
                range(2),
            )
        )

    assert jobs[0] == jobs[1]


def test_security_review_persists_safe_report(jobs_database: None) -> None:
    repository = JobsRepository()
    job = repository.create_or_get("security-review-1", "Товар")
    report = {
        "masked": {"phone": 1},
        "output_masked": {},
        "excluded_fragments": [],
        "blocked_reason": "output_injection_detected",
    }

    updated = repository.update(
        job.id,
        "security_review",
        error="output_injection_detected",
        security_report=report,
    )

    assert updated.status == "security_review"
    assert updated.result is None
    assert updated.security_report == report
    assert repository.get(job.id) == updated
