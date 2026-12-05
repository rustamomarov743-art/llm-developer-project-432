import os
import subprocess
import sys
import uuid
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from app.core import db
from app.repositories.documents import DocumentsRepository
from app.services.document_processing.models import Fragment


@pytest.fixture
def documents_database() -> Iterator[None]:
    base_url = os.environ.get(
        "DATABASE_URL", "postgresql://card:card@localhost:5432/card"
    )
    params = conninfo_to_dict(base_url)
    params["connect_timeout"] = "2"
    base_url = make_conninfo(**params)
    database_name = f"documents_test_{uuid.uuid4().hex}"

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


def test_same_content_returns_original_document(documents_database: None) -> None:
    repository = DocumentsRepository()
    content_hash = "a" * 64

    first = repository.create_or_get(content_hash, "manual.pdf", "first.pdf")
    second = repository.create_or_get(content_hash, "renamed.pdf", "second.pdf")

    assert second == first
    assert first.status == "new"
    assert first.workflow_id == f"document-{first.id}"
    assert first.fragment_count == 0


def test_replacing_fragments_is_atomic_and_retry_safe(documents_database: None) -> None:
    repository = DocumentsRepository()
    document = repository.create_or_get("b" * 64, "spec.xlsx", "spec.xlsx")
    fragments = [
        Fragment(
            text=f"KTL-{position}: Мощность, Вт 2200",
            page=1,
            section="Спецификация",
            article=f"KTL-{position}",
            brand="КеттлПро",
            position=position,
        )
        for position in range(2)
    ]

    for _ in range(2):
        repository.update_status(document.id, "parsing")
        repository.replace_fragments(document.id, fragments)

    loaded = repository.get(document.id)
    assert loaded is not None
    assert loaded.status == "indexed"
    assert loaded.fragment_count == 2
    assert repository.list_fragments(document.id) == fragments
