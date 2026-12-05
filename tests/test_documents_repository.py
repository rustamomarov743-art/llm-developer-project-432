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
from app.repositories.fragments import FragmentsRepository, SearchFilters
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
    assert loaded.status == "parsing"
    assert loaded.fragment_count == 2
    assert repository.list_fragments(document.id) == fragments


def test_hybrid_search_unites_results_and_boosts_fragments_found_by_both(
    documents_database: None,
) -> None:
    documents = DocumentsRepository()
    document = documents.create_or_get("c" * 64, "catalog.txt", "catalog.txt")
    documents.replace_fragments(
        document.id,
        [
            Fragment(
                text="Мотор блендера 800 Вт",
                page=1,
                section="Характеристики",
                article="BLD-800",
                brand="BlendPro",
                position=0,
            ),
            Fragment(
                text="KTL-1700",
                page=2,
                section="Спецификация",
                article="KTL-1700",
                brand="KettlePro",
                position=1,
            ),
            Fragment(
                text="KTL-1700 гарантия",
                page=3,
                section="Гарантия",
                article="KTL-1700",
                brand="KettlePro",
                position=2,
            ),
        ],
    )
    repository = FragmentsRepository()
    pending = repository.list_pending("test-model")
    vector_a = [1.0, 0.0] + [0.0] * 766
    vector_b = [0.8, 0.6] + [0.0] * 766
    repository.save_embeddings(
        [(pending[0].id, vector_a), (pending[1].id, vector_b)],
        model_name="test-model",
    )

    results = repository.search_hybrid(
        "KTL-1700",
        vector_a,
        model_name="test-model",
        filters=SearchFilters(),
        limit=10,
        min_score=0,
    )

    assert {result.fragment_id for result in results} == {
        pending[0].id,
        pending[1].id,
        pending[2].id,
    }
    assert results[0].fragment_id == pending[1].id
    assert results[0].score > max(result.score for result in results[1:])
    assert results[0].text == "KTL-1700"
    assert results[0].page == 2
    assert results[0].section == "Спецификация"
    assert results[0].article == "KTL-1700"
    assert results[0].brand == "KettlePro"


def test_vector_search_applies_threshold_filters_and_model_version(
    documents_database: None,
) -> None:
    documents = DocumentsRepository()
    document = documents.create_or_get("d" * 64, "vectors.txt", "vectors.txt")
    documents.replace_fragments(
        document.id,
        [
            Fragment(
                text="Мощный мотор",
                page=1,
                section="Характеристики",
                article="BLD-800",
                brand="BlendPro",
                position=0,
            ),
            Fragment(
                text="Другой мотор",
                page=2,
                section="Характеристики",
                article="BLD-900",
                brand="BlendPro",
                position=1,
            ),
            Fragment(
                text="Устаревший вектор",
                page=1,
                section="Характеристики",
                article="BLD-800",
                brand="BlendPro",
                position=2,
            ),
        ],
    )
    repository = FragmentsRepository()
    pending = repository.list_pending("current-model")
    query = [1.0, 0.0] + [0.0] * 766
    repository.save_embeddings(
        [
            (pending[0].id, query),
            (pending[1].id, [0.8, 0.6] + [0.0] * 766),
        ],
        model_name="current-model",
    )
    repository.save_embeddings([(pending[2].id, query)], model_name="previous-model")

    results = repository.search_vector(
        query,
        model_name="current-model",
        filters=SearchFilters(
            document_id=document.id,
            article="bld-800",
            brand="blendpro",
            page=1,
            section="характеристики",
        ),
        limit=10,
        min_score=0.9,
    )

    assert [result.fragment_id for result in results] == [pending[0].id]
    assert results[0].score == pytest.approx(1.0)


def test_fulltext_search_includes_unembedded_fragments_and_applies_threshold(
    documents_database: None,
) -> None:
    documents = DocumentsRepository()
    document = documents.create_or_get("e" * 64, "words.txt", "words.txt")
    documents.replace_fragments(
        document.id,
        [
            Fragment(
                text="Артикул KTL-1700",
                page=1,
                section="Спецификация",
                article="KTL-1700",
                brand=None,
                position=0,
            ),
            Fragment(
                text="Общее описание товара",
                page=1,
                section="Описание",
                article=None,
                brand=None,
                position=1,
            ),
        ],
    )
    repository = FragmentsRepository()
    fragment_id = repository.list_pending("test-model")[0].id

    results = repository.search_fulltext(
        "KTL-1700",
        filters=SearchFilters(),
        limit=10,
        min_score=0,
    )
    rejected = repository.search_fulltext(
        "KTL-1700",
        filters=SearchFilters(),
        limit=10,
        min_score=results[0].score + 0.000001,
    )

    assert [result.fragment_id for result in results] == [fragment_id]
    assert results[0].score > 0
    assert rejected == []


def test_hybrid_filters_irrelevant_vectors_but_keeps_fulltext_matches(
    documents_database: None,
) -> None:
    documents = DocumentsRepository()
    document = documents.create_or_get("f" * 64, "hybrid.txt", "hybrid.txt")
    documents.replace_fragments(
        document.id,
        [
            Fragment(
                text="Нерелевантное описание",
                page=1,
                section="Описание",
                article=None,
                brand=None,
                position=0,
            ),
            Fragment(
                text="KTL-1700",
                page=1,
                section="Спецификация",
                article="KTL-1700",
                brand=None,
                position=1,
            ),
        ],
    )
    repository = FragmentsRepository()
    pending = repository.list_pending("test-model")
    repository.save_embeddings(
        [(pending[0].id, [0.6, 0.8] + [0.0] * 766)],
        model_name="test-model",
    )

    results = repository.search_hybrid(
        "KTL-1700",
        [1.0, 0.0] + [0.0] * 766,
        model_name="test-model",
        filters=SearchFilters(),
        limit=10,
        min_score=0,
        vector_min_score=0.9,
        fulltext_min_score=0,
    )

    assert [result.fragment_id for result in results] == [pending[1].id]


def test_get_many_returns_cited_fragment_evidence(documents_database: None) -> None:
    documents = DocumentsRepository()
    document = documents.create_or_get("f" * 64, "cited.pdf", "cited.pdf")
    documents.replace_fragments(
        document.id,
        [
            Fragment(
                text="Мощность 800 Вт",
                page=1,
                section="Характеристики",
                article="BLD-800",
                brand="МиксерПро",
                position=0,
            )
        ],
    )
    fragment_id = FragmentsRepository().list_pending("test-model", document.id)[0].id

    loaded = FragmentsRepository().get_many([fragment_id])

    assert loaded[fragment_id].text == "Мощность 800 Вт"
    assert loaded[fragment_id].page == 1
