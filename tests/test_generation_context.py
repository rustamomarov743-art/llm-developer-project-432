from uuid import UUID

from app.repositories.fragments import SearchResult
from app.services.generation_context import build_generation_context


def search_result(fragment_id: str, text: str, document_id: str) -> SearchResult:
    return SearchResult(
        fragment_id=UUID(fragment_id),
        document_id=UUID(document_id),
        position=0,
        text=text,
        score=0.5,
        page=1,
        section="Характеристики",
        article=None,
        brand=None,
    )


def test_context_uses_code_generated_aliases_and_removes_duplicates() -> None:
    first_id = "00000000-0000-0000-0000-000000000001"
    second_id = "00000000-0000-0000-0000-000000000002"
    results = [
        search_result(first_id, "Объём: 1 л", "00000000-0000-0000-0000-000000000010"),
        search_result(
            second_id,
            "  Объём:   1 л\n",
            "00000000-0000-0000-0000-000000000011",
        ),
        search_result(
            "00000000-0000-0000-0000-000000000003",
            "Мощность: 800 Вт",
            "00000000-0000-0000-0000-000000000010",
        ),
    ]

    context = build_generation_context(results, max_chars=10_000)

    assert [str(fragment.fragment_id) for fragment in context.fragments] == [
        first_id,
        "00000000-0000-0000-0000-000000000003",
    ]
    assert '"source_id": "S1"' in context.text
    assert '"source_id": "S2"' in context.text
    assert first_id not in context.text
    assert second_id not in context.text
    assert "Мощность: 800 Вт" in context.text


def test_context_only_adds_whole_fragments_within_character_limit() -> None:
    results = [
        search_result(
            "00000000-0000-0000-0000-000000000001",
            "Объём: 1 л",
            "00000000-0000-0000-0000-000000000010",
        ),
        search_result(
            "00000000-0000-0000-0000-000000000002",
            "Мощность: 800 Вт",
            "00000000-0000-0000-0000-000000000010",
        ),
    ]

    context = build_generation_context(results, max_chars=150)

    assert len(context.text) <= 150
    assert len(context.fragments) == 1
    assert context.fragments[0].text == "Объём: 1 л"
