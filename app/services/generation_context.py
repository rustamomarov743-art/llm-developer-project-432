import json
from dataclasses import dataclass
from uuid import UUID

from app.repositories.fragments import SearchResult


@dataclass(frozen=True)
class ContextFragment:
    fragment_id: UUID
    document_id: UUID
    page: int
    section: str
    text: str


@dataclass(frozen=True)
class GenerationContext:
    fragments: tuple[ContextFragment, ...]
    text: str


def _format_fragment(fragment: ContextFragment, source_id: str) -> str:
    return json.dumps(
        {
            "source_id": source_id,
            "page": fragment.page,
            "section": fragment.section,
            "text": fragment.text,
        },
        ensure_ascii=False,
    )


def build_generation_context(
    results: list[SearchResult], *, max_chars: int
) -> GenerationContext:
    if max_chars < 0:
        raise ValueError("Context character limit must not be negative")

    fragments: list[ContextFragment] = []
    rendered: list[str] = []
    seen_texts: set[str] = set()
    current_length = 0
    for result in results:
        normalized_text = " ".join(result.text.split()).casefold()
        if not normalized_text or normalized_text in seen_texts:
            continue
        fragment = ContextFragment(
            fragment_id=result.fragment_id,
            document_id=result.document_id,
            page=result.page,
            section=result.section,
            text=result.text,
        )
        formatted = _format_fragment(fragment, f"S{len(fragments) + 1}")
        separator_length = 2 if rendered else 0
        if current_length + separator_length + len(formatted) > max_chars:
            continue
        seen_texts.add(normalized_text)
        fragments.append(fragment)
        rendered.append(formatted)
        current_length += separator_length + len(formatted)
    return GenerationContext(fragments=tuple(fragments), text="\n\n".join(rendered))


def rebuild_generation_context(
    fragments: tuple[ContextFragment, ...],
) -> GenerationContext:
    return GenerationContext(
        fragments=fragments,
        text="\n\n".join(
            _format_fragment(fragment, f"S{position}")
            for position, fragment in enumerate(fragments, start=1)
        ),
    )


def cited_sources_text(card: dict, context: GenerationContext) -> str:
    cited_ids = {source.get("fragment_id") for source in card.get("sources", [])}
    return "\n\n".join(
        _format_fragment(fragment, f"S{position}")
        for position, fragment in enumerate(context.fragments, start=1)
        if str(fragment.fragment_id) in cited_ids
    )
