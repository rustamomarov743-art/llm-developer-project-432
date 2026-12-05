import re

from app.services.document_processing.models import TableBlock, TableRow, TextBlock

_LIGATURES = str.maketrans(
    {
        "ﬀ": "ff",
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "ﬅ": "st",
        "ﬆ": "st",
    }
)
_PAGE_NUMBER = re.compile(
    r"\b(?:стр(?:аница)?\.?\s*)\d+(?:\s*(?:/|из)\s*\d+)?",
    re.IGNORECASE,
)


def _edge_key(line: str) -> str:
    normalized = _PAGE_NUMBER.sub("<страница>", line.strip())
    if normalized.isdigit():
        normalized = "<страница>"
    return re.sub(r"\s+", " ", normalized).casefold()


def _edge_lines(text: str) -> tuple[str, str] | None:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    return lines[0], lines[-1]


def _remove_headers_and_footers(blocks: list[TextBlock]) -> list[TextBlock]:
    if len({block.page for block in blocks}) < 2:
        return blocks

    edges = [_edge_lines(block.text) for block in blocks]
    present_edges = [edge for edge in edges if edge is not None]
    if len(present_edges) != len(blocks):
        return blocks

    repeated = {_edge_key(line) for line in present_edges[0]}
    for edge in present_edges[1:]:
        repeated &= {_edge_key(line) for line in edge}

    normalized_blocks = []
    for block, edge in zip(blocks, edges, strict=True):
        first, last = edge or ("", "")
        lines = block.text.splitlines()
        cleaned = [
            line
            for line in lines
            if not (
                line.strip()
                and _edge_key(line) in repeated
                and (line == first or line == last)
            )
        ]
        normalized_blocks.append(
            TextBlock("\n".join(cleaned), block.page, block.section)
        )
    return normalized_blocks


def _normalize_text(text: str) -> str:
    text = text.translate(_LIGATURES).replace("\u00a0", " ")
    text = re.sub(r"(?<=[^\W\d_])-[ \t]*\n[ \t]*(?=[^\W\d_])", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def _normalize_block(block: TextBlock | TableBlock) -> TextBlock | TableBlock:
    if isinstance(block, TextBlock):
        return TextBlock(_normalize_text(block.text), block.page, block.section)
    return TableBlock(
        headers=tuple(_normalize_text(header) for header in block.headers),
        rows=tuple(
            TableRow(
                text=_normalize_text(row.text),
                article=_normalize_text(row.article) if row.article else None,
                brand=_normalize_text(row.brand) if row.brand else None,
            )
            for row in block.rows
            if _normalize_text(row.text)
        ),
        page=block.page,
        section=_normalize_text(block.section),
    )


def normalize(
    blocks: list[TextBlock | TableBlock],
) -> list[TextBlock | TableBlock]:
    text_blocks = all(isinstance(block, TextBlock) for block in blocks)
    if text_blocks:
        blocks = _remove_headers_and_footers(blocks)
    return [normalized for block in blocks if (normalized := _normalize_block(block))]
