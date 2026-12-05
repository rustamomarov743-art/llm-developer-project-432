import re
import uuid

from app.core.config import settings
from app.parsers.pdf import Block

_ARTICUL_RE = re.compile(r"\b[A-Z]{2,5}-[A-Z0-9]{2,6}\b")
_BRANDS = ("МиксерПро", "КеттлПро", "АкваТерм", "ТехноДом")


def chunk_blocks(
    blocks: list[Block],
    doc_id: str,
    *,
    size: int | None = None,
    overlap: int | None = None,
) -> list[dict]:
    size = settings.document_chunk_size if size is None else size
    overlap = settings.document_chunk_overlap if overlap is None else overlap
    chunks: list[dict] = []
    for block in blocks:
        pieces = (
            _split_table(block, size)
            if block.kind == "table"
            else _split_text(block.content, size, overlap)
        )
        for piece in pieces:
            chunks.append(_make_chunk(piece, block, doc_id))
    for ordinal, chunk in enumerate(chunks):
        chunk["ordinal"] = ordinal
    return chunks


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    pieces = []
    start = 0
    while start < len(text):
        end = start + size
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            if cut > start:
                end = cut
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return [piece for piece in pieces if piece]


def _split_table(block: Block, size: int) -> list[str]:
    lines = block.content.split("\n")
    header_line = lines[0] if lines else ""
    pieces: list[str] = []
    current: list[str] = []
    current_length = 0
    for line in lines:
        if current_length + len(line) > size and current:
            pieces.append("\n".join(current))
            if header_line and not current[0].startswith(header_line.split(":")[0]):
                current = [f"[шапка] {header_line}", line]
                current_length = len(header_line) + len(line)
                continue
            current = [line]
            current_length = len(line)
        else:
            current.append(line)
            current_length += len(line)
    if current:
        pieces.append("\n".join(current))
    return pieces


def _make_chunk(text: str, block: Block, doc_id: str) -> dict:
    metadata = {
        "doc_id": doc_id,
        "page": block.page,
        "section": block.section or "",
    }
    articul = _ARTICUL_RE.search(text)
    if articul:
        metadata["articul"] = articul.group(0)
    for brand in _BRANDS:
        if brand in text:
            metadata["brand"] = brand
            break
    return {
        "id": uuid.uuid4().hex[:12],
        "text": text,
        "metadata": metadata,
    }
