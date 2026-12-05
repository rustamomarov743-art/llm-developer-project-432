import io
from dataclasses import dataclass, field

import pdfplumber


@dataclass
class Block:
    kind: str
    content: str
    page: int
    section: str = ""
    rows: list[list[str]] = field(default_factory=list)


class PdfNoTextLayer(Exception):
    pass


def parse_pdf(data: bytes) -> list[Block]:
    blocks: list[Block] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        has_any_text = False
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                has_any_text = True
            for paragraph in _split_paragraphs(text):
                blocks.append(
                    Block("text", paragraph, page_number, section=_heading(paragraph))
                )
            for table in page.extract_tables():
                rows = [[(cell or "").strip() for cell in row] for row in table]
                blocks.append(
                    Block("table", _table_to_text(rows), page_number, rows=rows)
                )
        if not has_any_text and not blocks:
            raise PdfNoTextLayer("PDF без текстового слоя (скан?): нужен OCR")
    return blocks


def _split_paragraphs(text: str) -> list[str]:
    paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
    if paragraphs:
        return paragraphs
    stripped = text.strip()
    return [stripped] if stripped else []


def _heading(text: str) -> str:
    if text.isupper() and 3 < len(text) < 80:
        return text.title()
    if len(text) < 60 and not text.endswith((".", ";", ",")) and text.count(" ") <= 6:
        return text
    return ""


def _table_to_text(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    header = rows[0]
    lines = []
    for row in rows[1:]:
        if len(header) == 2 and header[0].lower() in ("параметр", "характеристика"):
            lines.append(f"{row[0]}: {row[1] if len(row) > 1 else ''}")
        else:
            cells = [f"{key}={value}" for key, value in zip(header, row) if value]
            lines.append("; ".join(cells))
    return "\n".join(lines)
