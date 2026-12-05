import io

from docx import Document

from app.parsers.pdf import Block, _table_to_text


def parse_docx(data: bytes) -> list[Block]:
    document = Document(io.BytesIO(data))
    blocks: list[Block] = []
    section = ""
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = (paragraph.style.name or "").lower()
        if "heading" in style or "заголовок" in style:
            section = text
        blocks.append(Block("text", text, 1, section=section))
    for table in document.tables:
        rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
        blocks.append(
            Block("table", _table_to_text(rows), 1, section=section, rows=rows)
        )
    return blocks
