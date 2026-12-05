from pathlib import Path

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.services.document_processing.models import TableBlock, TableRow, TextBlock


class DocxParser:
    def parse(self, path: Path) -> list[TextBlock | TableBlock]:
        document = Document(path)
        blocks: list[TextBlock | TableBlock] = []
        section = "Основной текст"
        for element in document.element.body.iterchildren():
            if isinstance(element, CT_P):
                paragraph = Paragraph(element, document)
                text = paragraph.text.strip()
                if not text:
                    continue
                if paragraph.style.style_id.lower().startswith("heading"):
                    section = text
                blocks.append(TextBlock(text=text, page=1, section=section))
            elif isinstance(element, CT_Tbl):
                table = Table(element, document)
                block = self._table(table, section)
                if block is not None:
                    blocks.append(block)
        return blocks

    def _table(self, table: Table, section: str) -> TableBlock | None:
        rows = [
            [cell.text.strip() for cell in row.cells]
            for row in table.rows
            if any(cell.text.strip() for cell in row.cells)
        ]
        if len(rows) < 2:
            return None
        headers = rows[0]
        article_index = self._header_index(headers, "артикул")
        brand_index = self._header_index(headers, "бренд")
        table_rows = []
        for values in rows[1:]:
            article = self._value(values, article_index)
            brand = self._value(values, brand_index)
            parameters = [
                f"{header} {value}"
                for index, (header, value) in enumerate(
                    zip(headers, values, strict=False)
                )
                if value and index != article_index
            ]
            prefix = f"{article}: " if article else ""
            table_rows.append(
                TableRow(
                    text=prefix + "; ".join(parameters),
                    article=article,
                    brand=brand,
                )
            )
        return TableBlock(
            headers=tuple(headers),
            rows=tuple(table_rows),
            page=1,
            section=section,
        )

    @staticmethod
    def _header_index(headers: list[str], expected: str) -> int | None:
        return next(
            (
                index
                for index, header in enumerate(headers)
                if header.strip().casefold() == expected
            ),
            None,
        )

    @staticmethod
    def _value(values: list[str], index: int | None) -> str | None:
        if index is None or index >= len(values) or not values[index]:
            return None
        return values[index]
