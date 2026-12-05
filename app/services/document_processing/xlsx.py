from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from app.services.document_processing.models import TableBlock, TableRow


class XlsxParser:
    def parse(self, path: Path) -> list[TableBlock]:
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            return [
                block
                for sheet in workbook.worksheets
                if (block := self._sheet(sheet)) is not None
            ]
        finally:
            workbook.close()

    def _sheet(self, sheet: Any) -> TableBlock | None:
        rows = [
            [self._text(value) for value in values]
            for values in sheet.iter_rows(values_only=True)
            if any(value is not None and str(value).strip() for value in values)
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
                if header and value and index != article_index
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
            section=sheet.title,
        )

    @staticmethod
    def _text(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value).strip()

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
