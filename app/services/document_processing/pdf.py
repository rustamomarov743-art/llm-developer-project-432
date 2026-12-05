from pathlib import Path

from pypdf import PdfReader

from app.services.document_processing.models import TextBlock


class PdfParser:
    def parse(self, path: Path) -> list[TextBlock]:
        return [
            TextBlock(
                text=page.extract_text() or "",
                page=page_number,
                section="Основной текст",
            )
            for page_number, page in enumerate(PdfReader(path).pages, start=1)
        ]
