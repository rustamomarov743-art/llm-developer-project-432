from pathlib import Path
from uuid import UUID

from app.parsers import normalizer
from app.parsers.chunker import chunk_blocks
from app.parsers.docx import parse_docx
from app.parsers.pdf import parse_pdf
from app.parsers.xlsx import parse_xlsx
from app.repositories.documents import DocumentsRepository
from app.services.document_processing import DocumentProcessor
from app.services.document_processing.errors import DocumentProcessingError


def parse_to_chunks(content: bytes, kind: str, doc_id: str) -> list[dict]:
    parsers = {"pdf": parse_pdf, "docx": parse_docx, "xlsx": parse_xlsx}
    if kind not in parsers:
        raise ValueError(f"неподдерживаемый формат: {kind}")
    blocks = normalizer.normalize(parsers[kind](content))
    return chunk_blocks(blocks, doc_id)


class DocumentService:
    def __init__(
        self,
        repository: DocumentsRepository,
        processor: DocumentProcessor,
    ) -> None:
        self.repository = repository
        self.processor = processor

    def process(self, document_id: UUID) -> None:
        document = self.repository.get(document_id)
        if document is None:
            raise DocumentProcessingError("Document not found")
        fragments = self.processor.process(Path(document.storage_path))
        self.repository.replace_fragments(document_id, fragments)
