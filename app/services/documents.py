from pathlib import Path
from uuid import UUID

from app.repositories.documents import DocumentsRepository
from app.services.document_processing import DocumentProcessor
from app.services.document_processing.errors import DocumentProcessingError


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
