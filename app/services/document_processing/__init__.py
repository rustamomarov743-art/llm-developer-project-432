from pathlib import Path

from app.services.document_processing.chunking import TextChunker
from app.services.document_processing.docx import DocxParser
from app.services.document_processing.errors import DocumentProcessingError
from app.services.document_processing.models import Fragment
from app.services.document_processing.normalization import normalize
from app.services.document_processing.pdf import PdfParser
from app.services.document_processing.xlsx import XlsxParser


class DocumentProcessor:
    def __init__(self, chunk_size: int = 1200, chunk_overlap: int = 200) -> None:
        self.chunker = TextChunker(chunk_size, chunk_overlap)

    def process(self, path: Path) -> list[Fragment]:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            blocks = PdfParser().parse(path)
        elif suffix == ".docx":
            blocks = DocxParser().parse(path)
        elif suffix == ".xlsx":
            blocks = XlsxParser().parse(path)
        else:
            raise ValueError("Unsupported document format")
        fragments = self.chunker.chunk(normalize(blocks))
        if not fragments:
            reason = (
                "PDF has no extractable text layer"
                if suffix == ".pdf"
                else "Document has no extractable content"
            )
            raise DocumentProcessingError(reason)
        return fragments


__all__ = ["DocumentProcessor", "Fragment"]
