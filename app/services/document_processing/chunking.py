from app.services.document_processing.models import Fragment, TableBlock, TextBlock


class TextChunker:
    def __init__(self, size: int = 1200, overlap: int = 200) -> None:
        if size <= 0:
            raise ValueError("Chunk size must be positive")
        if overlap < 0 or overlap >= size:
            raise ValueError("Chunk overlap must be non-negative and below chunk size")
        self.size = size
        self.overlap = overlap

    def chunk(self, blocks: list[TextBlock | TableBlock]) -> list[Fragment]:
        fragments = []
        for block in blocks:
            if isinstance(block, TableBlock):
                for row in block.rows:
                    fragments.append(
                        Fragment(
                            text="\n".join((" | ".join(block.headers), row.text)),
                            page=block.page,
                            section=block.section,
                            article=row.article,
                            brand=row.brand,
                            position=len(fragments),
                        )
                    )
                continue
            for text in self._split(block.text):
                fragments.append(
                    Fragment(
                        text=text,
                        page=block.page,
                        section=block.section,
                        article=None,
                        brand=None,
                        position=len(fragments),
                    )
                )
        return fragments

    def _split(self, text: str) -> list[str]:
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + self.size, len(text))
            if end < len(text):
                boundary = self._boundary(text, start, end)
                if boundary > start:
                    end = boundary
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end == len(text):
                break
            start = max(end - self.overlap, start + 1)
        return chunks

    def _boundary(self, text: str, start: int, end: int) -> int:
        minimum = start + self.size // 2
        for separator in ("\n\n", "\n", ". ", " "):
            position = text.rfind(separator, minimum, end)
            if position >= minimum:
                return position + (1 if separator == ". " else 0)
        return end
