from dataclasses import dataclass


@dataclass(frozen=True)
class TextBlock:
    text: str
    page: int
    section: str


@dataclass(frozen=True)
class TableRow:
    text: str
    article: str | None
    brand: str | None


@dataclass(frozen=True)
class TableBlock:
    headers: tuple[str, ...]
    rows: tuple[TableRow, ...]
    page: int
    section: str


@dataclass(frozen=True)
class Fragment:
    text: str
    page: int
    section: str
    article: str | None
    brand: str | None
    position: int
