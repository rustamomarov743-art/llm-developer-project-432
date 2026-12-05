from pathlib import Path

import pytest
from docx import Document

from app.services.document_processing import DocumentProcessor
from app.services.document_processing.errors import DocumentProcessingError

DATA_DIR = Path(__file__).parent.parent / "data"


def test_pdf_processing_extracts_text_and_removes_numbered_footers() -> None:
    fragments = DocumentProcessor().process(DATA_DIR / "blender_passport.pdf")

    text = "\n".join(fragment.text for fragment in fragments)
    assert "800 Вт" in text
    assert "24 месяца" in text
    assert "supplies@technodom.example" not in text
    assert {fragment.page for fragment in fragments} == {1, 2}
    assert all(fragment.section for fragment in fragments)


def test_docx_processing_preserves_sections_and_table_rows() -> None:
    fragments = DocumentProcessor().process(DATA_DIR / "blender_kp.docx")

    price_row = next(
        fragment
        for fragment in fragments
        if "BLD-800" in fragment.text and "2 190" in fragment.text
    )
    assert price_row.section == "Прайс-лист (опт)"
    assert price_row.article == "BLD-800"
    assert price_row.page == 1
    assert "100 шт." in "\n".join(fragment.text for fragment in fragments)


def test_xlsx_processing_turns_each_specification_row_into_text() -> None:
    fragments = DocumentProcessor().process(DATA_DIR / "kettle_spec.xlsx")

    kettle = next(fragment for fragment in fragments if fragment.article == "KTL-1700")
    assert kettle.brand == "КеттлПро"
    assert kettle.section == "Спецификация"
    assert kettle.page == 1
    assert "Мощность, Вт 2200" in kettle.text
    assert "Объём, л 1,7" in kettle.text
    assert "Артикул | Бренд" in kettle.text


def test_processing_normalizes_hyphenation_ligatures_and_spaces(tmp_path) -> None:
    document = Document()
    document.add_paragraph("Мощ-\nность\u00a0 800   Вт; ﬁnal")
    path = tmp_path / "normalized.docx"
    document.save(path)

    fragments = DocumentProcessor().process(path)

    assert fragments[0].text == "Мощность 800 Вт; final"


def test_scanned_pdf_fails_with_explicit_reason() -> None:
    with pytest.raises(DocumentProcessingError, match="text layer"):
        DocumentProcessor().process(DATA_DIR / "boiler_scan.pdf")


def test_text_chunks_have_fixed_size_and_overlap(tmp_path) -> None:
    text = "abcdefghijklmnopqrstuvwxyz" * 10
    document = Document()
    document.add_paragraph(text)
    path = tmp_path / "overlap.docx"
    document.save(path)

    fragments = DocumentProcessor(chunk_size=50, chunk_overlap=20).process(path)

    assert len(fragments) == 8
    assert all(len(fragment.text) == 50 for fragment in fragments)
    assert fragments[1].text == text[30:80]
    assert fragments[-1].text == text[210:260]


def test_second_text_pdf_exposes_expected_product_characteristics() -> None:
    fragments = DocumentProcessor().process(DATA_DIR / "kettle_manual.pdf")

    text = "\n".join(fragment.text for fragment in fragments)
    assert "KTL-1700" in text
    assert "2200 Вт" in text
    assert all(fragment.page == 1 for fragment in fragments)
