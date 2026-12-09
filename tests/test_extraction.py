import pymupdf
import pytest

from app.core.exceptions import EmptyDocumentError, UnsupportedFileTypeError, ValidationFailedError
from app.services.extraction import extract_pages


def _pdf(*page_texts: str) -> bytes:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data: bytes = doc.tobytes()
    doc.close()
    return data


def test_txt_extraction() -> None:
    pages = extract_pages("a.txt", "héllo world".encode())
    assert pages[0].text == "héllo world"
    assert pages[0].page_number is None


def test_pdf_extraction_keeps_page_numbers() -> None:
    pages = extract_pages("a.pdf", _pdf("First page", "Second page"))
    assert [p.page_number for p in pages] == [1, 2]
    assert "Second" in pages[1].text


def test_blank_pdf_pages_skipped_and_all_blank_rejected() -> None:
    assert len(extract_pages("a.pdf", _pdf("Hello", ""))) == 1
    with pytest.raises(EmptyDocumentError):
        extract_pages("a.pdf", _pdf(""))


def test_unsupported_extension() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        extract_pages("a.docx", b"data")


def test_empty_and_whitespace_files() -> None:
    with pytest.raises(EmptyDocumentError):
        extract_pages("a.txt", b"")
    with pytest.raises(EmptyDocumentError):
        extract_pages("a.txt", b"  \n ")


def test_fake_pdf_and_bad_encoding_rejected() -> None:
    with pytest.raises(ValidationFailedError):
        extract_pages("a.pdf", b"not really a pdf")
    with pytest.raises(ValidationFailedError):
        extract_pages("a.txt", b"\xff\xfe\xfa\x80\x81")
