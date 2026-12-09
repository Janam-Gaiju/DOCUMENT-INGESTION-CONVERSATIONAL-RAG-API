"""Text extraction for PDF and TXT uploads."""

import logging
from dataclasses import dataclass
from pathlib import PurePath

import pymupdf

from app.core.exceptions import EmptyDocumentError, UnsupportedFileTypeError, ValidationFailedError

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})


@dataclass(frozen=True)
class PageText:
    """Text of one page. ``page_number`` is None for formats without pages (TXT)."""

    page_number: int | None
    text: str


def validate_extension(filename: str) -> str:
    ext = PurePath(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError("Only .pdf and .txt files are supported.")
    return ext


def extract_pages(filename: str, data: bytes) -> list[PageText]:
    """Return non-empty pages of text, or raise a client-facing error."""
    if not data:
        raise EmptyDocumentError("The uploaded file is empty.")
    ext = validate_extension(filename)
    pages = _extract_pdf(data) if ext == ".pdf" else _extract_txt(data)
    pages = [p for p in pages if p.text.strip()]
    if not pages:
        raise EmptyDocumentError(
            "No extractable text found (the file may be blank or a scanned image)."
        )
    return pages


def _extract_txt(data: bytes) -> list[PageText]:
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            return [PageText(page_number=None, text=data.decode(encoding))]
        except UnicodeDecodeError:
            continue
    raise ValidationFailedError("Text file must be UTF-8 (or UTF-16) encoded.")


def _extract_pdf(data: bytes) -> list[PageText]:
    if not data.lstrip().startswith(b"%PDF"):
        raise ValidationFailedError("File content is not a valid PDF.")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:  # type: ignore[no-untyped-call]
            if doc.needs_pass:
                raise ValidationFailedError("Password-protected PDFs are not supported.")
            return [
                PageText(page_number=i + 1, text=str(page.get_text())) for i, page in enumerate(doc)
            ]
    except ValidationFailedError:
        raise
    except Exception as exc:
        logger.warning("PDF parsing failed: %s", exc)
        raise ValidationFailedError("Could not read the PDF; it may be corrupted.") from exc
