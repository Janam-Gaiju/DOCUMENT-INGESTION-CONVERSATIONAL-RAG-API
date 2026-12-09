"""Chunking strategies (Strategy pattern).

* ``FixedSizeChunker``  - sliding character window with overlap. Predictable,
  but may cut words/sentences.
* ``RecursiveChunker``  - splits on the largest natural boundary first
  (paragraph -> line -> sentence -> word), then packs pieces up to
  ``chunk_size`` and carries whole trailing pieces as overlap. Chunks never
  exceed ``chunk_size``.

Chunking is done per page so every chunk keeps its page number.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.core.exceptions import ValidationFailedError
from app.schemas.document import ChunkingStrategy
from app.services.extraction import PageText


@dataclass(frozen=True)
class Chunk:
    index: int
    page_number: int | None
    text: str


def _validate(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValidationFailedError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValidationFailedError("chunk_overlap must be >= 0 and smaller than chunk_size.")


class Chunker(ABC):
    def __init__(self, chunk_size: int, overlap: int) -> None:
        _validate(chunk_size, overlap)
        self.chunk_size = chunk_size
        self.overlap = overlap

    @abstractmethod
    def split(self, text: str) -> list[str]:
        """Split ``text`` into chunk strings (no empty chunks)."""


class FixedSizeChunker(Chunker):
    def split(self, text: str) -> list[str]:
        text = text.strip()
        if not text:
            return []
        step = self.chunk_size - self.overlap
        chunks: list[str] = []
        start = 0
        while start < len(text):
            piece = text[start : start + self.chunk_size].strip()
            if piece:
                chunks.append(piece)
            if start + self.chunk_size >= len(text):
                break  # avoids a final tail made only of overlap
            start += step
        return chunks


class RecursiveChunker(Chunker):
    SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")

    def split(self, text: str) -> list[str]:
        text = text.strip()
        if not text:
            return []
        return self._merge(self._atomize(text, self.SEPARATORS))

    def _atomize(self, text: str, separators: tuple[str, ...]) -> list[str]:
        """Break text into pieces no longer than chunk_size, keeping separators."""
        if len(text) <= self.chunk_size:
            return [text]
        if not separators:
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]
        sep, rest = separators[0], separators[1:]
        parts = text.split(sep)
        if len(parts) == 1:
            return self._atomize(text, rest)
        pieces: list[str] = []
        for i, part in enumerate(parts):
            piece = part + sep if i < len(parts) - 1 else part
            if not piece:
                continue
            pieces.extend(self._atomize(piece, rest) if len(piece) > self.chunk_size else [piece])
        return pieces

    def _merge(self, pieces: list[str]) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0
        for piece in pieces:
            if current and current_len + len(piece) > self.chunk_size:
                chunks.append("".join(current))
                # keep trailing whole pieces (<= overlap) as the next chunk's head
                while current and (
                    current_len > self.overlap or current_len + len(piece) > self.chunk_size
                ):
                    current_len -= len(current.pop(0))
            current.append(piece)
            current_len += len(piece)
        if current:
            chunks.append("".join(current))
        return [c.strip() for c in chunks if c.strip()]


_REGISTRY: dict[ChunkingStrategy, type[Chunker]] = {
    ChunkingStrategy.FIXED: FixedSizeChunker,
    ChunkingStrategy.RECURSIVE: RecursiveChunker,
}


def get_chunker(strategy: ChunkingStrategy, chunk_size: int, overlap: int) -> Chunker:
    return _REGISTRY[strategy](chunk_size, overlap)


def chunk_pages(chunker: Chunker, pages: list[PageText]) -> list[Chunk]:
    """Chunk each page separately; chunk indexes are global and sequential."""
    chunks: list[Chunk] = []
    for page in pages:
        for text in chunker.split(page.text):
            chunks.append(Chunk(index=len(chunks), page_number=page.page_number, text=text))
    return chunks
