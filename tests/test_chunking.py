import pytest

from app.core.exceptions import ValidationFailedError
from app.schemas.document import ChunkingStrategy
from app.services.chunking import (
    FixedSizeChunker,
    RecursiveChunker,
    chunk_pages,
    get_chunker,
)
from app.services.extraction import PageText

TEXT = (
    "Alpha paragraph about cats. Cats sleep a lot.\n\n"
    "Beta paragraph about dogs. Dogs bark loudly at night.\n\n"
    "Gamma paragraph about birds. Birds sing in the morning."
)


def test_fixed_respects_size_and_overlap() -> None:
    text = "x" * 250
    chunks = FixedSizeChunker(100, 20).split(text)
    assert all(len(c) <= 100 for c in chunks)
    assert len(chunks) == 3  # starts 0, 80, 160 (160+100 >= 250 -> last)


def test_fixed_no_overlap_only_tail() -> None:
    assert FixedSizeChunker(100, 20).split("y" * 100) == ["y" * 100]


def test_empty_text_returns_no_chunks() -> None:
    assert FixedSizeChunker(100, 10).split("   \n ") == []
    assert RecursiveChunker(100, 10).split("") == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1), (50, 80)])
def test_invalid_parameters_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValidationFailedError):
        FixedSizeChunker(size, overlap)


def test_recursive_never_exceeds_chunk_size() -> None:
    chunks = RecursiveChunker(70, 15).split(TEXT)
    assert chunks
    assert all(0 < len(c) <= 70 for c in chunks)


def test_recursive_prefers_paragraph_boundaries() -> None:
    chunks = RecursiveChunker(60, 0).split(TEXT)
    assert chunks[0].startswith("Alpha")
    assert all(not c.startswith(" ") for c in chunks)
    assert any(c.startswith("Beta") for c in chunks)


def test_recursive_overlap_between_adjacent_chunks() -> None:
    chunks = RecursiveChunker(120, 40).split(TEXT)
    assert len(chunks) >= 2
    shared = any(
        set(chunks[i].split()) & set(chunks[i + 1].split()) for i in range(len(chunks) - 1)
    )
    assert shared


def test_recursive_splits_unbroken_long_text() -> None:
    chunks = RecursiveChunker(50, 10).split("z" * 230)
    assert all(len(c) <= 50 for c in chunks)
    assert "".join(chunks).count("z") >= 230


def test_strategies_produce_different_chunks() -> None:
    fixed = get_chunker(ChunkingStrategy.FIXED, 60, 10).split(TEXT)
    recursive = get_chunker(ChunkingStrategy.RECURSIVE, 60, 10).split(TEXT)
    assert fixed != recursive


def test_chunk_pages_keeps_page_numbers_and_global_index() -> None:
    pages = [PageText(1, "First page text."), PageText(2, "Second page text.")]
    chunks = chunk_pages(FixedSizeChunker(100, 10), pages)
    assert [c.index for c in chunks] == [0, 1]
    assert [c.page_number for c in chunks] == [1, 2]
