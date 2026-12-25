"""One 10-K filing -> search chunks (shared by the library build and live loading)."""

from __future__ import annotations

from finsight.rag.index import Chunk
from finsight.rag.parse import chunk_text, split_sections
from finsight.sec.edgar import FilingRef


def filing_chunks(ref: FilingRef, text: str, max_words: int = 300) -> list[Chunk]:
    """Split the filing's plain text into Item sections, then into overlapping
    chunks labelled with company, fiscal year and section. Financial statements
    keep their title and year row in every chunk (see chunk_text)."""
    chunks = []
    for section in split_sections(text):
        label = f"Item {section.item}. {section.title}" if section.item else section.title
        for i, piece in enumerate(
            chunk_text(section.text, max_words=max_words, table_headers=True)
        ):
            chunks.append(
                Chunk(
                    id=f"{ref.ticker}-{ref.fiscal_year}-{section.item or 'doc'}-{i}",
                    ticker=ref.ticker,
                    company=ref.company,
                    fiscal_year=ref.fiscal_year,
                    section=label,
                    text=piece,
                )
            )
    return chunks
