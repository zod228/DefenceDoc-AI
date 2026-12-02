"""Page-aware passage chunker preserving document and page provenance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    source_name: str
    source_file: str
    page_number: int
    source_url: str
    text: str
    word_count: int

    @property
    def citation(self) -> str:
        return f"[{self.document_id}, p. {self.page_number}]"


def chunk_pages(
    pages: Iterable[dict[str, Any]],
    chunk_words: int = 250,
    overlap_words: int = 50,
) -> list[Chunk]:
    """Split approved pages into overlapping chunks while preserving page provenance."""
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("overlap_words must be in [0, chunk_words)")

    chunks: list[Chunk] = []
    step = chunk_words - overlap_words

    for page in pages:
        text = str(page.get("text", "")).strip()
        if not text:
            continue
        words = text.split()
        document_id = str(page["document_id"])
        source_name = str(page.get("source_name", document_id))
        source_file = str(page.get("source_file", ""))
        page_number = int(page["page_number"])
        source_url = str(page.get("source_url", ""))

        if len(words) <= chunk_words:
            chunks.append(Chunk(
                chunk_id=f"{document_id}:p{page_number}:c0",
                document_id=document_id,
                source_name=source_name,
                source_file=source_file,
                page_number=page_number,
                source_url=source_url,
                text=" ".join(words),
                word_count=len(words),
            ))
            continue

        chunk_idx = 0
        for start in range(0, len(words), step):
            window = words[start : start + chunk_words]
            if not window:
                break
            chunks.append(Chunk(
                chunk_id=f"{document_id}:p{page_number}:c{chunk_idx}",
                document_id=document_id,
                source_name=source_name,
                source_file=source_file,
                page_number=page_number,
                source_url=source_url,
                text=" ".join(window),
                word_count=len(window),
            ))
            chunk_idx += 1
            if start + chunk_words >= len(words):
                break

    return chunks
