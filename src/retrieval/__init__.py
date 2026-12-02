"""Offline hybrid retrieval (chunking, FAISS/dense + lexical fallback)."""

from src.retrieval.chunker import Chunk, chunk_pages
from src.retrieval.vector_store import HybridRetriever, RetrievalUnavailableError

__all__ = [
    "Chunk",
    "HybridRetriever",
    "RetrievalUnavailableError",
    "chunk_pages",
]
