"""Offline hybrid retriever using optional local SentenceTransformers+FAISS and lexical scoring."""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.assistant_core import STOP_WORDS, TOKEN_PATTERN
from src.retrieval.chunker import Chunk, chunk_pages


class RetrievalUnavailableError(RuntimeError):
    """Raised when optional dense/FAISS retrieval dependencies or local models are missing."""


def _tokenize(text: str) -> list[str]:
    return [
        tok.casefold()
        for tok in TOKEN_PATTERN.findall(text)
        if tok.casefold() not in STOP_WORDS
    ]


class HybridRetriever:
    """Offline retriever combining lexical TF-IDF overlap with optional local FAISS dense search."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedding_model_dir: Path | None = None,
    ):
        self.chunks = chunks
        self.embedding_model_dir = Path(embedding_model_dir) if embedding_model_dir else None
        self._chunk_tokens = [_tokenize(chunk.text) for chunk in chunks]
        self._idf = self._compute_idf(self._chunk_tokens)
        self._faiss_index: Any = None
        self._embedder: Any = None

        if self.embedding_model_dir is not None:
            self._init_dense_index(self.embedding_model_dir)

    @classmethod
    def from_pages(
        cls,
        pages: list[dict[str, Any]],
        chunk_words: int = 250,
        overlap_words: int = 50,
        embedding_model_dir: Path | None = None,
    ) -> "HybridRetriever":
        return cls(
            chunk_pages(pages, chunk_words=chunk_words, overlap_words=overlap_words),
            embedding_model_dir=embedding_model_dir,
        )

    @staticmethod
    def _compute_idf(tokenized_docs: list[list[str]]) -> dict[str, float]:
        n_docs = len(tokenized_docs)
        if not n_docs:
            return {}
        df: Counter[str] = Counter()
        for tokens in tokenized_docs:
            df.update(set(tokens))
        return {
            term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
            for term, freq in df.items()
        }

    def _lexical_scores(self, query: str) -> list[float]:
        query_tokens = _tokenize(query)
        if not query_tokens or not self.chunks:
            return [0.0] * len(self.chunks)

        q_tf = Counter(query_tokens)
        scores: list[float] = []
        for doc_tokens in self._chunk_tokens:
            if not doc_tokens:
                scores.append(0.0)
                continue
            d_tf = Counter(doc_tokens)
            overlap = set(q_tf) & set(d_tf)
            if not overlap:
                scores.append(0.0)
                continue
            num = sum(q_tf[t] * d_tf[t] * (self._idf.get(t, 1.0) ** 2) for t in overlap)
            q_norm = math.sqrt(sum((q_tf[t] * self._idf.get(t, 1.0)) ** 2 for t in q_tf))
            d_norm = math.sqrt(sum((d_tf[t] * self._idf.get(t, 1.0)) ** 2 for t in d_tf))
            scores.append(num / max(1e-9, q_norm * d_norm))
        return scores

    def _init_dense_index(self, model_dir: Path) -> None:
        if not model_dir.is_dir():
            raise RetrievalUnavailableError(f"Local embedding model directory not found: {model_dir}")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RetrievalUnavailableError(
                "Dense RAG requires sentence-transformers and faiss-cpu installed offline."
            ) from error

        self._embedder = SentenceTransformer(str(model_dir), local_files_only=True)
        if not self.chunks:
            return
        embeddings = self._embedder.encode(
            [chunk.text for chunk in self.chunks],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings.astype("float32"))
        self._faiss_index = index

    def save_index(self, index_dir: Path) -> None:
        """Persist chunk metadata (and FAISS index if built) to local disk."""
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        meta = [
            {
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "source_name": c.source_name,
                "source_file": c.source_file,
                "page_number": c.page_number,
                "source_url": c.source_url,
                "text": c.text,
                "word_count": c.word_count,
            }
            for c in self.chunks
        ]
        (index_dir / "chunks.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        if self._faiss_index is not None:
            import faiss
            faiss.write_index(self._faiss_index, str(index_dir / "chunks.faiss"))

    def search(self, query: str, top_k: int = 5, dense_weight: float = 0.6) -> list[tuple[Chunk, float]]:
        """Return top-k (Chunk, score) pairs sorted by descending hybrid relevance."""
        if not self.chunks or not query.strip():
            return []

        lex_scores = self._lexical_scores(query)
        dense_scores = [0.0] * len(self.chunks)

        if self._faiss_index is not None and self._embedder is not None:
            q_emb = self._embedder.encode(
                [query], normalize_embeddings=True, convert_to_numpy=True
            ).astype("float32")
            k = min(len(self.chunks), max(top_k * 2, 10))
            sims, idxs = self._faiss_index.search(q_emb, k)
            for sim, idx in zip(sims[0], idxs[0]):
                if 0 <= idx < len(self.chunks):
                    dense_scores[idx] = max(0.0, float(sim))
            combined = [
                dense_weight * d + (1.0 - dense_weight) * l
                for d, l in zip(dense_scores, lex_scores)
            ]
        else:
            combined = lex_scores

        ranked = [
            (self.chunks[idx], score)
            for idx, score in enumerate(combined)
            if score > 0.0
        ]
        ranked.sort(key=lambda item: (-item[1], item[0].document_id, item[0].page_number))
        return ranked[: max(1, top_k)]
