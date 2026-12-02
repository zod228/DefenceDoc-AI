"""Extractive summaries, page-wise summaries, and faithfulness verification."""

from __future__ import annotations

import re
from typing import Any, Iterable

from src.assistant_core import AssistantResponse, Evidence, summarize_pages

NUMBER_TOKEN_PATTERN = re.compile(r"\b\d+(?:[.,/:-]\d+)*%?\b")


def check_summary_faithfulness(summary: str, source_text: str) -> dict[str, Any]:
	"""Verify that numeric tokens/dates in a generated summary appear in the source text."""
	source_numbers = {
		tok.replace(",", "")
		for tok in NUMBER_TOKEN_PATTERN.findall(source_text)
	}
	summary_numbers = [
		tok.replace(",", "")
		for tok in NUMBER_TOKEN_PATTERN.findall(summary)
	]
	unsupported = sorted({num for num in summary_numbers if num not in source_numbers})
	return {
		"faithful": not unsupported,
		"unsupported_numbers": unsupported,
	}


def summarize_document(
	pages: Iterable[dict[str, Any]],
	max_sentences: int = 5,
	max_words: int = 120,
) -> AssistantResponse:
	"""Summarize only the supplied approved pages, preserving source wording."""
	return summarize_pages(pages, max_sentences=max_sentences, max_words=max_words)


def summarize_by_page(
	pages: Iterable[dict[str, Any]],
	max_sentences_per_page: int = 2,
	max_words_per_page: int = 80,
) -> list[dict[str, Any]]:
	"""Generate extractive, cited summaries for each individual page."""
	results: list[dict[str, Any]] = []
	for page in pages:
		response = summarize_pages(
			[page],
			max_sentences=max_sentences_per_page,
			max_words=max_words_per_page,
		)
		results.append({
			"document_id": str(page.get("document_id", "")),
			"page_number": int(page.get("page_number", 0)),
			"supported": response.supported,
			"summary": response.answer,
			"word_count": sum(len(item.text.split()) for item in response.evidence),
			"evidence": response.evidence,
		})
	return results
