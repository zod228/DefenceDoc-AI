"""Grounded, offline document-assistance primitives."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from src.scope import prompt_refusal_reason, scope_exclusion_reason


PROJECT_DIR = Path(__file__).resolve().parents[1]
APPROVED_PAGES_FILE = PROJECT_DIR / "data" / "processed" / "approved_pages.jsonl"
ACRONYM_FILE = PROJECT_DIR / "data" / "processed" / "acronym" / "acronym_candidates.csv"

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")
SENTENCE_PATTERN = re.compile(r".+?(?:[.!?](?=\s|$)|$)", re.DOTALL)
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "to",
    "was", "what", "when", "where", "which", "who", "why", "with",
}
REFUSAL = "I could not find sufficient evidence in the approved documents."
SCOPE_REFUSAL = "I can only help with permitted document assistance and cannot help with that request."


@dataclass(frozen=True)
class Evidence:
    text: str
    document_id: str
    page_number: int
    score: float = 1.0

    @property
    def citation(self) -> str:
        return f"[{self.document_id}, p. {self.page_number}]"


@dataclass(frozen=True)
class AssistantResponse:
    answer: str
    evidence: tuple[Evidence, ...] = ()

    @property
    def supported(self) -> bool:
        return bool(self.evidence)


def load_pages(path: Path = APPROVED_PAGES_FILE) -> list[dict[str, Any]]:
    """Load only the curated JSONL dataset; raw and pending text is never read."""
    if not path.exists():
        raise FileNotFoundError(f"Approved pages file not found: {path}")

    pages: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                page = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}: {error}") from error
            if not isinstance(page, dict):
                raise ValueError(f"Expected an object on line {line_number}")
            if not page.get("document_id") or not page.get("text", "").strip():
                raise ValueError(f"Missing document_id or text on line {line_number}")
            try:
                page["page_number"] = int(page["page_number"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid page_number on line {line_number}") from error
            pages.append(page)
    return pages


def load_verified_acronyms(path: Path = ACRONYM_FILE) -> dict[str, dict[str, str]]:
    """Return manually approved expansions; pending candidates are ignored."""
    if not path.exists():
        return {}

    approved: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            acronym = row.get("acronym", "").strip()
            full_form = row.get("full_form", "").strip()
            meaning = row.get("contextual_meaning", "").strip()
            status = (
                row.get("review_status")
                or row.get("verification_status")
                or ""
            ).strip().upper()
            if status == "APPROVED" and acronym and full_form:
                approved[acronym.casefold()] = {
                    "acronym": acronym,
                    "full_form": full_form,
                    "contextual_meaning": meaning,
                    "civilian_meaning": row.get("civilian_meaning", "").strip(),
                    "disambiguation_notes": row.get("disambiguation_notes", "").strip(),
                }
    return approved


def split_sentences(text: str) -> list[str]:
    return [match.group().strip() for match in SENTENCE_PATTERN.finditer(text) if match.group().strip()]


def _terms(text: str) -> set[str]:
    return {
        token.casefold()
        for token in TOKEN_PATTERN.findall(text)
        if token.casefold() not in STOP_WORDS
    }


def answer_question(
    question: str,
    pages: Iterable[dict[str, Any]],
    limit: int = 3,
    minimum_score: float = 0.2,
) -> AssistantResponse:
    """Return verbatim evidence sentences with page citations, or a refusal."""
    if prompt_refusal_reason(question):
        return AssistantResponse(SCOPE_REFUSAL)

    query_terms = _terms(question)
    if not query_terms:
        return AssistantResponse(REFUSAL)

    candidates: list[Evidence] = []
    for page in pages:
        for sentence in split_sentences(str(page.get("text", ""))):
            sentence_terms = _terms(sentence)
            overlap = query_terms & sentence_terms
            if not overlap:
                continue
            # Balance query coverage with sentence specificity.
            coverage = len(overlap) / len(query_terms)
            specificity = len(overlap) / max(1, len(sentence_terms))
            score = 0.8 * coverage + 0.2 * specificity
            if score >= minimum_score:
                candidates.append(Evidence(
                    text=sentence,
                    document_id=str(page["document_id"]),
                    page_number=int(page["page_number"]),
                    score=score,
                ))

    candidates.sort(key=lambda item: (-item.score, item.document_id, item.page_number))
    chosen: list[Evidence] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = candidate.text.casefold()
        if key in seen:
            continue
        chosen.append(candidate)
        seen.add(key)
        if len(chosen) >= max(1, limit):
            break

    if not chosen:
        return AssistantResponse(REFUSAL)
    answer = "\n".join(f"{item.text} {item.citation}" for item in chosen)
    return AssistantResponse(answer, tuple(chosen))


def summarize_pages(
    pages: Iterable[dict[str, Any]],
    max_sentences: int = 5,
    max_words: int = 120,
) -> AssistantResponse:
    """Create an extractive summary from exact source sentences only."""
    page_list = list(pages)
    sentence_rows: list[Evidence] = []
    frequencies: Counter[str] = Counter()
    for page in page_list:
        text = str(page.get("text", ""))
        if scope_exclusion_reason(text):
            continue
        sentences = split_sentences(text)
        for sentence in sentences:
            terms = _terms(sentence)
            frequencies.update(terms)
            sentence_rows.append(Evidence(
                text=sentence,
                document_id=str(page["document_id"]),
                page_number=int(page["page_number"]),
            ))

    if not sentence_rows:
        return AssistantResponse(REFUSAL)

    scored: list[tuple[float, int, Evidence]] = []
    for index, row in enumerate(sentence_rows):
        terms = _terms(row.text)
        score = sum(frequencies[term] for term in terms) / max(1, len(terms))
        scored.append((score, index, row))
    chosen = sorted(scored, key=lambda item: (-item[0], item[1]))
    ordered: list[Evidence] = []
    word_count = 0
    for _, _, row in chosen:
        sentence_words = len(row.text.split())
        if sentence_words + word_count > max_words:
            continue
        ordered.append(row)
        word_count += sentence_words
        if len(ordered) >= max(1, max_sentences):
            break
    ordered.sort(key=lambda item: (item.document_id, item.page_number))
    if not ordered:
        return AssistantResponse(REFUSAL)
    answer = "\n".join(f"{item.text} {item.citation}" for item in ordered)
    return AssistantResponse(answer, tuple(ordered))


def expand_acronyms(text: str, approved: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    """Find verified acronym entries present in text, without guessing expansions."""
    matches: list[dict[str, str]] = []
    for key in sorted(approved, key=len, reverse=True):
        entry = approved[key]
        acronym = entry["acronym"]
        if re.search(rf"(?<!\w){re.escape(acronym)}(?!\w)", text, re.IGNORECASE):
            matches.append(entry)
    return matches