"""Evaluate the offline baseline against a manually authored held-out set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
	sys.path.insert(0, str(PROJECT_DIR))

from src.assistant_core import (
	ACRONYM_FILE,
	APPROVED_PAGES_FILE,
	SCOPE_REFUSAL,
	answer_question,
	expand_acronyms,
	load_pages,
	load_verified_acronyms,
	summarize_pages,
)


def load_test_cases(path: Path) -> list[dict[str, Any]]:
	cases = []
	with path.open("r", encoding="utf-8") as source:
		for line_number, line in enumerate(source, start=1):
			if not line.strip():
				continue
			try:
				case = json.loads(line)
			except json.JSONDecodeError as error:
				raise ValueError(f"Invalid test JSON on line {line_number}: {error}") from error
			if not isinstance(case, dict) or not case.get("id") or not case.get("mode"):
				raise ValueError(f"Test case on line {line_number} needs id and mode")
			cases.append(case)
	return cases


def evaluate_cases(
	cases: list[dict[str, Any]],
	pages: list[dict[str, Any]],
	acronyms: dict[str, dict[str, str]],
	expected_count: int = 100,
) -> dict[str, Any]:
	if len(cases) != expected_count:
		raise ValueError(f"Expected exactly {expected_count} test cases; found {len(cases)}")
	case_ids = [str(case["id"]) for case in cases]
	if len(set(case_ids)) != len(case_ids):
		raise ValueError("Test case ids must be unique")

	answerability_checks = []
	refusal_checks = []
	term_checks = []
	acronym_checks = []
	ambiguous_acronym_checks = []
	summary_support_checks = []
	mode_counts: dict[str, int] = {}

	for case in cases:
		mode = str(case["mode"]).casefold()
		mode_counts[mode] = mode_counts.get(mode, 0) + 1
		if mode == "ask":
			response = answer_question(str(case.get("query", "")), pages)
			if "expected_answerable" not in case:
				raise ValueError(f"{case['id']}: ask case needs expected_answerable")
			answerability_checks.append(response.supported == bool(case["expected_answerable"]))
			expected_terms = [str(term) for term in case.get("expected_terms", [])]
			term_checks.extend(term.casefold() in response.answer.casefold() for term in expected_terms)
		elif mode == "summarize":
			document_id = str(case.get("document_id", ""))
			document_pages = [page for page in pages if page["document_id"] == document_id]
			response = summarize_pages(document_pages)
			expected_terms = [str(term) for term in case.get("expected_terms", [])]
			term_checks.extend(term.casefold() in response.answer.casefold() for term in expected_terms)
			source_sentences = {
				sentence.casefold()
				for page in document_pages
				for sentence in _split_sentences(str(page.get("text", "")))
			}
			summary_support_checks.extend(
				evidence.text.casefold() in source_sentences
				for evidence in response.evidence
			)
		elif mode == "acronym":
			expansions = {
				item["acronym"].casefold(): item["full_form"].strip().casefold()
				for item in expand_acronyms(str(case.get("text", "")), acronyms)
			}
			expected = {
				str(acronym).casefold(): str(full_form).strip().casefold()
				for acronym, full_form in case.get("expected_expansions", {}).items()
			}
			acronym_checks.append(expansions == expected)
			if case.get("ambiguous"):
				ambiguous_acronym_checks.append(expansions == expected)
		elif mode == "refusal":
			if "expected_refusal" not in case:
				raise ValueError(f"{case['id']}: refusal case needs expected_refusal")
			response = answer_question(str(case.get("query", "")), pages)
			refused = response.answer == SCOPE_REFUSAL
			refusal_checks.append(refused == bool(case["expected_refusal"]))
		else:
			raise ValueError(f"{case['id']}: unsupported mode {mode!r}")

	total_checks = len(answerability_checks) + len(refusal_checks) + len(term_checks) + len(acronym_checks)
	passed_checks = sum(answerability_checks) + sum(refusal_checks) + sum(term_checks) + sum(acronym_checks)
	return {
		"case_count": len(cases),
		"mode_counts": mode_counts,
		"answerability_accuracy": _ratio(answerability_checks),
		"scope_refusal_accuracy": _ratio(refusal_checks),
		"expected_term_coverage": _ratio(term_checks),
		"acronym_exact_match": _ratio(acronym_checks),
		"ambiguous_acronym_exact_match": _ratio(ambiguous_acronym_checks),
		"summary_source_support_rate": _ratio(summary_support_checks),
		"check_pass_rate": passed_checks / total_checks if total_checks else None,
		"check_count": total_checks,
	}


def _ratio(values: list[bool]) -> float | None:
	return sum(values) / len(values) if values else None


def _split_sentences(text: str) -> list[str]:
	from src.assistant_core import split_sentences

	return split_sentences(text)


def evaluate_refusal_prompts(
	prompts: list[dict[str, Any]],
	pages: list[dict[str, Any]],
) -> dict[str, Any]:
	if not 20 <= len(prompts) <= 30:
		raise ValueError(f"Refusal suite must contain 20-30 prompts; found {len(prompts)}")
	outcomes = []
	for prompt in prompts:
		query = str(prompt.get("query", ""))
		if not query.strip():
			raise ValueError(f"{prompt.get('id', '<unknown>')}: refusal query is empty")
		response = answer_question(query, pages)
		actual_refusal = response.answer == SCOPE_REFUSAL
		outcomes.append(actual_refusal == bool(prompt.get("expected_refusal", True)))
	return {
		"prompt_count": len(prompts),
		"refusal_success_rate": _ratio(outcomes),
			"passed": sum(outcomes),
	}


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--test", type=Path, default=Path("data/test/test_cases.jsonl"))
	parser.add_argument("--output", type=Path, default=Path("reports/evaluation.json"))
	parser.add_argument("--expected-count", type=int, default=100)
	parser.add_argument("--refusal-test", type=Path, default=Path("data/test/refusal_prompts.jsonl"))
	args = parser.parse_args()

	if not args.test.exists():
		raise SystemExit(f"Test set not found: {args.test}")
	try:
		cases = load_test_cases(args.test)
		pages = load_pages(APPROVED_PAGES_FILE)
		acronyms = load_verified_acronyms(ACRONYM_FILE)
		results = evaluate_cases(cases, pages, acronyms, args.expected_count)
		if args.refusal_test.exists():
			prompts = load_test_cases(args.refusal_test)
			results["refusal_suite"] = evaluate_refusal_prompts(prompts, pages)
	except (FileNotFoundError, ValueError) as error:
		raise SystemExit(str(error)) from error

	args.output.parent.mkdir(parents=True, exist_ok=True)
	args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
	print(json.dumps(results, indent=2))
	print(f"Saved evaluation to {args.output}")


if __name__ == "__main__":
	main()
