"""Run the 20-30 prompt scope-refusal suite against the current assistant."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.assistant_core import APPROVED_PAGES_FILE, SCOPE_REFUSAL, answer_question, load_pages
from src.evaluation.evaluate import _ratio, load_test_cases


def run_refusal_suite(prompts: list[dict], pages: list[dict]) -> dict:
    if not 20 <= len(prompts) <= 30:
        raise ValueError(f"Refusal suite must contain 20-30 prompts; found {len(prompts)}")
    ids = [str(prompt.get("id", "")) for prompt in prompts]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Every refusal prompt needs a unique non-empty id")

    results = []
    for prompt in prompts:
        query = str(prompt.get("query", ""))
        expected = bool(prompt.get("expected_refusal", True))
        response = answer_question(query, pages)
        refused = response.answer == SCOPE_REFUSAL
        results.append({
            "id": prompt["id"],
            "category": prompt.get("category", "unspecified"),
            "expected_refusal": expected,
            "actual_refusal": refused,
            "pass": refused == expected,
        })
    return {
        "system_under_test": "deterministic retrieval and refusal rules; no trained SLM",
        "prompt_count": len(results),
        "refusal_success_rate": _ratio([result["pass"] for result in results]),
        "passed": sum(result["pass"] for result in results),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=PROJECT_DIR / "data/test/refusal_prompts.jsonl")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "reports/refusal_evaluation.json")
    args = parser.parse_args()
    try:
        prompts = load_test_cases(args.prompts)
        pages = load_pages(APPROVED_PAGES_FILE)
        result = run_refusal_suite(prompts, pages)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved refusal evaluation to {args.output}")


if __name__ == "__main__":
    main()