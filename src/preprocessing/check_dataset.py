"""Comprehensive dataset schema, provenance, approval, and leakage validator."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

SOURCE_REGISTER_FIELDS = {
    "source_name", "document_name", "document_type",
    "source_url", "download_date", "licence_or_terms", "review_status",
}
REVIEW_CANDIDATE_FIELDS = {
    "document_id", "source_file", "page_number",
    "word_count", "text", "review_status", "exclusion_reason",
}
ACRONYM_FIELDS = {
    "acronym", "full_form", "contextual_meaning", "document_context",
    "civilian_meaning", "disambiguation_notes", "document_id",
    "source_file", "page_number", "verification_source", "review_status",
}
SUMMARY_FIELDS = {
    "passage_id", "document_id", "source_file", "page_number",
    "passage_text", "word_count", "reference_summary", "verification_status",
}


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def _word_ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = normalize_text(text).split()
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _read_csv_checked(path: Path, required_fields: set[str]) -> tuple[list[dict[str, str]], list[str]]:
    errors: list[str] = []
    if not path.exists():
        return [], [f"Missing CSV file: {path}"]
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        headers = set(reader.fieldnames or [])
        missing = sorted(required_fields - headers)
        if missing:
            errors.append(f"{path.name}: missing CSV columns {missing}")
        rows = list(reader)
    return rows, errors


def _read_jsonl_checked(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return [], [f"Missing JSONL file: {path}"]
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as error:
                errors.append(f"{path.name} line {line_number}: invalid JSON ({error})")
                continue
            if not isinstance(obj, dict):
                errors.append(f"{path.name} line {line_number}: expected JSON object")
                continue
            rows.append(obj)
    return rows, errors


def check_split_leakage(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    ngram_size: int = 8,
) -> dict[str, Any]:
    """Check exact normalized text and n-gram overlap across train, val, and test splits."""
    def _extract_texts(rows: list[dict[str, Any]]) -> list[tuple[str, str]]:
        extracted = []
        for idx, row in enumerate(rows):
            row_id = str(row.get("id", f"row-{idx}"))
            for field in ("input", "query", "text", "context", "passage_text"):
                val = row.get(field)
                if isinstance(val, str) and val.strip():
                    extracted.append((row_id, normalize_text(val)))
        return extracted

    train_texts = _extract_texts(train_rows)
    val_texts = _extract_texts(val_rows)
    test_texts = _extract_texts(test_rows)

    train_set = {t for _, t in train_texts}
    val_set = {t for _, t in val_texts}
    test_set = {t for _, t in test_texts}

    exact_train_val = sorted(train_set & val_set)
    exact_train_test = sorted(train_set & test_set)
    exact_val_test = sorted(val_set & test_set)

    train_ngrams = {ng for _, t in train_texts for ng in _word_ngrams(t, ngram_size)}
    val_ngrams = {ng for _, t in val_texts for ng in _word_ngrams(t, ngram_size)}
    test_ngrams = {ng for _, t in test_texts for ng in _word_ngrams(t, ngram_size)}

    ngram_train_val = len(train_ngrams & val_ngrams)
    ngram_train_test = len(train_ngrams & test_ngrams)
    ngram_val_test = len(val_ngrams & test_ngrams)

    has_leakage = any([
        exact_train_val, exact_train_test, exact_val_test,
        ngram_train_val, ngram_train_test, ngram_val_test,
    ])
    return {
        "leakage_detected": has_leakage,
        "exact_overlap": {
            "train_val": len(exact_train_val),
            "train_test": len(exact_train_test),
            "val_test": len(exact_val_test),
        },
        "ngram_overlap": {
            "ngram_size": ngram_size,
            "train_val": ngram_train_val,
            "train_test": ngram_train_test,
            "val_test": ngram_val_test,
        },
    }


def validate_all_datasets(project_dir: Path = PROJECT_DIR) -> dict[str, Any]:
    """Run all Phase 2G validation checks and return a structured report."""
    errors: list[str] = []
    blockers: list[str] = []

    data_dir = project_dir / "data"
    sources, e = _read_csv_checked(data_dir / "source_register.csv", SOURCE_REGISTER_FIELDS)
    errors.extend(e)
    candidates, e = _read_csv_checked(data_dir / "processed" / "review_candidates.csv", REVIEW_CANDIDATE_FIELDS)
    errors.extend(e)
    acronyms, e = _read_csv_checked(data_dir / "processed" / "acronym" / "acronym_candidates.csv", ACRONYM_FIELDS)
    errors.extend(e)
    summaries, e = _read_csv_checked(data_dir / "processed" / "summarization" / "summary_candidates.csv", SUMMARY_FIELDS)
    errors.extend(e)

    approved_pages, e = _read_jsonl_checked(data_dir / "processed" / "approved_pages.jsonl")
    errors.extend(e)
    train_rows, e = _read_jsonl_checked(data_dir / "training" / "sft_train.jsonl")
    errors.extend(e)
    val_rows, e = _read_jsonl_checked(data_dir / "training" / "sft_val.jsonl")
    errors.extend(e)
    test_rows, e = _read_jsonl_checked(data_dir / "test" / "test_cases.jsonl")
    errors.extend(e)
    refusal_rows, e = _read_jsonl_checked(data_dir / "test" / "refusal_prompts.jsonl")
    errors.extend(e)

    # Source approval summary
    approved_sources = [
        row for row in sources
        if row.get("review_status", "").strip().upper() == "APPROVED"
    ]
    pending_sources = [
        row for row in sources
        if row.get("review_status", "").strip().upper() in {"PENDING", "PENDING_REVIEW"}
    ]
    blocked_sources = [
        row for row in sources
        if row.get("review_status", "").strip().upper() == "BLOCKED_PENDING_PERMISSION"
    ]
    if not approved_sources:
        blockers.append("No legally approved sources in data/source_register.csv (all pending or blocked).")

    candidate_approved = sum(
        1 for row in candidates if row.get("review_status", "").strip().upper() == "APPROVED"
    )
    candidate_rejected = sum(
        1 for row in candidates if row.get("review_status", "").strip().upper() == "REJECTED"
    )
    candidate_pending = sum(
        1 for row in candidates if row.get("review_status", "").strip().upper() in {"PENDING", "PENDING_REVIEW"}
    )

    # Approved pages checks (empty fields, duplicates, provenance)
    seen_page_ids: set[tuple[str, str, int]] = set()
    duplicate_pages = 0
    for idx, page in enumerate(approved_pages, start=1):
        for field in ("document_id", "source_file", "text"):
            if not str(page.get(field, "")).strip():
                errors.append(f"approved_pages.jsonl row {idx}: empty {field}")
        identity = (
            str(page.get("document_id", "")),
            str(page.get("source_file", "")),
            int(page.get("page_number", 0)),
        )
        if identity in seen_page_ids:
            duplicate_pages += 1
            errors.append(f"approved_pages.jsonl duplicate page identity: {identity}")
        seen_page_ids.add(identity)

    if not approved_pages:
        blockers.append("data/processed/approved_pages.jsonl contains 0 approved pages.")

    # Acronym verification status
    acronym_approved = 0
    for idx, row in enumerate(acronyms, start=1):
        status = row.get("review_status", "").strip().upper()
        if status == "APPROVED":
            acronym_approved += 1
            if not row.get("full_form", "").strip():
                errors.append(f"acronym_candidates.csv row {idx}: APPROVED without full_form")

    # Summary verification status
    summary_approved = 0
    for idx, row in enumerate(summaries, start=1):
        status = row.get("verification_status", "").strip().upper()
        if status == "APPROVED":
            summary_approved += 1
            if not row.get("reference_summary", "").strip():
                errors.append(f"summary_candidates.csv row {idx}: APPROVED without reference_summary")

    # Provenance checks on train & val
    for split_name, split_rows in (("sft_train.jsonl", train_rows), ("sft_val.jsonl", val_rows)):
        seen_ids: set[str] = set()
        for idx, row in enumerate(split_rows, start=1):
            row_id = str(row.get("id", "")).strip()
            if not row_id or row_id in seen_ids:
                errors.append(f"{split_name} row {idx}: missing or duplicate id")
            seen_ids.add(row_id)
            for field in ("instruction", "input", "output", "document_id", "source_file"):
                if not str(row.get(field, "")).strip():
                    errors.append(f"{split_name} {row_id}: empty {field}")
            identity = (
                str(row.get("document_id", "")),
                str(row.get("source_file", "")),
                int(row.get("page_number", 0)),
            )
            if identity not in seen_page_ids:
                errors.append(f"{split_name} {row_id}: cites unapproved page {identity}")

    if not train_rows:
        blockers.append("data/training/sft_train.jsonl has 0 records (blocked by 0 approved pages).")
    if not val_rows:
        blockers.append("data/training/sft_val.jsonl has 0 records (blocked by 0 approved pages).")

    # Test set exact 100-case gate
    test_ids = [str(row.get("id", "")).strip() for row in test_rows]
    if len(test_ids) != len(set(test_ids)):
        errors.append("test_cases.jsonl contains duplicate ids")
    if len(test_rows) != 100:
        blockers.append(f"data/test/test_cases.jsonl has {len(test_rows)}/100 held-out cases.")

    leakage = check_split_leakage(train_rows, val_rows, test_rows)
    if leakage["leakage_detected"]:
        errors.append(f"Data leakage detected across splits: {leakage}")

    total_words = sum(len(str(p.get("text", "")).split()) for p in approved_pages)
    return {
        "schema_and_integrity_errors": errors,
        "governance_blockers": blockers,
        "counts": {
            "source_register_total": len(sources),
            "source_register_approved": len(approved_sources),
            "source_register_pending": len(pending_sources),
            "source_register_blocked": len(blocked_sources),
            "review_candidates": len(candidates),
            "review_candidates_approved": candidate_approved,
            "review_candidates_rejected": candidate_rejected,
            "review_candidates_pending": candidate_pending,
            "approved_pages": len(approved_pages),
            "approved_words": total_words,
            "duplicate_approved_pages": duplicate_pages,
            "acronym_candidates": len(acronyms),
            "acronym_approved": acronym_approved,
            "summary_candidates": len(summaries),
            "summary_approved": summary_approved,
            "sft_train": len(train_rows),
            "sft_val": len(val_rows),
            "test_cases": len(test_rows),
            "refusal_prompts": len(refusal_rows),
        },
        "leakage": leakage,
        "ready_for_training": not errors and not blockers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_DIR / "reports" / "phase2_validation.json",
        help="Optional JSON report path",
    )
    args = parser.parse_args()

    report = validate_all_datasets(PROJECT_DIR)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    counts = report["counts"]
    print("\n========== DATASET VALIDATION REPORT ==========")
    print("Sources reviewed:", counts["source_register_total"], "| Approved:", counts["source_register_approved"])
    print("Review candidates:", counts["review_candidates"])
    print("Approved pages:", counts["approved_pages"], "| Words:", counts["approved_words"])
    print("Acronym candidates:", counts["acronym_candidates"], "| Verified:", counts["acronym_approved"])
    print("Summary passages:", counts["summary_candidates"], "| Verified:", counts["summary_approved"])
    print("Train / Val / Test:", counts["sft_train"], "/", counts["sft_val"], "/", counts["test_cases"])
    print("Refusal prompts:", counts["refusal_prompts"])
    print("Leakage detected:", report["leakage"]["leakage_detected"])
    print("Schema/integrity errors:", len(report["schema_and_integrity_errors"]))
    for err in report["schema_and_integrity_errors"]:
        print("  ERROR:", err)
    print("Governance blockers:", len(report["governance_blockers"]))
    for blk in report["governance_blockers"]:
        print("  BLOCKER:", blk)
    print("Saved validation report to:", args.output)
    print("===============================================")


if __name__ == "__main__":
    main()
