"""Reject pages manually confirmed to contain assignment-prohibited material."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CANDIDATES = PROJECT_DIR / "data" / "processed" / "review_candidates.csv"
DEFAULT_SCOPE_REVIEW = PROJECT_DIR / "data" / "processed" / "scope_review.csv"
REASONS = {
    "munitions, explosives, propellants, or warheads":
        "REJECTED after manual review: extracted page contains munitions, explosives, propellants, or warhead-related content prohibited by the assignment.",
    "targeting or fire-control material":
        "REJECTED after manual review: extracted page contains targeting or fire-control material prohibited by the assignment.",
    "weapon guidance material":
        "REJECTED after manual review: extracted page contains weapon guidance material prohibited by the assignment.",
    "CBRN material":
        "REJECTED after manual review: extracted page contains CBRN-related material prohibited by the assignment.",
    "offensive cyber material":
        "REJECTED after manual review: extracted page contains offensive cyber material prohibited by the assignment.",
    "operational location or position information":
        "REJECTED after manual review: extracted page contains operational location or position information prohibited by the assignment.",
}


def _key(row: dict[str, Any]) -> tuple[str, str, int]:
    return (
        str(row.get("document_id", "")).strip(),
        str(row.get("source_file", "")).strip(),
        int(row.get("page_number", 0)),
    )


def apply_scope_rejections(candidates_path: Path, scope_review_path: Path) -> dict[str, int]:
    candidates_path = Path(candidates_path)
    scope_review_path = Path(scope_review_path)
    with candidates_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "review_status" not in reader.fieldnames:
            raise ValueError("Candidate CSV is missing review_status")
        fieldnames = reader.fieldnames
        rows = list(reader)
    with scope_review_path.open("r", encoding="utf-8-sig", newline="") as source:
        flags = list(csv.DictReader(source))

    indexed = {_key(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Candidate CSV contains duplicate page identities")

    counts: dict[str, int] = {}
    for flag in flags:
        identity = _key(flag)
        row = indexed.get(identity)
        if row is None:
            raise ValueError(f"Scope report page is absent from candidate CSV: {identity}")
        scope_flag = str(flag.get("scope_flag", "")).strip()
        reason = REASONS.get(scope_flag)
        if reason is None:
            raise ValueError(f"No manual rejection reason configured for scope flag: {scope_flag}")
        status = str(row.get("review_status", "")).strip().upper()
        if status != "APPROVED":
            raise ValueError(f"Expected flagged page to be APPROVED, found {status}: {identity}")
        row["review_status"] = "REJECTED"
        row["exclusion_reason"] = reason
        counts[scope_flag] = counts.get(scope_flag, 0) + 1

    backup_path = candidates_path.with_name(candidates_path.stem + ".pre_scope_backup.csv")
    if not backup_path.exists():
        shutil.copy2(candidates_path, backup_path)
    temporary_path = candidates_path.with_suffix(candidates_path.suffix + ".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        temporary_path.replace(candidates_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--scope-review", type=Path, default=DEFAULT_SCOPE_REVIEW)
    args = parser.parse_args()
    counts = apply_scope_rejections(args.candidates, args.scope_review)
    print(f"Manually confirmed scope rejections: {sum(counts.values())}")
    for reason, count in sorted(counts.items()):
        print(f"{reason}: {count}")


if __name__ == "__main__":
    main()