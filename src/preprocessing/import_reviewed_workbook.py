"""Import reviewed page decisions without replacing extracted source text."""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from openpyxl import load_workbook


PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CANDIDATES = PROJECT_DIR / "data" / "processed" / "review_candidates.csv"
REVIEW_SHEET = "Reviewed Pages"
REQUIRED_FIELDS = {
    "document_id", "source_file", "page_number", "review_status", "exclusion_reason"
}
STATUS_MAP = {
    "APPROVED": "APPROVED",
    "REJECTED": "REJECTED",
    "PENDING": "PENDING",
    "NEEDS MANUAL REVIEW": "PENDING",
    "NEEDS REVIEW": "PENDING",
}


def _key(row: dict[str, Any]) -> tuple[str, str, int]:
    try:
        return (
            str(row["document_id"]).strip(),
            str(row["source_file"]).strip(),
            int(row["page_number"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid page identity in row: {row}") from error


def import_reviewed_workbook(
    workbook_path: Path,
    candidates_path: Path = DEFAULT_CANDIDATES,
    output_path: Path | None = None,
) -> dict[str, int]:
    """Apply statuses/reasons by page identity; preserve all other CSV fields."""
    workbook_path = Path(workbook_path)
    candidates_path = Path(candidates_path)
    output_path = Path(output_path) if output_path is not None else candidates_path
    if not workbook_path.is_file():
        raise FileNotFoundError(f"Reviewed workbook not found: {workbook_path}")
    if not candidates_path.is_file():
        raise FileNotFoundError(f"Candidate CSV not found: {candidates_path}")

    with candidates_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not REQUIRED_FIELDS.issubset(reader.fieldnames):
            raise ValueError("Candidate CSV is missing required page review columns")
        fieldnames = reader.fieldnames
        candidates = list(reader)

    candidate_map = {_key(row): row for row in candidates}
    if len(candidate_map) != len(candidates):
        raise ValueError("Candidate CSV contains duplicate page identities")

    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        if REVIEW_SHEET not in workbook.sheetnames:
            raise ValueError(f"Workbook must contain a {REVIEW_SHEET!r} sheet")
        worksheet = workbook[REVIEW_SHEET]
        iterator = worksheet.iter_rows(values_only=True)
        raw_headers = next(iterator, None)
        if not raw_headers:
            raise ValueError(f"Workbook sheet {REVIEW_SHEET!r} is empty")
        headers = [str(value).strip().casefold() if value is not None else "" for value in raw_headers]
        if not REQUIRED_FIELDS.issubset(headers):
            raise ValueError(f"Workbook sheet is missing required columns: {sorted(REQUIRED_FIELDS - set(headers))}")

        reviewed_map: dict[tuple[str, str, int], dict[str, Any]] = {}
        for line_number, values in enumerate(iterator, start=2):
            if not any(value is not None for value in values):
                continue
            row = dict(zip(headers, values))
            normalized = {
                "document_id": row.get("document_id"),
                "source_file": row.get("source_file"),
                "page_number": row.get("page_number"),
                "review_status": row.get("review_status"),
                "exclusion_reason": row.get("exclusion_reason") or "",
            }
            key = _key(normalized)
            if key in reviewed_map:
                raise ValueError(f"Workbook contains duplicate page identity on row {line_number}: {key}")
            status = str(normalized["review_status"] or "").strip().upper()
            if status not in STATUS_MAP:
                raise ValueError(f"Unsupported review status {status!r} on workbook row {line_number}")
            normalized["review_status"] = STATUS_MAP[status]
            normalized["exclusion_reason"] = str(normalized["exclusion_reason"]).strip()
            reviewed_map[key] = normalized
    finally:
        workbook.close()

    missing = candidate_map.keys() - reviewed_map.keys()
    extra = reviewed_map.keys() - candidate_map.keys()
    if missing or extra:
        raise ValueError(
            f"Workbook and candidate page identities differ: {len(missing)} missing, {len(extra)} extra"
        )

    counts: Counter[str] = Counter()
    for key, candidate in candidate_map.items():
        decision = reviewed_map[key]
        candidate["review_status"] = decision["review_status"]
        candidate["exclusion_reason"] = decision["exclusion_reason"]
        counts[decision["review_status"]] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path = output_path.with_name(output_path.stem + ".pre_import_backup.csv")
    if not backup_path.exists():
        backup_source = output_path if output_path.exists() else candidates_path
        shutil.copy2(backup_source, backup_path)

    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(candidates)
        try:
            temporary_path.replace(output_path)
        except PermissionError:
            shutil.copyfile(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="Path to the reviewed .xlsx workbook")
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--output", type=Path, help="Optional output CSV (defaults to --candidates)")
    args = parser.parse_args()
    counts = import_reviewed_workbook(args.workbook, args.candidates, args.output)
    print(f"Imported decisions by page identity: {counts}")
    print("Extracted page text was preserved.")
    print("Source permission remains controlled by data/source_register.csv.")


if __name__ == "__main__":
    main()