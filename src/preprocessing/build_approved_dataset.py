import csv
import json
import re
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.preprocessing.clean_text import printable_ratio
from src.scope import scope_exclusion_reason

INPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "review_candidates.csv"
)

SOURCE_REGISTER_FILE = PROJECT_DIR / "data" / "source_register.csv"

OUTPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "approved_pages.jsonl"
)


def normalize_source_name(value: str) -> str:
    name = Path(value).stem
    name = re.sub(r"_review$", "", name, flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def _normalize_text_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def load_source_statuses(source_register_file: Path | str) -> dict[str, dict[str, str]]:
    statuses: dict[str, dict[str, str]] = {}
    with open(source_register_file, "r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            name = row.get("document_name", "").strip()
            if name:
                statuses[normalize_source_name(name)] = {
                    "source_name": row.get("source_name", "").strip(),
                    "document_name": name,
                    "document_type": row.get("document_type", "").strip(),
                    "review_status": row.get("review_status", "").strip().upper(),
                    "source_url": row.get("source_url", "").strip(),
                    "licence_or_terms": row.get("licence_or_terms", "").strip(),
                }
    return statuses


def build_approved_dataset(
    input_file=INPUT_FILE,
    output_path=OUTPUT_FILE,
    source_register_file=SOURCE_REGISTER_FILE,
):
    if not Path(input_file).exists():
        raise FileNotFoundError(f"Review candidates not found: {input_file}")
    if not Path(source_register_file).exists():
        raise FileNotFoundError(f"Source register not found: {source_register_file}")

    source_statuses = load_source_statuses(source_register_file)

    approved_count = 0
    pending_count = 0
    rejected_count = 0
    source_blocked_count = 0
    unregistered_count = 0
    scope_blocked_count = 0
    empty_skipped = 0
    duplicate_skipped = 0
    scope_review_rows = []
    seen_identities: set[tuple[str, str, int]] = set()
    seen_texts: set[str] = set()

    with open(
        input_file,
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file, open(
        output_path,
        "w",
        encoding="utf-8",
    ) as output_file:

        reader = csv.DictReader(csv_file)

        for row in reader:
            status = row.get("review_status", "").strip().upper()

            if status == "PENDING":
                pending_count += 1
                continue

            if status == "REJECTED":
                rejected_count += 1
                continue

            if status == "APPROVED":
                text = row.get("text", "")
                if not text.strip() or printable_ratio(text) < 0.8:
                    empty_skipped += 1
                    continue

                identity = (
                    row["document_id"].strip(),
                    row["source_file"].strip(),
                    int(row["page_number"]),
                )
                norm_text = _normalize_text_for_dedup(text)
                if identity in seen_identities or norm_text in seen_texts:
                    duplicate_skipped += 1
                    continue

                scope_reason = scope_exclusion_reason(text)
                if scope_reason:
                    scope_blocked_count += 1
                    scope_review_rows.append({
                        "document_id": row.get("document_id", ""),
                        "source_file": row.get("source_file", ""),
                        "page_number": row.get("page_number", ""),
                        "scope_flag": scope_reason,
                        "suggested_action": "MANUAL REVIEW; reject if prohibited material is present",
                    })
                    continue

                source_key = normalize_source_name(row.get("source_file", ""))
                source_record = source_statuses.get(source_key)
                if source_record is None:
                    unregistered_count += 1
                    continue
                terms = source_record["licence_or_terms"]
                terms_need_review = (
                    not terms
                    or re.search(r"\b(pending|verify|unverified|unknown|tbd)\b", terms, re.IGNORECASE)
                )
                if (
                    source_record["review_status"] != "APPROVED"
                    or not source_record["source_url"]
                    or terms_need_review
                ):
                    source_blocked_count += 1
                    continue

                seen_identities.add(identity)
                seen_texts.add(norm_text)

                record = {
                    "document_id": identity[0],
                    "source_name": source_record["source_name"] or source_record["document_name"],
                    "source_file": identity[1],
                    "page_number": identity[2],
                    "word_count": int(row.get("word_count") or len(text.split())),
                    "text": text,
                    "source_url": source_record["source_url"],
                    "approval_status": "APPROVED",
                }

                output_file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )
                approved_count += 1

            else:
                print(
                    "Unknown review status:",
                    status,
                    "Page:",
                    row.get("page_number"),
                )

    scope_review_path = Path(output_path).with_name("scope_review.csv")
    with scope_review_path.open("w", encoding="utf-8-sig", newline="") as scope_file:
        fields = ["document_id", "source_file", "page_number", "scope_flag", "suggested_action"]
        writer = csv.DictWriter(scope_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(scope_review_rows)

    print("\nDataset preparation completed!")
    print("Approved pages:", approved_count)
    print("Rejected pages:", rejected_count)
    print("Pending pages:", pending_count)
    print("Blocked by unapproved source:", source_blocked_count)
    print("Blocked by missing source registration:", unregistered_count)
    print("Blocked by assignment scope:", scope_blocked_count)
    print("Skipped empty/low-quality pages:", empty_skipped)
    print("Skipped duplicate pages:", duplicate_skipped)
    print("Scope hits for manual review:", scope_review_path)

    if pending_count:
        print("Warning: Some pages are still pending review.")

    print("Output:", output_path)
    return {
        "approved": approved_count,
        "pending": pending_count,
        "rejected": rejected_count,
        "source_blocked": source_blocked_count,
        "unregistered": unregistered_count,
        "scope_blocked": scope_blocked_count,
        "empty_skipped": empty_skipped,
        "duplicate_skipped": duplicate_skipped,
    }


def main():
    build_approved_dataset()


if __name__ == "__main__":
    main()
