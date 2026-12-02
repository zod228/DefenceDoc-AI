import csv
import json
import re
from collections import defaultdict
from pathlib import Path

# Get the main project directory
PROJECT_DIR = Path(__file__).resolve().parents[2]

# Input: approved pages from Stage 3
INPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "approved_pages.jsonl"
)

# Output: acronym candidate CSV
OUTPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "acronym"
    / "acronym_candidates.csv"
)

# Automatically create the output folder
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# Ignore common words that may look like acronyms
IGNORE_WORDS = {
    "THE", "AND", "FOR", "WITH", "FROM",
    "THIS", "THAT", "ARE", "WAS", "NOT",
    "PDF", "PAGE", "ANNEX", "FIG", "TABLE",
}

TARGET_PROCUREMENT_ACRONYMS = {
    "AoN", "GSQR", "QR", "ToT", "L1", "RFP",
    "CNC", "DAC", "DPP", "DAP", "OFT", "NCNC",
}

ACRONYM_FIELDS = [
    "acronym",
    "full_form",
    "contextual_meaning",
    "document_context",
    "civilian_meaning",
    "disambiguation_notes",
    "document_id",
    "source_file",
    "page_number",
    "verification_source",
    "review_status",
]


def load_approved_pages(input_file: Path = INPUT_FILE) -> list[dict]:
    """Load approved pages from the JSONL file."""
    pages = []
    input_path = Path(input_file)
    if not input_path.exists():
        raise FileNotFoundError(f"Approved dataset not found: {input_path}")

    with open(input_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                pages.append(json.loads(line))
    return pages


def find_acronyms(text: str) -> list[tuple[str, str]]:
    """Find candidate procurement acronyms in text; requires manual verification."""
    # Matches uppercase acronyms (2-10), mixed-case like AoN/ToT, and alphanumeric like L1.
    pattern = r"\b(?:[A-Z]{2,10}|[A-Z][a-z][A-Z]{1,8}|[A-Z]\d{1,2})\b"
    matches = re.finditer(pattern, text)
    results = []

    for match in matches:
        term = match.group()
        if term.upper() in IGNORE_WORDS:
            continue

        start = max(0, match.start() - 120)
        end = min(len(text), match.end() + 120)
        context = re.sub(r"\s+", " ", text[start:end]).strip()
        results.append((term, context))

    return results


def build_acronym_candidates(
    input_file: Path = INPUT_FILE,
    output_file: Path = OUTPUT_FILE,
) -> list[dict]:
    """Extract unverified acronym candidates from approved pages."""
    pages = load_approved_pages(input_file)
    candidates: dict[str, list[dict]] = defaultdict(list)

    for page in pages:
        text = page.get("text", "")
        for term, context in find_acronyms(text):
            candidates[term].append({
                "document_id": page["document_id"],
                "source_file": page.get("source_file", ""),
                "page_number": page["page_number"],
                "context": context,
            })

    rows = []
    for term, occurrences in sorted(candidates.items()):
        example = occurrences[0]
        note = (
            "Priority defence-procurement term; verify defence vs. civilian meaning."
            if term in TARGET_PROCUREMENT_ACRONYMS
            else ""
        )
        rows.append({
            "acronym": term,
            "full_form": "",
            "contextual_meaning": "",
            "document_context": example["context"],
            "civilian_meaning": "",
            "disambiguation_notes": note,
            "document_id": example["document_id"],
            "source_file": example["source_file"],
            "page_number": example["page_number"],
            "verification_source": "",
            "review_status": "PENDING",
        })

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=ACRONYM_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def main() -> None:
    print("Starting acronym dataset preparation...")
    rows = build_acronym_candidates()
    print("\nAcronym dataset generated successfully!")
    print("Total unique candidates:", len(rows))
    print("Output file:", OUTPUT_FILE)
    if not rows:
        print("WARNING: No approved pages available; acronym_candidates.csv has 0 rows.")
    else:
        print("\nNext step: Open the CSV and manually verify each acronym.")


if __name__ == "__main__":
    main()
