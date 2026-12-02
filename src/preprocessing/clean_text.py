import re
import csv
from collections import Counter
from pathlib import Path

# Find the main project folder
PROJECT_DIR = Path(__file__).resolve().parents[2]

# Input folder: extracted text from Stage 2
INPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "extracted_review"
)

# Output folder for cleaned review data
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "review_candidates.csv"


def repair_hyphenated_line_breaks(text: str) -> str:
    """Rejoin alphabetic words split across line breaks without altering technical codes."""
    return re.sub(r"([A-Za-z]{2,})-\n([a-z]{2,})", r"\1\2", text)


def printable_ratio(text: str) -> float:
    """Return fraction of non-whitespace characters that are printable."""
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return 0.0
    printable = sum(1 for ch in chars if ch.isprintable())
    return printable / len(chars)


def identify_repeated_headers_footers(pages: list[tuple[int, str]], min_fraction: float = 0.4) -> set[str]:
    """Identify short edge lines repeated across many pages as likely headers/footers."""
    if len(pages) < 5:
        return set()
    edge_counts: Counter[str] = Counter()
    for _, page_text in pages:
        lines = [line.strip() for line in page_text.splitlines() if line.strip()]
        if not lines:
            continue
        candidates = {lines[0], lines[-1]}
        for candidate in candidates:
            if len(candidate) <= 80:
                edge_counts[candidate] += 1
    threshold = max(3, int(len(pages) * min_fraction))
    return {line for line, count in edge_counts.items() if count >= threshold}


def strip_headers_footers(text: str, boilerplate: set[str]) -> str:
    """Remove identified repeated header/footer lines while preserving body content."""
    if not boilerplate:
        return text
    lines = text.splitlines()
    if lines and lines[0].strip() in boilerplate:
        lines = lines[1:]
    if lines and lines[-1].strip() in boilerplate:
        lines = lines[:-1]
    return "\n".join(lines).strip()


def clean_text(text: str) -> str:
    """Clean formatting without changing technical terms, figures, dates, or meaning."""
    # Normalise line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove unusual null characters
    text = text.replace("\x00", "")

    # Repair soft hyphenation across line breaks
    text = repair_hyphenated_line_breaks(text)

    # Remove excessive spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Reduce excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def split_pages(document_text: str) -> list[tuple[int, str]]:
    """Split extracted text using the page markers created by Stage 2 extractor."""
    pattern = r"--- PAGE (\d+) ---"
    parts = re.split(pattern, document_text)

    raw_pages: list[tuple[int, str]] = []
    for i in range(1, len(parts), 2):
        page_number = int(parts[i])
        page_text = parts[i + 1]
        cleaned = clean_text(page_text)
        if cleaned and printable_ratio(cleaned) >= 0.8:
            raw_pages.append((page_number, cleaned))

    boilerplate = identify_repeated_headers_footers(raw_pages)
    pages: list[tuple[int, str]] = []
    for page_number, page_text in raw_pages:
        stripped = strip_headers_footers(page_text, boilerplate)
        if stripped:
            pages.append((page_number, stripped))
    return pages


def main() -> None:
    review_rows = []
    text_files = sorted(INPUT_DIR.glob("*_review.txt"))

    if not text_files:
        print("No extracted review files found!")
        print("Check the folder:", INPUT_DIR)
        return

    for file_path in text_files:
        print("\nProcessing:", file_path.name)
        document_text = file_path.read_text(encoding="utf-8")
        pages = split_pages(document_text)

        for page_number, page_text in pages:
            review_rows.append({
                "document_id": file_path.stem,
                "source_file": file_path.name,
                "page_number": page_number,
                "word_count": len(page_text.split()),
                "text": page_text,
                "review_status": "PENDING",
                "exclusion_reason": "",
            })

        print("Pages extracted:", len(pages))

    fieldnames = [
        "document_id",
        "source_file",
        "page_number",
        "word_count",
        "text",
        "review_status",
        "exclusion_reason",
    ]

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(review_rows)

    print("\nCleaning completed!")
    print("Total pages:", len(review_rows))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
