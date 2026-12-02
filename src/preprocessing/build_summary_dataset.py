import csv
import json
import re
from collections import defaultdict
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "approved_pages.jsonl"
)

OUTPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "summarization"
    / "summary_candidates.csv"
)

# Create output folder automatically
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

MIN_WORDS = 180
MAX_WORDS = 450

SUMMARY_FIELDS = [
    "passage_id",
    "document_id",
    "source_file",
    "page_number",
    "passage_text",
    "word_count",
    "reference_summary",
    "verification_status",
]


def load_pages(input_file: Path = INPUT_FILE) -> dict[str, list[dict]]:
    grouped_pages: dict[str, list[dict]] = defaultdict(list)
    input_path = Path(input_file)
    if not input_path.exists():
        raise FileNotFoundError(f"Approved dataset not found: {input_path}")

    with open(input_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                page = json.loads(line)
                grouped_pages[page["document_id"]].append(page)
    return grouped_pages


def split_into_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def create_passages(
    document_id: str,
    pages: list[dict],
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
) -> list[dict]:
    """Create non-duplicate SLM-sized passages within a single document."""
    pages = sorted(pages, key=lambda page: int(page["page_number"]))
    passages: list[dict] = []
    seen_passages: set[str] = set()

    current_sentences: list[str] = []
    current_word_count = 0
    start_page: int | None = None
    end_page: int | None = None
    source_file = str(pages[0].get("source_file", "")) if pages else ""

    def _flush() -> None:
        nonlocal current_sentences, current_word_count, start_page, end_page
        if current_word_count < min_words:
            return
        passage_text = " ".join(current_sentences).strip()
        norm = re.sub(r"\s+", " ", passage_text).casefold()
        if norm not in seen_passages:
            seen_passages.add(norm)
            page_label = (
                str(start_page)
                if start_page == end_page
                else f"{start_page}-{end_page}"
            )
            passages.append({
                "document_id": document_id,
                "source_file": source_file,
                "page_number": page_label,
                "passage_text": passage_text,
                "word_count": current_word_count,
            })
        current_sentences = []
        current_word_count = 0
        start_page = None
        end_page = None

    for page in pages:
        page_number = int(page["page_number"])
        text = page.get("text", "")
        sentences = split_into_sentences(text)

        for sentence in sentences:
            sentence_words = len(sentence.split())
            if (
                current_word_count + sentence_words > max_words
                and current_word_count >= min_words
            ):
                _flush()

            if start_page is None:
                start_page = page_number
            current_sentences.append(sentence)
            current_word_count += sentence_words
            end_page = page_number

    _flush()
    return passages


def build_summary_candidates(
    input_file: Path = INPUT_FILE,
    output_file: Path = OUTPUT_FILE,
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
) -> list[dict]:
    grouped_pages = load_pages(input_file)
    all_passages: list[dict] = []

    for document_id, pages in sorted(grouped_pages.items()):
        passages = create_passages(document_id, pages, min_words=min_words, max_words=max_words)
        all_passages.extend(passages)
        print(f"{document_id}: {len(passages)} passages created")

    rows = []
    for index, passage in enumerate(all_passages, start=1):
        rows.append({
            "passage_id": f"SUM-{index:04d}",
            "document_id": passage["document_id"],
            "source_file": passage["source_file"],
            "page_number": passage["page_number"],
            "passage_text": passage["passage_text"],
            "word_count": passage["word_count"],
            "reference_summary": "",
            "verification_status": "PENDING",
        })

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def main() -> None:
    print("Starting summarisation dataset preparation...")
    rows = build_summary_candidates()
    print("\nSummarisation dataset generated successfully!")
    print("Total passages:", len(rows))
    print("Saved to:", OUTPUT_FILE)
    if not rows:
        print("WARNING: No passages met the minimum word count or no approved pages exist.")


if __name__ == "__main__":
    main()
