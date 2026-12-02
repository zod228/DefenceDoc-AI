import sys
from pathlib import Path
from typing import Any

import pymupdf

# Project directories
PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.preprocessing.clean_text import clean_text

RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = RAW_DIR / "extracted_review"

# Create output folder if it does not exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_pdf_pages(
    pdf_source: Path | bytes,
    document_id: str | None = None,
) -> dict[str, Any]:
    """Extract text page-by-page from a PDF path or raw bytes without modifying the corpus."""
    pages: list[dict[str, Any]] = []
    empty_pages: list[int] = []
    errors: list[str] = []
    total_images = 0

    try:
        if isinstance(pdf_source, (bytes, bytearray)):
            doc_id = document_id or "uploaded_document"
            document = pymupdf.open(stream=bytes(pdf_source), filetype="pdf")
        else:
            pdf_path = Path(pdf_source)
            doc_id = document_id or pdf_path.stem
            if not pdf_path.is_file():
                return {
                    "document_id": doc_id,
                    "total_pages": 0,
                    "total_images": 0,
                    "likely_scanned": False,
                    "pages": [],
                    "empty_pages": [],
                    "errors": [f"PDF file not found: {pdf_path}"],
                }
            document = pymupdf.open(pdf_path)
    except Exception as error:
        return {
            "document_id": document_id or "invalid_pdf",
            "total_pages": 0,
            "total_images": 0,
            "likely_scanned": False,
            "pages": [],
            "empty_pages": [],
            "errors": [f"Failed to open PDF: {error}"],
        }

    total_pages = len(document)
    try:
        for page_number, page in enumerate(document, start=1):
            try:
                total_images += len(page.get_images())
                raw_text = page.get_text("text")
            except Exception as error:
                errors.append(f"Page {page_number}: extraction error ({error})")
                continue
            cleaned = clean_text(raw_text)
            if not cleaned:
                empty_pages.append(page_number)
                continue
            pages.append({
                "document_id": doc_id,
                "source_file": f"{doc_id}.pdf",
                "page_number": page_number,
                "word_count": len(cleaned.split()),
                "text": cleaned,
            })
    finally:
        document.close()

    likely_scanned = total_pages > 0 and len(pages) == 0 and total_images > 0
    if likely_scanned:
        errors.append(
            f"No selectable text found across {total_pages} pages ({total_images} embedded images). "
            "This PDF appears to be scanned/image-only and requires OCR."
        )

    return {
        "document_id": doc_id,
        "total_pages": total_pages,
        "total_images": total_images,
        "likely_scanned": likely_scanned,
        "pages": pages,
        "empty_pages": empty_pages,
        "errors": errors,
    }


def extract_pdf(pdf_path: Path | str) -> None:
    pdf_path = Path(pdf_path)
    document = pymupdf.open(pdf_path)
    extracted_text = []
    total_images = 0

    try:
        print("File:", pdf_path.name)
        print("Total pages:", len(document))

        for page_number, page in enumerate(document, start=1):
            total_images += len(page.get_images())
            text = page.get_text("text")
            if text.strip():
                extracted_text.append(f"\n--- PAGE {page_number} ---\n{text}")
    finally:
        document.close()

    output_file = OUTPUT_DIR / (pdf_path.stem + "_review.txt")
    output_file.write_text("\n".join(extracted_text), encoding="utf-8")

    print("Text pages extracted:", len(extracted_text))
    if not extracted_text and total_images > 0:
        print(
            f"WARNING: 0 selectable text pages found ({total_images} embedded images). "
            "PDF appears scanned/image-only; OCR is required."
        )
    print("Extraction completed!")
    print("Saved at:", output_file)


if __name__ == "__main__":
    pdf_files = list(RAW_DIR.glob("*.pdf"))
    if not pdf_files:
        print("No PDF files found in data/raw/")
    else:
        for pdf in pdf_files:
            extract_pdf(pdf)
