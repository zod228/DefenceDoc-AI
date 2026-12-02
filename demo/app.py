"""Command-line demo for the offline Defence document assistant."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
	sys.path.insert(0, str(PROJECT_DIR))

from src.acronym.acronym_expander import expand_text
from src.assistant_core import (
	ACRONYM_FILE,
	APPROVED_PAGES_FILE,
	answer_question,
	load_pages,
	load_verified_acronyms,
)
from src.summarizer.summarizer import summarize_document
from src.slm import LocalSLM, SLMUnavailableError


def _read_pages() -> list[dict]:
	try:
		pages = load_pages()
	except (FileNotFoundError, ValueError) as error:
		raise SystemExit(f"Cannot load approved corpus: {error}") from error
	if not pages:
		raise SystemExit(
			"No approved pages are available. Review data/source_register.csv and "
			"data/processed/review_candidates.csv, then run "
			"python src/preprocessing/build_approved_dataset.py."
		)
	return pages


def show_status() -> None:
	pages = load_pages() if APPROVED_PAGES_FILE.exists() else []
	documents = sorted({str(page["document_id"]) for page in pages})
	approved_acronym_count = 0
	if ACRONYM_FILE.exists():
		with ACRONYM_FILE.open("r", encoding="utf-8-sig", newline="") as source:
			approved_acronym_count = sum(
				(
					row.get("review_status")
					or row.get("verification_status")
					or ""
				).strip().upper() == "APPROVED"
				and bool(row.get("full_form", "").strip())
				for row in csv.DictReader(source)
			)
	print(f"Approved pages: {len(pages)}")
	print(f"Approved documents: {len(documents)}")
	print(f"Verified acronym entries: {approved_acronym_count}")
	if not pages:
		print("Status: data review is required before document assistance is enabled.")


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Offline Defence document assistant")
	commands = parser.add_subparsers(dest="command", required=True)

	commands.add_parser("status", help="Show approved corpus readiness")

	ask_parser = commands.add_parser("ask", help="Answer from approved documents")
	ask_parser.add_argument("question", help="Question to search in the approved corpus")

	summary_parser = commands.add_parser("summarize", help="Extract a source-grounded summary")
	summary_parser.add_argument("document_id", help="Exact approved document_id")
	summary_parser.add_argument("--sentences", type=int, default=5)

	slm_ask_parser = commands.add_parser("slm-ask", help="Answer with a local SLM grounded in approved evidence")
	slm_ask_parser.add_argument("question", help="Question to answer from approved documents")
	slm_ask_parser.add_argument("--model-dir", type=Path, required=True, help="Local base model directory")
	slm_ask_parser.add_argument("--adapter-dir", type=Path, help="Optional local LoRA adapter directory")
	slm_ask_parser.add_argument("--quantization", choices=["4bit", "8bit"], help="Optional CUDA bitsandbytes quantization")

	slm_summary_parser = commands.add_parser("slm-summarize", help="Summarize approved content with a local SLM")
	slm_summary_parser.add_argument("document_id", help="Exact approved document_id")
	slm_summary_parser.add_argument("--model-dir", type=Path, required=True, help="Local base model directory")
	slm_summary_parser.add_argument("--adapter-dir", type=Path, help="Optional local LoRA adapter directory")
	slm_summary_parser.add_argument("--max-words", type=int, default=120)
	slm_summary_parser.add_argument("--quantization", choices=["4bit", "8bit"], help="Optional CUDA bitsandbytes quantization")

	acronym_parser = commands.add_parser("acronyms", help="Expand verified acronyms in text")
	acronym_parser.add_argument("text", help="Text containing procurement acronyms")

	slm_acronym_parser = commands.add_parser("slm-acronyms", help="Explain verified acronyms with a local SLM")
	slm_acronym_parser.add_argument("text", help="Sentence containing procurement acronyms")
	slm_acronym_parser.add_argument("--model-dir", type=Path, required=True, help="Local base model directory")
	slm_acronym_parser.add_argument("--adapter-dir", type=Path, help="Optional local LoRA adapter directory")
	slm_acronym_parser.add_argument("--quantization", choices=["4bit", "8bit"], help="Optional CUDA bitsandbytes quantization")
	return parser


def main() -> None:
	args = build_parser().parse_args()
	if args.command == "status":
		show_status()
		return
	if args.command == "acronyms":
		matches = expand_text(args.text)
		if not matches:
			print("No verified acronym expansions found.")
			return
		for item in matches:
			detail = f" ({item['contextual_meaning']})" if item["contextual_meaning"] else ""
			print(f"{item['acronym']}: {item['full_form']}{detail}")
		return
	if args.command == "slm-acronyms":
		approved = load_verified_acronyms()
		try:
			model = LocalSLM(
				args.model_dir,
				adapter_dir=args.adapter_dir,
				quantization=args.quantization,
			)
		except SLMUnavailableError as error:
			raise SystemExit(str(error)) from error
		print(model.explain_acronyms(args.text, approved))
		return

	pages = _read_pages()
	if args.command in {"slm-ask", "slm-summarize"}:
		try:
			model = LocalSLM(
				args.model_dir,
				adapter_dir=args.adapter_dir,
				quantization=args.quantization,
			)
		except SLMUnavailableError as error:
			raise SystemExit(str(error)) from error
		if args.command == "slm-ask":
			response = model.answer(args.question, pages)
		else:
			selected_pages = [page for page in pages if page["document_id"] == args.document_id]
			if not selected_pages:
				raise SystemExit(f"No approved pages found for document_id: {args.document_id}")
			response = model.summarize(selected_pages, max_words=args.max_words)
		print(response.answer)
		return
	if args.command == "ask":
		response = answer_question(args.question, pages)
		print(response.answer)
		return
	selected_pages = [page for page in pages if page["document_id"] == args.document_id]
	if not selected_pages:
		raise SystemExit(f"No approved pages found for document_id: {args.document_id}")
	response = summarize_document(selected_pages, max_sentences=args.sentences)
	print(response.answer)


if __name__ == "__main__":
	main()
