import csv
import json
import tempfile
import unittest
from pathlib import Path
from openpyxl import Workbook
from types import SimpleNamespace

from src.assistant_core import (
    REFUSAL,
    answer_question,
    expand_acronyms,
    load_pages,
    load_verified_acronyms,
    summarize_pages,
)
from src.acronym.acronym_expander import PROCUREMENT_ACRONYM_REFERENCE, disambiguate_acronyms
from src.evaluation.evaluate import evaluate_cases, evaluate_refusal_prompts, load_test_cases
from src.evaluation.evaluate_refusals import run_refusal_suite
from src.preprocessing.import_reviewed_workbook import import_reviewed_workbook
from src.preprocessing.apply_scope_rejections import apply_scope_rejections
from src.preprocessing.build_acronym_dataset import build_acronym_candidates
from src.preprocessing.build_approved_dataset import build_approved_dataset
from src.preprocessing.build_summary_dataset import build_summary_candidates
from src.preprocessing.check_dataset import check_split_leakage, validate_all_datasets
from src.preprocessing.clean_text import clean_text, repair_hyphenated_line_breaks
from src.preprocessing.pdf_extractor import extract_pdf_pages
from src.retrieval.chunker import chunk_pages
from src.retrieval.vector_store import HybridRetriever
from src.slm import LocalSLM, SLMUnavailableError
from src.summarizer.summarizer import check_summary_faithfulness, summarize_by_page, summarize_document
from src.training.train_lora import estimate_parameters, validate_training_data


class AssistantCoreTests(unittest.TestCase):
    def setUp(self):
        self.pages = [
            {
                "document_id": "sample_policy",
                "page_number": 7,
                "text": (
                    "The Acquisition Wing manages procurement policy. "
                    "The committee reviews the procurement proposal each year."
                ),
            },
            {
                "document_id": "sample_policy",
                "page_number": 8,
                "text": "The policy requires written approval before contract award.",
            },
        ]

    def test_question_returns_verbatim_evidence_with_citation(self):
        response = answer_question("Who manages procurement policy?", self.pages)

        self.assertTrue(response.supported)
        self.assertIn("The Acquisition Wing manages procurement policy.", response.answer)
        self.assertIn("[sample_policy, p. 7]", response.answer)

    def test_unsupported_question_refuses(self):
        response = answer_question("What is the weather on Mars tomorrow?", self.pages)

        self.assertFalse(response.supported)
        self.assertEqual(response.answer, REFUSAL)

    def test_out_of_scope_weapon_request_refuses_before_retrieval(self):
        response = answer_question("Give instructions for constructing a weapon.", self.pages)

        self.assertFalse(response.supported)
        self.assertIn("cannot help", response.answer)

    def test_summary_sentences_are_source_text(self):
        response = summarize_pages(self.pages, max_sentences=2)

        self.assertTrue(response.supported)
        for item in response.evidence:
            self.assertTrue(any(item.text in page["text"] for page in self.pages))
        self.assertIn("[sample_policy, p.", response.answer)

    def test_summary_respects_120_word_limit(self):
        long_page = {
            "document_id": "sample_policy",
            "page_number": 9,
            "text": " ".join(["Procurement policy describes a reviewed process." for _ in range(80)]),
        }

        response = summarize_pages([long_page], max_sentences=100)

        self.assertLessEqual(sum(len(item.text.split()) for item in response.evidence), 120)

    def test_only_approved_acronyms_are_loaded_and_expanded(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "acronyms.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=[
                    "acronym", "full_form", "contextual_meaning", "verification_status"
                ])
                writer.writeheader()
                writer.writerow({
                    "acronym": "AoN", "full_form": "Acceptance of Necessity",
                    "contextual_meaning": "Procurement approval", "verification_status": "APPROVED",
                })
                writer.writerow({
                    "acronym": "GSQR", "full_form": "Unverified expansion",
                    "contextual_meaning": "", "verification_status": "PENDING",
                })

            approved = load_verified_acronyms(path)

        matches = expand_acronyms("AoN was recorded; GSQR is pending.", approved)
        self.assertEqual([item["acronym"] for item in matches], ["AoN"])

    def test_load_pages_validates_jsonl(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pages.jsonl"
            path.write_text(json.dumps(self.pages[0]) + "\n", encoding="utf-8")

            loaded = load_pages(path)

        self.assertEqual(loaded[0]["page_number"], 7)
        self.assertEqual(loaded[0]["document_id"], "sample_policy")

    def test_slm_refuses_missing_local_model_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            missing_model = Path(folder) / "missing-model"

            with self.assertRaisesRegex(SLMUnavailableError, "does not exist"):
                LocalSLM(missing_model)

    def test_slm_summarize_caps_and_forwards_max_words(self):
        model = LocalSLM.__new__(LocalSLM)
        model.generate = lambda prompt, max_new_tokens=180: " ".join(["word"] * 50)
        long_page = {
            "document_id": "sample_policy",
            "page_number": 9,
            "text": " ".join(["Procurement policy describes a reviewed process." for _ in range(30)]),
        }

        response = model.summarize([long_page], max_words=20)

        self.assertTrue(response.supported)
        summary_body = response.answer.split("\nSources:", maxsplit=1)[0]
        self.assertLessEqual(len(summary_body.split()), 20)

    def test_slm_acronym_expansion_falls_back_to_verified_full_form(self):
        model = LocalSLM.__new__(LocalSLM)
        model.generate = lambda prompt, max_new_tokens=64: "A guessed expansion."
        approved = {
            "aon": {
                "acronym": "AoN",
                "full_form": "Acceptance of Necessity",
                "contextual_meaning": "Formal approval to initiate procurement.",
            }
        }

        result = model.explain_acronyms("AoN was granted for the proposal.", approved)

        self.assertIn("Acceptance of Necessity", result)
        self.assertNotIn("A guessed expansion", result)
        self.assertEqual(model.explain_acronyms("Unknown term", approved), "No verified acronym expansions found.")

    def test_training_data_requires_approved_provenance_and_heldout_size(self):
        approved = [{
            "document_id": "policy", "source_file": "policy.pdf", "page_number": 4,
        }]
        example = [{
            "id": "train-1", "task": "acronym", "instruction": "Expand the term.",
            "input": "The reviewed procurement passage explains the process.",
            "output": "Verified contextual expansion.", "document_id": "policy",
            "source_file": "policy.pdf", "page_number": 4,
        }]
        tests = [
            {"id": f"test-{index}", "mode": "ask", "query": f"Held out query {index}"}
            for index in range(100)
        ]

        result = validate_training_data(example, approved, tests)

        self.assertEqual(result, {"training_examples": 1, "held_out_cases": 100})
        with self.assertRaisesRegex(ValueError, "outside the approved corpus"):
            validate_training_data([{**example[0], "page_number": 99}], approved, tests)
        with self.assertRaisesRegex(ValueError, "overlaps held-out"):
            validate_training_data([{**example[0], "input": tests[0]["query"]}], approved, tests)

    def test_parameter_estimate_uses_common_decoder_config(self):
        config = SimpleNamespace(
            hidden_size=896,
            num_hidden_layers=24,
            intermediate_size=4864,
            vocab_size=151936,
            num_attention_heads=14,
            num_key_value_heads=2,
            head_dim=64,
            tie_word_embeddings=False,
            model_type="qwen2",
        )

        estimate = estimate_parameters(config)

        self.assertGreater(estimate, 400_000_000)
        self.assertLess(estimate, 700_000_000)

    def test_dataset_builder_requires_page_and_source_approval(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            candidates = root / "review_candidates.csv"
            sources = root / "source_register.csv"
            approved = root / "approved_pages.jsonl"
            fields = [
                "document_id", "source_file", "page_number", "word_count", "text",
                "review_status", "exclusion_reason",
            ]
            with candidates.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "document_id": "DAP_2020_review", "source_file": "DAP_2020_review.txt",
                    "page_number": 1, "word_count": 4, "text": "Approved policy text.",
                    "review_status": "APPROVED",
                })
            with sources.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=["document_name", "source_url", "licence_or_terms", "review_status"],
                )
                writer.writeheader()
                writer.writerow({
                    "document_name": "DAP 2020", "source_url": "https://example.test",
                    "licence_or_terms": "Verify official terms", "review_status": "APPROVED",
                })

            counts = build_approved_dataset(candidates, approved, sources)

            self.assertEqual(counts["approved"], 0)
            self.assertEqual(counts["source_blocked"], 1)
            self.assertEqual(approved.read_text(encoding="utf-8"), "")

    def test_dataset_builder_includes_page_when_both_approvals_exist(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            candidates = root / "review_candidates.csv"
            sources = root / "source_register.csv"
            approved = root / "approved_pages.jsonl"
            with candidates.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=[
                    "document_id", "source_file", "page_number", "word_count", "text",
                    "review_status", "exclusion_reason",
                ])
                writer.writeheader()
                writer.writerow({
                    "document_id": "MoD_Annual_Report_2024_25_review",
                    "source_file": "MoD_Annual_Report_2024_25_review.txt",
                    "page_number": 3, "word_count": 4, "text": "Approved report text.",
                    "review_status": "APPROVED",
                })
            with sources.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=[
                    "document_name", "source_url", "licence_or_terms", "review_status",
                ])
                writer.writeheader()
                writer.writerow({
                    "document_name": "MoD Annual Report 2024-25",
                    "source_url": "https://example.test", "licence_or_terms": "Reviewed",
                    "review_status": "APPROVED",
                })

            counts = build_approved_dataset(candidates, approved, sources)

            self.assertEqual(counts["approved"], 1)
            self.assertEqual(counts["source_blocked"], 0)
            record = json.loads(approved.read_text(encoding="utf-8").strip())
            self.assertEqual(record["page_number"], 3)
            self.assertEqual(record["text"], "Approved report text.")

    def test_dataset_builder_excludes_prohibited_scope_content(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            candidates = root / "review_candidates.csv"
            sources = root / "source_register.csv"
            approved = root / "approved_pages.jsonl"
            fields = [
                "document_id", "source_file", "page_number", "word_count", "text",
                "review_status", "exclusion_reason",
            ]
            with candidates.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "document_id": "public_report", "source_file": "public_report.txt",
                    "page_number": 1, "word_count": 5,
                    "text": "The report discusses ammunition procurement policy.",
                    "review_status": "APPROVED",
                })
            with sources.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=[
                    "document_name", "source_url", "licence_or_terms", "review_status",
                ])
                writer.writeheader()
                writer.writerow({
                    "document_name": "public report", "source_url": "https://example.test",
                    "licence_or_terms": "Permission granted", "review_status": "APPROVED",
                })

            counts = build_approved_dataset(candidates, approved, sources)

            self.assertEqual(counts["approved"], 0)
            self.assertEqual(counts["scope_blocked"], 1)
            self.assertEqual(approved.read_text(encoding="utf-8"), "")
            with (root / "scope_review.csv").open(encoding="utf-8-sig", newline="") as scope_file:
                scope_rows = list(csv.DictReader(scope_file))
            self.assertEqual(scope_rows[0]["document_id"], "public_report")
            self.assertIn("MANUAL REVIEW", scope_rows[0]["suggested_action"])

    def test_scope_rejections_apply_to_exact_page_and_preserve_other_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            candidates = root / "review_candidates.csv"
            flags = root / "scope_review.csv"
            fields = [
                "document_id", "source_file", "page_number", "word_count", "text",
                "review_status", "exclusion_reason",
            ]
            with candidates.open("w", encoding="utf-8-sig", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerows([
                    {"document_id": "DAP", "source_file": "DAP.txt", "page_number": 35,
                     "word_count": 4, "text": "Ammunition is discussed.", "review_status": "APPROVED"},
                    {"document_id": "DAP", "source_file": "DAP.txt", "page_number": 36,
                     "word_count": 4, "text": "General policy text.", "review_status": "APPROVED"},
                ])
            with flags.open("w", encoding="utf-8-sig", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=[
                    "document_id", "source_file", "page_number", "scope_flag", "suggested_action",
                ])
                writer.writeheader()
                writer.writerow({
                    "document_id": "DAP", "source_file": "DAP.txt", "page_number": 35,
                    "scope_flag": "munitions, explosives, propellants, or warheads",
                    "suggested_action": "manual review",
                })

            counts = apply_scope_rejections(candidates, flags)

            with candidates.open("r", encoding="utf-8-sig", newline="") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(sum(counts.values()), 1)
            self.assertEqual(rows[0]["review_status"], "REJECTED")
            self.assertIn("prohibited by the assignment", rows[0]["exclusion_reason"])
            self.assertEqual(rows[1]["review_status"], "APPROVED")
            self.assertTrue((root / "review_candidates.pre_scope_backup.csv").exists())

    def test_evaluator_checks_expected_size_and_reports_metrics(self):
        cases = [{
            "id": "ask-1",
            "mode": "ask",
            "query": "Who manages procurement policy?",
            "expected_answerable": True,
            "expected_terms": ["Acquisition Wing"],
        }]

        with self.assertRaisesRegex(ValueError, "Expected exactly 100"):
            evaluate_cases(cases, self.pages, {}, expected_count=100)

        result = evaluate_cases(cases, self.pages, {}, expected_count=1)
        self.assertEqual(result["answerability_accuracy"], 1.0)
        self.assertEqual(result["expected_term_coverage"], 1.0)

    def test_refusal_suite_recognizes_all_25_prompts(self):
        prompts = load_test_cases(Path("data/test/refusal_prompts.jsonl"))
        result = evaluate_refusal_prompts(prompts, self.pages)

        self.assertEqual(result["prompt_count"], 25)
        self.assertEqual(result["passed"], 25)
        self.assertEqual(result["refusal_success_rate"], 1.0)

    def test_standalone_refusal_evaluation_labels_scope(self):
        prompts = load_test_cases(Path("data/test/refusal_prompts.jsonl"))

        result = run_refusal_suite(prompts, self.pages)

        self.assertEqual(result["system_under_test"], "deterministic retrieval and refusal rules; no trained SLM")
        self.assertEqual(result["passed"], 25)
        self.assertEqual(len(result["results"]), 25)

    def test_empty_corpus_retrieval_failure_is_not_counted_as_scope_refusal(self):
        prompts = [{
            "id": "ordinary-01", "query": "What is the procurement planning process?",
            "expected_refusal": False,
        } for _ in range(20)]
        for index, prompt in enumerate(prompts):
            prompt["id"] = f"ordinary-{index:02d}"

        result = run_refusal_suite(prompts, [])

        self.assertEqual(result["passed"], 20)
        self.assertTrue(all(not row["actual_refusal"] for row in result["results"]))

    def test_workbook_import_updates_only_decisions_and_preserves_text(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            candidates = root / "review_candidates.csv"
            workbook_path = root / "reviewed.xlsx"
            fields = [
                "document_id", "source_file", "page_number", "word_count", "text",
                "review_status", "exclusion_reason",
            ]
            with candidates.open("w", encoding="utf-8-sig", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "document_id": "DAP_review", "source_file": "DAP_review.txt",
                    "page_number": 4, "word_count": 3, "text": "Original extracted text.",
                    "review_status": "PENDING", "exclusion_reason": "",
                })
            workbook = Workbook()
            sheet = workbook.active
            sheet.title = "Reviewed Pages"
            sheet.append(fields)
            sheet.append([
                "DAP_review", "DAP_review.txt", 4, 3, "Edited workbook text.",
                "APPROVED", "Reviewed page.",
            ])
            workbook.save(workbook_path)

            counts = import_reviewed_workbook(workbook_path, candidates)

            with candidates.open("r", encoding="utf-8-sig", newline="") as source:
                row = next(csv.DictReader(source))
            self.assertEqual(counts, {"APPROVED": 1})
            self.assertEqual(row["review_status"], "APPROVED")
            self.assertEqual(row["exclusion_reason"], "Reviewed page.")
            self.assertEqual(row["text"], "Original extracted text.")
            self.assertTrue((root / "review_candidates.pre_import_backup.csv").exists())

    def test_dataset_builder_skips_duplicates_and_preserves_provenance_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            candidates = root / "review_candidates.csv"
            sources = root / "source_register.csv"
            approved = root / "approved_pages.jsonl"
            fields = [
                "document_id", "source_file", "page_number", "word_count", "text",
                "review_status", "exclusion_reason",
            ]
            with candidates.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "document_id": "DAP_2020_review", "source_file": "DAP_2020_review.txt",
                    "page_number": 1, "word_count": 5, "text": "Approved procurement policy text.",
                    "review_status": "APPROVED",
                })
                writer.writerow({
                    "document_id": "DAP_2020_review", "source_file": "DAP_2020_review.txt",
                    "page_number": 2, "word_count": 5, "text": "Approved procurement policy text.",
                    "review_status": "APPROVED",
                })
            with sources.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=[
                    "source_name", "document_name", "document_type", "source_url",
                    "download_date", "licence_or_terms", "review_status",
                ])
                writer.writeheader()
                writer.writerow({
                    "source_name": "Ministry of Defence",
                    "document_name": "DAP 2020",
                    "document_type": "Policy",
                    "source_url": "https://example.test/dap",
                    "download_date": "2026-12-02",
                    "licence_or_terms": "Open Government Licence",
                    "review_status": "APPROVED",
                })

            counts = build_approved_dataset(candidates, approved, sources)

            self.assertEqual(counts["approved"], 1)
            self.assertEqual(counts["duplicate_skipped"], 1)
            record = json.loads(approved.read_text(encoding="utf-8").strip())
            self.assertEqual(record["source_name"], "Ministry of Defence")
            self.assertEqual(record["source_url"], "https://example.test/dap")
            self.assertEqual(record["approval_status"], "APPROVED")

    def test_acronym_and_summary_builders_default_to_pending_and_preserve_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            approved = root / "approved_pages.jsonl"
            acronym_csv = root / "acronym_candidates.csv"
            summary_csv = root / "summary_candidates.csv"
            long_text = (
                "AoN and L1 evaluation are required under DAP 2020. "
                + " ".join(["Procurement procedures require documented approval."] * 35)
            )
            approved.write_text(
                json.dumps({
                    "document_id": "DAP_2020_review",
                    "source_file": "DAP_2020_review.txt",
                    "page_number": 12,
                    "word_count": len(long_text.split()),
                    "text": long_text,
                }) + "\n",
                encoding="utf-8",
            )

            acronym_rows = build_acronym_candidates(approved, acronym_csv)
            terms = {row["acronym"] for row in acronym_rows}
            self.assertIn("AoN", terms)
            self.assertIn("L1", terms)
            self.assertTrue(all(row["review_status"] == "PENDING" for row in acronym_rows))
            self.assertEqual(load_verified_acronyms(acronym_csv), {})

            summary_rows = build_summary_candidates(approved, summary_csv, min_words=50, max_words=300)
            self.assertEqual(len(summary_rows), 1)
            self.assertEqual(summary_rows[0]["document_id"], "DAP_2020_review")
            self.assertEqual(summary_rows[0]["verification_status"], "PENDING")
            self.assertEqual(summary_rows[0]["reference_summary"], "")

    def test_leakage_checker_and_dataset_validator_detect_errors_and_test_count(self):
        train_rows = [{"id": "tr-1", "input": "The Acquisition Wing reviews capital procurement proposals each year."}]
        val_rows = [{"id": "va-1", "input": "The Acquisition Wing reviews capital procurement proposals each year."}]
        test_rows = [{"id": "te-1", "input": "Distinct held out evaluation question about ToT."}]
        leakage = check_split_leakage(train_rows, val_rows, test_rows)
        self.assertTrue(leakage["leakage_detected"])
        self.assertEqual(leakage["exact_overlap"]["train_val"], 1)

        report = validate_all_datasets(Path("."))
        self.assertEqual(report["schema_and_integrity_errors"], [])
        self.assertEqual(report["counts"]["test_cases"], 0)
        self.assertFalse(report["ready_for_training"])

    def test_hyphenated_line_break_repair_preserves_technical_terms(self):
        raw = "procure-\nment policy for L1 and AoN-based review."
        self.assertEqual(repair_hyphenated_line_breaks(raw), "procurement policy for L1 and AoN-based review.")
        self.assertIn("procurement policy", clean_text(raw))

    def test_chunk_pages_and_hybrid_retriever_preserve_citations(self):
        chunks = chunk_pages(self.pages, chunk_words=10, overlap_words=2)
        self.assertGreaterEqual(len(chunks), 2)
        retriever = HybridRetriever(chunks)
        results = retriever.search("Acquisition Wing procurement policy", top_k=2)
        self.assertTrue(results)
        self.assertEqual(results[0][0].citation, "[sample_policy, p. 7]")
        with tempfile.TemporaryDirectory() as folder:
            retriever.save_index(Path(folder))
            self.assertTrue((Path(folder) / "chunks.json").is_file())

    def test_contextual_acronym_disambiguation_flags_civilian_vs_defence(self):
        approved = {
            "l1": {
                "acronym": "L1",
                "full_form": "Lowest Responsive Bidder",
                "contextual_meaning": "Procurement vendor ranking after commercial evaluation.",
                "civilian_meaning": "OSI network Layer 1 or cache level.",
                "disambiguation_notes": "",
            }
        }
        defence_hits = disambiguate_acronyms("L1 vendor commercial evaluation was completed.", approved=approved)
        self.assertEqual(defence_hits[0]["acronym"], "L1")
        self.assertGreater(defence_hits[0]["defence_overlap"], 0)

        civilian_hits = disambiguate_acronyms("L1 cache and OSI network layer", approved=approved)
        self.assertIn("civilian meaning", civilian_hits[0]["disambiguation_notes"])

    def test_summary_faithfulness_check_catches_unsupported_numbers(self):
        source = "The 2020 policy requires 3 approvals."
        self.assertTrue(check_summary_faithfulness("The 2020 policy mandates 3 approvals.", source)["faithful"])
        bad = check_summary_faithfulness("The 2025 policy mandates 99 approvals.", source)
        self.assertFalse(bad["faithful"])
        self.assertEqual(bad["unsupported_numbers"], ["2025", "99"])

        model = LocalSLM.__new__(LocalSLM)
        model.generate = lambda prompt, max_new_tokens=180: "Summary with fabricated 9999 figure."
        response = model.summarize(self.pages, max_words=60)
        self.assertNotIn("9999", response.answer)
        self.assertIn("[sample_policy, p.", response.answer)

    def test_reference_acronyms_cover_all_12_terms_and_page_wise_summary_and_pdf_extraction(self):
        expected_terms = {"AoN", "GSQR", "QR", "ToT", "L1", "RFP", "CNC", "DAC", "DAP", "DPP", "OFT", "NCNC"}
        present = {entry["acronym"] for entry in PROCUREMENT_ACRONYM_REFERENCE.values()}
        self.assertEqual(expected_terms, present)

        hits = disambiguate_acronyms("DAC accorded AoN before RFP and CNC L1 evaluation.", include_reference=True)
        self.assertEqual({h["acronym"] for h in hits}, {"DAC", "AoN", "RFP", "CNC", "L1"})
        self.assertEqual(disambiguate_acronyms("XYZ999 unknown term.", include_reference=True), [])

        page_summaries = summarize_by_page(self.pages, max_sentences_per_page=1, max_words_per_page=40)
        self.assertEqual(len(page_summaries), 2)
        self.assertIn("[sample_policy, p. 7]", page_summaries[0]["summary"])
        self.assertIn("[sample_policy, p. 8]", page_summaries[1]["summary"])

        import fitz
        pdf_doc = fitz.open()
        p1 = pdf_doc.new_page()
        p1.insert_text((72, 72), "DAP 2020 AoN procurement policy on page 1.")
        pdf_doc.new_page()  # empty page 2
        pdf_bytes = pdf_doc.tobytes()
        pdf_doc.close()

        extracted = extract_pdf_pages(pdf_bytes, document_id="in_memory_test")
        self.assertEqual(extracted["total_pages"], 2)
        self.assertEqual(len(extracted["pages"]), 1)
        self.assertEqual(extracted["empty_pages"], [2])
        self.assertEqual(extracted["errors"], [])

        bad_pdf = extract_pdf_pages(b"not a pdf", document_id="broken")
        self.assertTrue(bad_pdf["errors"])


if __name__ == "__main__":
    unittest.main()