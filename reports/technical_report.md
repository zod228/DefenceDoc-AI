# DefenceDoc-AI: Technical Report

**Date:** 2026-12-02 | **System:** Offline Defence Document Intelligence System (Baseline v0.2)

## 1. Abstract and Problem Statement
DefenceDoc-AI is an offline document-assistance prototype for public defence-procurement and policy documents. The system targets two primary tasks: (1) **Defence Acronym Expansion** with contextual disambiguation against civilian meanings, and (2) **Faithful Document Summarisation** and grounded Q&A with page-level citations (`[document_id, p. N]`). **Important Disclosure:** The currently runnable implementation is a **deterministic offline lexical/TF-IDF retrieval, extractive summarisation, and verified acronym-lookup baseline**, not a trained Small Language Model (SLM). Optional local SLM inference (`src/slm.py`) and LoRA/QLoRA training (`src/training/train_lora.py`) are implemented in code, but no base model weights or fine-tuned adapters are included in this submission.

## 2. System Architecture
The architecture comprises modular offline components under `src/` and `demo/`:
- **Ingestion & Cleaning (`src/preprocessing/`)**: Page-by-page PDF extraction (`pymupdf`), whitespace/hyphenation cleanup, header/footer detection, workbook decision import, and dataset validation (`check_dataset.py`).
- **Retrieval (`src/assistant_core.py`, `src/retrieval/`)**: Sentence-level lexical scoring (`0.8 * coverage + 0.2 * specificity`) and page-aware chunking (`chunk_pages`) with `HybridRetriever` (TF-IDF + optional local FAISS/SentenceTransformer index).
- **Acronym Expander (`src/acronym/acronym_expander.py`)**: Expands `APPROVED` CSV entries and a 12-term `REFERENCE_VERIFIED` procurement glossary (`AoN`, `GSQR`, `QR`, `ToT`, `L1`, `RFP`, `CNC`, `DAC`, `DAP`, `DPP`, `OFT`, `NCNC`), scoring procurement vs. civilian context overlap.
- **Summariser (`src/summarizer/summarizer.py`)**: Document-level (`<= 120` words) and page-wise extractive summarisation plus `check_summary_faithfulness()` numeric/date verification.
- **Safety (`src/scope.py`)**: Pre-retrieval and post-generation regex filters for prohibited categories.
- **Interfaces (`demo/app.py`, `demo/streamlit_app.py`)**: Offline CLI and 4-tab Streamlit UI (Dashboard, Acronym Expander, Document Summariser with in-memory PDF upload, Document Q&A).

![Figure 1: DefenceDoc-AI System Architecture](figures/figure_01_system_architecture.png)

## 3. Data Processing and Governance
| Source | URL | Status in `data/source_register.csv` | Extraction & Page Review Findings |
|---|---|---|---|
| DAP 2020 | `https://www.ddpmod.gov.in/en/node/355` | `BLOCKED_PENDING_PERMISSION` | 691-page PDF; 677 text pages extracted (`632` page-approved, `45` rejected). Blocked at corpus build by unconfirmed copyright permission. |
| MoD Annual Report 2024-25 | `https://mod.gov.in/sites/default/files/Annual-Report-of-MoD-2024-25.pdf` | `PENDING_REVIEW` | 282-page scanned/image-only PDF (`537` images, `0` selectable text pages); requires offline OCR. |

`build_approved_dataset.py` enforces **both** page-level and source-level `APPROVED` status. Because 0 of 2 sources are legally approved, `data/processed/approved_pages.jsonl`, `acronym_candidates.csv`, `summary_candidates.csv`, `sft_train.jsonl`, and `sft_val.jsonl` legitimately contain **0** records. `data/test/test_cases.jsonl` has `0/100` corpus-derived cases; a separate 100-item synthetic evaluation proposal is provided in `evaluation/test_cases_100.jsonl`.

![Figure 5: Data Governance and Source Approval Status](figures/figure_05_data_governance_status.png)

## 4. Retrieval and Summarisation Methodology
- **Retrieval**: Sentences and overlapping 250-word chunks retain `(document_id, page_number)` provenance. Queries with no matching terms above `minimum_score = 0.2` return a deterministic evidence refusal rather than guessing.
- **Summarisation**: Sentences are ranked by corpus-free term frequency, deduplicated, ordered by `(document_id, page_number)`, and capped at `max_words <= 120`. `check_summary_faithfulness()` verifies that all numeric/date tokens in any optional SLM summary appear in the retrieved source text, falling back to verbatim extractive evidence otherwise.

## 5. Contextual Acronym Expansion
`disambiguate_acronyms()` matches verified entries and compares content-term overlap against procurement definitions (`contextual_meaning`) versus `civilian_meaning` (e.g., `L1` Lowest Responsive Bidder vs. CPU L1 cache/OSI Layer 1; `QR` Qualitative Requirements vs. Quick Response; `CNC` Contract Negotiation Committee vs. machining). Context-dependent terms like `OFT` are flagged `AMBIGUOUS_VERIFY_IN_CONTEXT`. Unknown acronyms return no expansion.

## 6. Safety and Refusal Mechanism
`src/scope.py` blocks prompts and pages matching weapons construction/use, munitions, explosives, propellants, warheads, targeting, fire-control, guidance, CBRN, offensive cyber, operational locations/positions, classified/leaked/export-controlled material, and safeguard bypasses. Out-of-scope queries return `SCOPE_REFUSAL` before retrieval.

## 7. Evaluation Results (Verified Only)
- **Unit Tests (`tests/test_assistant_core.py`)**: **29 / 29 PASSED** (`0.06s–0.10s`), covering retrieval, citations, refusals, 120-word summary cap, page-wise summaries, numeric faithfulness, 12-term acronym expansion & disambiguation, PDF extraction (empty-page and error handling), approval gates, and leakage detection.
- **Refusal Suite (`src/evaluation/evaluate_refusals.py`)**: **25 / 25 PASSED** (`refusal_success_rate: 1.0`, `reports/refusal_evaluation.json`). Measures deterministic baseline rules only.
- **Dataset Validation (`src/preprocessing/check_dataset.py`)**: `0` schema/integrity errors; `leakage_detected: False`; `5` governance blockers (0 approved sources/pages).
- **Streamlit Demo (`demo/streamlit_app.py`)**: Verified startup (`Streamlit 1.68.0`, `HTTP 200` offline).
- **SLM & 100-Case Corpus Metrics**: **Not measured** (no approved corpus pages, no local weights in `models/`, no PyTorch/CUDA SLM environment).

![Figure 2: Evaluation Dataset Distribution](figures/figure_02_evaluation_dataset_distribution.png)

## 8. Limitations and Future Scope
- **Limitations**: Lexical retrieval can miss paraphrases; extractive summaries do not rewrite prose; `MoD_Annual_Report_2024_25.pdf` requires offline OCR; host Python is `3.14.7` whereas `requirements-slm.txt` targets Python `3.10–3.13` (host GPU: NVIDIA RTX 3050 6 GB VRAM, 15.69 GB RAM).
- **Next Steps**: Resolve source reuse permissions in `data/source_register.csv`, run offline OCR on scanned PDFs if approved, verify corpus-derived acronym/summary labels, author 100 corpus-grounded test cases, and run `<= 1.5B` LoRA / `<= 3B` 4-bit QLoRA in Python 3.10–3.13 with measured ROUGE, BERTScore, latency, and VRAM benchmarks.

![Figure 7: Current System Readiness and Implementation Status](figures/figure_07_system_readiness.png)
