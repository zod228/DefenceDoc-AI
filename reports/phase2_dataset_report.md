# DefenceDoc-AI — Phase 2 Dataset Report

**Date:** 2026-12-02  
**Validation JSON:** `reports/phase2_validation.json`

---

## 1. Dataset Counts & Status

| Dataset / Artifact | Path | Record Count | Status / Notes |
|---|---|---|---|
| Source Register | `data/source_register.csv` | 2 (`0` approved) | `DAP 2020` = `BLOCKED_PENDING_PERMISSION`; `MoD Annual Report 2024-25` = `PENDING_REVIEW`. |
| Page Review Candidates | `data/processed/review_candidates.csv` | 677 (`632` page-approved, `45` rejected) | All 632 page-approved rows are blocked by unapproved source register status. |
| Approved Runtime Corpus | `data/processed/approved_pages.jsonl` | **0** | Intentionally empty until at least one source is legally approved. |
| Acronym Candidates | `data/processed/acronym/acronym_candidates.csv` | **0** (`0` verified) | Updated to 11-column Phase 2C schema; 0 rows because `approved_pages.jsonl` is empty. |
| Summary Passages | `data/processed/summarization/summary_candidates.csv` | **0** (`0` verified) | Updated to 8-column Phase 2D schema; 0 rows because `approved_pages.jsonl` is empty. |
| SFT Training Split | `data/training/sft_train.jsonl` | **0** | Empty; no artificial government-document examples generated. |
| SFT Validation Split | `data/training/sft_val.jsonl` | **0** | Empty; separated at document/passage level once approved pages exist. |
| Held-Out Test Set | `data/test/test_cases.jsonl` | **0 / 100** | Empty; requires 100 human-authored cases from approved sources (25 QA, 25 summarization, 25 acronym, 25 safety/refusal). |
| Refusal Suite | `data/test/refusal_prompts.jsonl` | **25** | Preserved intact; 25/25 deterministic refusal checks pass. |

---

## 2. Pipeline Improvements Implemented in Phase 2

1. **Text Cleaning (`src/preprocessing/clean_text.py`)**:
   - Added `repair_hyphenated_line_breaks`, `printable_ratio` quality check, `identify_repeated_headers_footers`, and `strip_headers_footers` while preserving technical terms, numbers, and dates.
2. **Corpus Builder (`src/preprocessing/build_approved_dataset.py`)**:
   - Preserves `source_name`, `source_url`, and `approval_status` in `approved_pages.jsonl`.
   - Enforces empty/low-quality page filtering (`printable_ratio >= 0.8`) and duplicate `(document_id, source_file, page_number)` / normalized-text deduplication.
3. **Acronym Dataset Builder (`src/preprocessing/build_acronym_dataset.py`)**:
   - Outputs all 11 Phase 2C columns including `document_context`, `civilian_meaning`, `disambiguation_notes`, `source_file`, `verification_source`, and `review_status` (default `PENDING`).
   - Regex updated to capture alphanumeric procurement terms like `L1` alongside `AoN`, `GSQR`, `QR`, `ToT`, `RFP`, `CNC`, `DAC`, `DPP`, `DAP`, `OFT`, `NCNC`.
   - Updated `src/assistant_core.py` (`load_verified_acronyms`) and `demo/app.py` (`show_status`) to support both `review_status` and legacy `verification_status`.
4. **Summary Dataset Builder (`src/preprocessing/build_summary_dataset.py`)**:
   - Outputs all 8 Phase 2D columns (`passage_id`, `document_id`, `source_file`, `page_number`, `passage_text`, `word_count`, `reference_summary`, `verification_status`), deduplicates passages, and keeps passages within `180–450` words per document.
5. **Dataset Validator & Leakage Checker (`src/preprocessing/check_dataset.py`)**:
   - Validates all CSV schemas, JSONL syntax, empty fields, duplicate records, provenance, approval gates, train/val/test exact + 8-gram leakage, exact 100-case test count, and acronym/summary verification statuses; writes `reports/phase2_validation.json`.

---

## 3. Validation & Leakage Results

From `reports/phase2_validation.json`:
- **Schema and integrity errors**: `0`
- **Leakage detected**: `False` (`exact_overlap: 0/0/0`, `ngram_overlap: 0/0/0`)
- **Governance blockers (`5`)**:
  1. No legally approved sources in `data/source_register.csv`.
  2. `data/processed/approved_pages.jsonl` contains `0` approved pages.
  3. `data/training/sft_train.jsonl` has `0` records.
  4. `data/training/sft_val.jsonl` has `0` records.
  5. `data/test/test_cases.jsonl` has `0/100` held-out cases.
