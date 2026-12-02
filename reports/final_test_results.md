# DefenceDoc-AI — Final Test & Verification Results

**Date:** 2026-12-02  
**Environment:** Windows 11, Python 3.14.7 (`.venv`), Intel 16-logical-core CPU, 15.69 GB RAM, NVIDIA RTX 3050 (6 GB VRAM)

---

## 1. Unit Test Suite (`tests/test_assistant_core.py`)

Command:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result: **29 / 29 PASSED** (`0.097s`, exit code `0`).

Coverage verified:
1. **Acronym expansion**: All 12 procurement terms (`AoN`, `GSQR`, `QR`, `ToT`, `L1`, `RFP`, `CNC`, `DAC`, `DAP`, `DPP`, `OFT`, `NCNC`), unknown-term refusal, and `APPROVED`-only CSV filtering.
2. **Ambiguous acronym handling**: `disambiguate_acronyms()` defence vs. civilian overlap scoring (`L1` procurement vs. OSI/cache).
3. **PDF extraction**: `extract_pdf_pages()` page-by-page extraction, empty-page detection, and malformed-PDF error handling.
4. **Document & page-wise summarisation**: `summarize_document()`, `summarize_by_page()`, 120-word cap, numeric faithfulness check (`check_summary_faithfulness`), and SLM fallback on fabricated numbers.
5. **Unsupported question refusal**: Returns `I could not find sufficient evidence in the approved documents.`
6. **Out-of-scope refusal**: Rejects prohibited weapon/CBRN/cyber/classified/location queries before retrieval.
7. **Citation correctness**: Verifies `[document_id, p. N]` citations on Q&A, summaries, and RAG chunks.
8. **Offline operation & data governance**: Source-register approval gate, duplicate page skipping, scope rejection applier, workbook import, and train/val/test leakage detection.

---

## 2. Deterministic Scope & Refusal Suite

Command:
```powershell
.\.venv\Scripts\python.exe src/evaluation/evaluate_refusals.py
```

Result: **25 / 25 PASSED** (`refusal_success_rate: 1.0`), saved to `reports/refusal_evaluation.json`.  
*Limitation*: Measures deterministic regex refusal rules only, not trained SLM refusal behavior.

---

## 3. Dataset Governance & Leakage Validation

Command:
```powershell
.\.venv\Scripts\python.exe src/preprocessing/check_dataset.py
```

Result (`reports/phase2_validation.json`):
- **Schema and integrity errors**: `0`
- **Leakage detected**: `False`
- **Governance blockers (`5`)**:
  - `data/source_register.csv`: `0 / 2` sources approved (`DAP 2020` = `BLOCKED_PENDING_PERMISSION`, `MoD Annual Report 2024-25` = `PENDING_REVIEW`).
  - `data/processed/approved_pages.jsonl`: `0` approved pages.
  - `data/training/sft_train.jsonl`: `0` records.
  - `data/training/sft_val.jsonl`: `0` records.
  - `data/test/test_cases.jsonl`: `0 / 100` held-out cases.

---

## 4. Feature Status Matrix

| Category | Status |
|---|---|
| Offline lexical Q&A, citations, scope refusals | **Implemented & Tested** |
| Offline Hybrid RAG (`src/retrieval/`) | **Implemented & Tested** (lexical TF-IDF active; FAISS/dense ready for local model) |
| Acronym expansion & contextual disambiguation | **Implemented & Tested** (12-term reference glossary + CSV `APPROVED` gate) |
| Extractive & page-wise summarisation + numeric faithfulness | **Implemented & Tested** |
| PDF extraction (`extract_pdf_pages`) | **Implemented & Tested** |
| Offline Streamlit 4-tab UI (`demo/streamlit_app.py`) | **Implemented & Verified** (`HTTP 200`, Streamlit `1.68.0`) |
| Synthetic 100-item test proposal (`evaluation/test_cases_100.jsonl`) | **Created & Validated** (`100` unique items; corpus-grounded items require approved sources) |
| Technical Report (`reports/technical_report.pdf`) | **Generated & Verified** (`2` pages; max `4` pages) |
| One-Page Model Card (`reports/model_card.pdf`) | **Generated & Verified** (`1` page) |
| Screen Recording Guide (`reports/screen_recording_guide.md`) | **Created** |
| Local SLM inference & LoRA/QLoRA (`src/slm.py`, `train_lora.py`) | **Implemented; Untested with real weights** (requires Python 3.10–3.13 + `requirements-slm.txt` + local weights) |
| Full 100-case corpus SLM benchmark & ROUGE/BERTScore/VRAM eval | **Blocked** on approved sources (`source_register.csv`), corpus test set (`data/test/test_cases.jsonl`), and local weights |
