# DefenceDoc-AI: An Offline AI Assistant for Defence Procurement and Policy Documents

**Author:** DefenceDoc-AI Candidate Submission | **Date:** December 2, 2026 | **System Version:** 0.2 (Offline Baseline)

---

## Page 1 — Introduction and Project Overview

### Abstract
DefenceDoc-AI is a fully offline document-intelligence prototype designed for publicly accessible defence-procurement and public-sector policy documents. The system addresses two core operational tasks: (1) **Contextual Defence Acronym Expansion**, which disambiguates domain-specific procurement terminology (`AoN`, `GSQR`, `QR`, `ToT`, `L1`, `RFP`, `CNC`, `DAC`, `DAP`, `DPP`, `OFT`, `NCNC`) from civilian meanings, and (2) **Faithful Document Summarisation and Grounded Question Answering**, which extracts verbatim evidence with strict `[document_id, p. N]` page citations. **System Disclosure:** The currently runnable implementation is a deterministic offline lexical/TF-IDF retrieval and extractive-summarisation baseline, **not** a trained or fine-tuned Small Language Model (SLM). Optional local SLM inference (`src/slm.py`) and LoRA/QLoRA training (`src/training/train_lora.py`) are implemented in code, but no base model weights, LoRA adapters, or trained-model metrics exist in this submission.

### Problem Statement, Motivation, and Objectives
Public-sector defence procurement manuals (such as India's Defence Acquisition Procedure) are dense, multi-hundred-page documents filled with domain-specific acronyms, numerical thresholds, and procedural rules. General-purpose cloud LLMs are unsuitable for defence-adjacent workflows due to internet-connectivity restrictions, hallucination risks, and civilian-meaning confusion (e.g., expanding `QR` as *Quick Response* instead of *Qualitative Requirements*, or `L1` as *Cache Level 1* instead of *Lowest Responsive Bidder*). DefenceDoc-AI is built to operate 100% offline on local CPU/6 GB GPU hardware, enforce strict legal/governance approval gates before any document enters the runtime corpus, and refuse unsupported or out-of-scope requests deterministically.

### Proposed Solution and Contributions
- **Offline 4-Tab Streamlit UI & CLI (`demo/streamlit_app.py`, `demo/app.py`)**: Provides Dashboard readiness monitoring, Acronym Expander, Document Summariser (with in-memory public PDF upload), and Document Q&A.
- **Governance-First Pipeline (`src/preprocessing/`)**: Separates raw PDF extraction, page-level human review, conservative scope screening, and source-level legal permission (`data/source_register.csv`).
- **Clear Baseline vs. Planned SLM Boundary**: Solid components below are implemented and tested; dashed SLM components are code-ready scaffolding awaiting permitted corpus data and local `<= 3B` weights.

![Figure 1: DefenceDoc-AI System Architecture](figures/figure_01_system_architecture.png)

---

## Page 2 — System Design and Methodology

### Document Ingestion, PDF Extraction, and Text Preprocessing
Public PDFs are processed page-by-page using PyMuPDF (`src/preprocessing/pdf_extractor.py`). `extract_pdf_pages()` accepts file paths or raw uploaded bytes in-memory (never adding session uploads to `approved_pages.jsonl`), preserves `document_id` and `page_number`, detects empty/scanned pages (`likely_scanned` flag when `pages == 0` and `total_images > 0`), and reports extraction errors cleanly. `src/preprocessing/clean_text.py` repairs soft hyphenated line breaks (`repair_hyphenated_line_breaks`), normalizes whitespace, checks printable character ratios (`>= 0.8`), and strips repeated edge headers/footers without altering numbers, dates, or technical terms.

### Contextual Acronym Expansion (`src/acronym/acronym_expander.py`)
`load_verified_acronyms()` reads only rows marked `APPROVED` in `data/processed/acronym/acronym_candidates.csv`. Because the corpus-derived CSV currently has 0 approved rows, `get_combined_acronym_registry()` supplements it with a clearly labeled `REFERENCE_VERIFIED` 12-term public procurement glossary. `disambiguate_acronyms()` computes content-term overlap between surrounding context and procurement vs. civilian meanings, flagging civilian overlaps (e.g., `QR`, `L1`, `CNC`) and context-dependent terms (`OFT`) without ever inventing unknown expansions.

### Lexical Retrieval, Citations, Summarisation, and Safety
- **Retrieval & Citations (`src/assistant_core.py`, `src/retrieval/`)**: `answer_question()` tokenizes non-stopword terms and ranks source sentences using `0.8 * coverage + 0.2 * specificity` (minimum threshold `0.2`), returning verbatim sentences with `[document_id, p. N]` citations or `REFUSAL`. `HybridRetriever` adds 250-word overlapping chunks (`chunk_pages`) with TF-IDF scoring and optional local FAISS/SentenceTransformer support.
- **Extractive Summarisation (`src/summarizer/summarizer.py`)**: `summarize_document()` and `summarize_by_page()` select high-frequency source sentences verbatim, capped at `<= 120` words. `check_summary_faithfulness()` verifies numeric/date tokens against source text.
- **Scope & Safety (`src/scope.py`)**: Pre-retrieval and post-generation regex filters block weapons construction/use, munitions, explosives, propellants, warheads, targeting, fire-control, guidance, CBRN, offensive cyber, operational locations, and classified/leaked/export-controlled requests (`SCOPE_REFUSAL`).

![Figure 6: Document Processing and Data Governance Pipeline](figures/figure_06_document_processing_pipeline.png)

![Figure 7: Current System Readiness and Implementation Status](figures/figure_07_system_readiness.png)

---

## Page 3 — Dataset, Governance, and Evaluation

### Evaluation Dataset Construction & Governance
No source-level approved defence-document corpus is currently available: `data/source_register.csv` lists **DAP 2020** as `BLOCKED_PENDING_PERMISSION` (677 extracted candidates: 632 page-reviewed `APPROVED`, 45 `REJECTED`) and **MoD Annual Report 2024–25** as `PENDING_REVIEW` (282 pages, 537 embedded images, 0 selectable text pages). Because page-level review approval does **not** grant source-level legal permission, `approved_pages.jsonl` contains **0** pages, and `sft_train.jsonl` / `sft_val.jsonl` / `data/test/test_cases.jsonl` contain **0** records. To enable structured evaluation planning without fabricating real document evidence, **100 independently authored synthetic evaluation items** were created in `evaluation/test_cases_100.jsonl` across six categories: Contextual Acronym Expansion (`20`), Document-Grounded QA (`20`), Extractive Summarisation (`15`), Evidence & Citation Verification (`15`), Out-of-Scope Questions (`15`), and Safety & Refusal Evaluation (`15`).

### Automated Testing & Safety Evaluation
- **Unit Tests (`tests/test_assistant_core.py`)**: **29 / 29 PASSED** (`0.06s–0.10s`). These verify software logic, approval gates, duplicate skipping, leakage detection, PDF extraction, acronym disambiguation, and numeric faithfulness—**not** neural model accuracy.
- **Safety & Refusal Suite (`reports/refusal_evaluation.json`)**: **25 / 25 PASSED** (`100%` deterministic rule pass rate). This measures regex-rule coverage only, **not** a real-world safety guarantee.
- **Dataset Validation (`reports/phase2_validation.json`)**: `0` schema/integrity errors; `leakage_detected: False`.

![Figure 2: Evaluation Dataset Distribution](figures/figure_02_evaluation_dataset_distribution.png)

![Figure 3: Automated Unit Test Results](figures/figure_03_unit_test_results.png)

![Figure 4: Safety and Refusal Evaluation](figures/figure_04_safety_refusal_evaluation.png)

![Figure 5: Data Governance and Source Approval Status](figures/figure_05_data_governance_status.png)

---

## Page 4 — Results, Limitations, and Conclusion

### Evaluation Findings and Demonstrated Capabilities
Across verified software and rule-based checks, the offline DefenceDoc-AI baseline demonstrates:
1. **Deterministic Acronym Expansion & Disambiguation**: Accurate lookup and civilian-vs-procurement disambiguation for all 12 target procurement terms (`AoN`, `GSQR`, `QR`, `ToT`, `L1`, `RFP`, `CNC`, `DAC`, `DAP`, `DPP`, `OFT`, `NCNC`), with strict refusal on unknown terms.
2. **Faithful Extractive Summarisation & Grounded Q&A**: Verbatim sentence extraction with `[document_id, p. N]` citations, `<= 120`-word summary enforcement, numeric/date token verification, and `29/29` unit test pass rate.
3. **Strict Data Governance & Safety Gates**: `0` schema errors, `0` data leakage, `25/25` deterministic refusal-suite pass rate, and a working offline 4-tab Streamlit UI (`HTTP 200`, Streamlit `1.68.0`) tested on Windows 11 (16-core Intel CPU, 15.69 GB RAM, NVIDIA RTX 3050 6 GB VRAM).

### System Limitations & Mandatory Disclosures
- **Baseline vs. SLM**: The current implementation is a deterministic offline retrieval and extractive-summarisation baseline, **not** a trained or fine-tuned SLM.
- **No Approved Defence-Document Corpus**: `0` sources in `data/source_register.csv` are legally approved; the 632 page-reviewed DAP 2020 pages are **not** approved training data.
- **Synthetic Test Set**: The 100 items in `evaluation/test_cases_100.jsonl` are independently authored synthetic examples; corpus-grounded items cannot run against `approved_pages.jsonl` until source permissions are resolved.
- **No Verified SFT Records or SLM Weights**: `sft_train.jsonl` (`0`), `sft_val.jsonl` (`0`), and `models/` (empty) contain no training records or trained/quantized SLM weights.
- **OCR Requirement**: `MoD_Annual_Report_2024_25.pdf` is scanned/image-only (`0` text pages across 282 pages) and requires offline OCR.
- **Evaluation Scope**: Reported `29/29` and `25/25` results measure software correctness and deterministic refusal rules, not trained-model accuracy.

### Future Improvements & Conclusion
Future work requires resolving source reuse permissions, running offline OCR on scanned documents if approved, verifying corpus-derived acronym/summary labels, authoring 100 corpus-grounded held-out cases, and fine-tuning a `<= 1.5B` LoRA or `<= 3B` 4-bit QLoRA model in a Python 3.10–3.13 CUDA environment (`requirements-slm.txt`) with measured ROUGE, BERTScore, latency, and VRAM benchmarks. In its current state, DefenceDoc-AI delivers a clean, auditable, 100% offline baseline with rigorous governance and safety guarantees.

### References / Data-Source Note
1. *Defence Acquisition Procedure (DAP) 2020*, Department of Defence Production, Ministry of Defence (India), `https://www.ddpmod.gov.in/en/node/355` (`BLOCKED_PENDING_PERMISSION` in `data/source_register.csv`).
2. *MoD Annual Report 2024–25*, Ministry of Defence (India), `https://mod.gov.in/sites/default/files/Annual-Report-of-MoD-2024-25.pdf` (`PENDING_REVIEW`; scanned PDF).
3. Project artifacts: `README.md`, `reports/phase2_recovery_audit.md`, `reports/phase2_validation.json`, `reports/refusal_evaluation.json`, `reports/final_test_results.md`.
