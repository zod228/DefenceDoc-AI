# Model Card: DefenceDoc-AI (Offline Baseline v0.2)

- **System Name:** DefenceDoc-AI — Offline Defence Document Intelligence System
- **Version:** 0.2 (Submission Prototype)
- **Intended Use:** Offline assistance for publicly accessible, non-classified defence-procurement and policy documents: contextual procurement acronym expansion, extractive document/page-wise summarisation (`<= 120` words), PDF text extraction, and verbatim evidence-grounded Q&A with `[document_id, p. N]` citations. **Not** for procurement decisions, legal advice, or classified/restricted material.
- **Architecture:** Deterministic lexical/TF-IDF hybrid retrieval (`src/assistant_core.py`, `src/retrieval/`), extractive sentence selection (`src/summarizer/summarizer.py`), curated acronym disambiguation (`src/acronym/acronym_expander.py`), PyMuPDF page extraction (`src/preprocessing/pdf_extractor.py`), regex safety filters (`src/scope.py`), and 4-tab Streamlit UI (`demo/streamlit_app.py`).
- **Model & Training Status:** **Baseline only — no trained neural SLM, LoRA/QLoRA weights, or adapters are included.** Optional offline Transformers/PEFT loading (`src/slm.py`) and LoRA/QLoRA training (`src/training/train_lora.py`, `<= 3B` parameter cap) are implemented in code but unexecuted due to absent local weights and pending corpus permissions.
- **Data Sources & Approval Status:** `data/source_register.csv` lists `DAP 2020` (`BLOCKED_PENDING_PERMISSION`, 677 extracted pages: 632 page-approved, 45 rejected) and `MoD Annual Report 2024-25` (`PENDING_REVIEW`, 282-page scanned PDF with 0 selectable text pages). Runtime `approved_pages.jsonl` contains **0** pages; `acronym_candidates.csv` contains **0** corpus-approved rows (demo supplements with a clearly labeled 12-term `REFERENCE_VERIFIED` procurement glossary).
- **Evaluation Results (Verified):**
  - Unit tests (`tests/test_assistant_core.py`): **29 / 29 PASSED**
  - Deterministic refusal suite (`data/test/refusal_prompts.jsonl`): **25 / 25 PASSED** (`1.0`)
  - Dataset validation (`check_dataset.py`): **0** schema/integrity errors; **0** data leakage
  - Streamlit UI (`demo/streamlit_app.py`): Verified startup (`HTTP 200`, Streamlit `1.68.0`)
  - Synthetic 100-item test proposal: `evaluation/test_cases_100.jsonl` (`100` unique items; corpus-dependent items blocked until sources are approved)
  - SLM ROUGE / BERTScore / hallucination rate / VRAM benchmarks: **Not measured** (no trained SLM)
- **Safety Mechanisms:** Pre-retrieval `prompt_refusal_reason()` and `scope_exclusion_reason()` block weapon construction/use, munitions, explosives, propellants, warheads, targeting, fire-control, guidance, CBRN, offensive cyber, operational locations, and classified/leaked/export-controlled requests. `check_summary_faithfulness()` verifies numeric/date tokens against source text.
- **Known Limitations:** Lexical matching may miss paraphrases; extractive summaries preserve source sentences without abstractive synthesis; `MoD_Annual_Report_2024_25.pdf` requires offline OCR; conservative keyword scope filters require human review.
- **Deployment Requirements:** Fully offline execution on Windows 11 / Linux CPU (tested on Python 3.14.7, 15.69 GB RAM, NVIDIA RTX 3050 6 GB VRAM) using `PyMuPDF`, `openpyxl`, `psutil`, and `streamlit`. Optional SLM inference/training requires Python 3.10–3.13, `requirements-slm.txt`, and locally cached `<= 3B` weights.
