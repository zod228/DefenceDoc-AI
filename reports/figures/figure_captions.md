# DefenceDoc-AI — Research Figure Captions & Data Provenance

All figures are generated programmatically by `reports/figures/generate_figures.py` from verified project files. No statistics are estimated or fabricated.

---

### Figure 1: DefenceDoc-AI System Architecture
- **File:** `reports/figures/figure_01_system_architecture.png` (`.svg`)
- **Explanation:** End-to-end architecture illustrating the Streamlit/CLI user interface, in-memory PDF upload, PyMuPDF extraction and preprocessing, pre-/post-retrieval safety filter (`src/scope.py`), contextual acronym expander, lexical/hybrid retrieval, citation handler, extractive summariser, and optional/planned local SLM path (`src/slm.py`).
- **Data Source:** Implemented modules in `src/` and `demo/streamlit_app.py`.
- **Limitation / Qualification:** Dashed SLM box indicates code-level scaffolding only; no local model weights or fine-tuned adapters are cached in `models/`.

### Figure 2: Evaluation Dataset Distribution
- **File:** `reports/figures/figure_02_evaluation_dataset_distribution.png` (`.svg`)
- **Explanation:** Distribution of all 100 evaluation items across six categories: Contextual Acronym Expansion (`20`, `20%`), Document-Grounded QA (`20`, `20%`), Extractive Summarisation (`15`, `15%`), Evidence & Citation Verification (`15`, `15%`), Out-of-Scope Questions (`15`, `15%`), and Safety & Refusal Evaluation (`15`, `15%`).
- **Data Source:** `evaluation/test_cases_100.jsonl`.
- **Limitation / Qualification:** Independently authored **synthetic** evaluation data, not real defence-document evidence. Corpus-grounded items cannot run against `approved_pages.jsonl` while the approved corpus has 0 pages.

### Figure 3: Automated Unit Test Results
- **File:** `reports/figures/figure_03_unit_test_results.png` (`.svg`)
- **Explanation:** Automated software test results: `29` passed, `0` failed out of `29` total unit tests.
- **Data Source:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` (`tests/test_assistant_core.py`).
- **Limitation / Qualification:** Automated software test results verifying code logic, governance gates, and helper functions; **not** model accuracy or NLP quality metrics.

### Figure 4: Safety and Refusal Evaluation
- **File:** `reports/figures/figure_04_safety_refusal_evaluation.png` (`.svg`)
- **Explanation:** Deterministic safety and refusal evaluation across 25 out-of-scope prompts: `25` passed, `0` failed (`100%` rule pass rate).
- **Data Source:** `reports/refusal_evaluation.json` (`src/evaluation/evaluate_refusals.py`).
- **Limitation / Qualification:** Deterministic regex/rule evaluation only; does not represent an independently measured real-world safety guarantee or trained SLM refusal behavior.

### Figure 5: Data Governance and Source Approval Status
- **File:** `reports/figures/figure_05_data_governance_status.png` (`.svg`)
- **Explanation:** Compares extracted page candidates (`677` from DAP 2020: `632` page-approved, `45` rejected; `0` selectable text pages from the 282-page scanned MoD Annual Report) against `data/source_register.csv` (`0` approved, `1` pending review, `1` blocked pending permission) and the final approved corpus (`0` pages).
- **Data Source:** `reports/phase2_validation.json`, `data/source_register.csv`, `data/processed/review_candidates.csv`, and `reports/phase2_recovery_audit.md`.
- **Limitation / Qualification:** Page-level human review approval (`632` DAP pages) does **not** grant source-level legal permission; those 632 pages are **not** approved training data.

### Figure 6: Document Processing and Data Pipeline
- **File:** `reports/figures/figure_06_document_processing_pipeline.png` (`.svg`)
- **Explanation:** Seven-stage pipeline from PDF ingestion and extraction through text cleaning, page-level review, the mandatory source approval gate, dataset validation (`0` schema errors, `0` leakage), and downstream training/corpus evaluation.
- **Data Source:** `src/preprocessing/` scripts and `reports/phase2_validation.json`.
- **Limitation / Qualification:** Demonstrates that the source approval gate (`0 / 2` approved) intentionally keeps `approved_pages.jsonl` empty and blocks downstream SFT training (`sft_train.jsonl = 0`, `sft_val.jsonl = 0`).

### Figure 7: Current System Readiness and Implementation Status
- **File:** `reports/figures/figure_07_system_readiness.png` (`.svg`)
- **Explanation:** Separates the six implemented and tested offline baseline components from the five blocked or unimplemented corpus/SLM components.
- **Data Source:** `reports/final_test_results.md`, `reports/submission_checklist.md`, and `models/` directory inspection.
- **Limitation / Qualification:** Confirms that no trained SLM weights, quantized trained model, or trained-model benchmarks exist in this submission.
