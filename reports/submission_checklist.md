# Submission Readiness Checklist

Status as of 2026-12-02. Do not mark an item complete without evidence in the repo.

## Implemented & Tested

- [x] Offline lexical retrieval and hybrid RAG (`src/retrieval/`) with `[document_id, p. N]` citations and evidence-only responses.
- [x] Extractive document and page-wise summarisation (`src/summarizer/summarizer.py`) capped at 120 words with numeric faithfulness check.
- [x] Contextual defence acronym expander (`src/acronym/acronym_expander.py`) supporting `AoN`, `GSQR`, `QR`, `ToT`, `L1`, `RFP`, `CNC`, `DAC`, `DAP`, `DPP`, `OFT`, `NCNC` plus CSV `APPROVED` gate.
- [x] Page-by-page PDF extraction (`src/preprocessing/pdf_extractor.py`) with empty-page detection and error handling.
- [x] Offline 4-tab Streamlit UI (`demo/streamlit_app.py`) with Dashboard, Acronym Expander, Document Summariser, and Document Q&A.
- [x] Source and page approval gates, duplicate detection, and train/val/test leakage validation (`src/preprocessing/check_dataset.py`).
- [x] 25/25 deterministic refusal suite (`reports/refusal_evaluation.json`) and 29/29 unit tests (`tests/test_assistant_core.py`).
- [x] Phase 1 & Phase 2 audit, architecture, roadmap, governance, recovery audit, and final test reports in `reports/`.
- [x] Technical report (`reports/technical_report.pdf`, 2 pages <= 4-page max) and one-page model card (`reports/model_card.pdf`, 1 page).
- [x] 100-item synthetic evaluation proposal (`evaluation/test_cases_100.jsonl`, 100 unique items) and screen-recording guide (`reports/screen_recording_guide.md`).

## Implemented (Requires Local SLM Weights & Python 3.10–3.13 ML Environment)

- [x] Offline `LocalSLM` inference (`src/slm.py`) with 4-bit/8-bit quantization and CPU fallback.
- [x] LoRA/QLoRA training (`src/training/train_lora.py`) and latency/VRAM/RAM benchmark (`src/evaluation/benchmark_slm.py`).

## Still Blocked by Data Governance / External Assets (Do Not Fabricate)

- [ ] Resolve permitted reuse terms for each source in `data/source_register.csv` (`DAP 2020` = `BLOCKED_PENDING_PERMISSION`, `MoD Annual Report 2024-25` = `PENDING_REVIEW`).
- [ ] Rebuild `data/processed/approved_pages.jsonl` once at least one source is legally `APPROVED`.
- [ ] Verify corpus-derived rows in `data/processed/acronym/acronym_candidates.csv` and `data/processed/summarization/summary_candidates.csv`.
- [ ] Author leakage-free `sft_train.jsonl`, `sft_val.jsonl`, and exactly 100 held-out cases in `data/test/test_cases.jsonl`.
- [ ] Cache local `<= 3B` base model weights in `models/`, run LoRA/QLoRA fine-tuning, and record measured ROUGE/BERTScore/hallucination/VRAM metrics.
