# DefenceDoc-AI — Development Roadmap (Phase 1)

**Target Hardware:** NVIDIA RTX 3050 (6 GB VRAM), 15.69 GB System RAM, 16-core Intel CPU, Windows 11  
**Model Cap:** <= 3B parameters (0.5B–1.5B recommended for local 6 GB VRAM training; <= 3B 4-bit for inference)

---

## Phase Overview

| Phase | Name | Goal | Key Deliverables |
|---|---|---|---|
| **Phase 1** | Audit & Architecture Planning *(Current)* | Inspect repo, hardware, dependencies, and plan architecture | `PROJECT_AUDIT.md`, `SYSTEM_ARCHITECTURE.md`, `DEVELOPMENT_ROADMAP.md` |
| **Phase 2** | Data Governance, Corpus & Dataset Curation | Resolve source register, build approved corpus, curate acronyms, summary passages, train/val/test splits | Updated `source_register.csv`, `approved_pages.jsonl`, `acronym_candidates.csv` (`APPROVED`), `sft_train.jsonl`, `sft_val.jsonl`, `test_cases.jsonl` (100 cases) |
| **Phase 3** | Offline Hybrid RAG & Acronym Disambiguation | Add semantic + lexical RAG (`src/retrieval/`) and contextual acronym disambiguation | `src/retrieval/chunker.py`, `src/retrieval/vector_store.py`, hybrid retriever, PDF quality diagnostics, unit tests |
| **Phase 4** | SLM Environment, Fine-Tuning & Quantisation | Set up Python 3.11/3.12 CUDA env, cache local `<= 1.5B` (and optional `3B`) model, run LoRA/QLoRA & 4-bit/8-bit quantisation | Working `LocalSLM` with local base + LoRA adapter in `models/`, enhanced leakage & faithfulness checks |
| **Phase 5** | Evaluation, Benchmarking & Streamlit UI | Run full 100-case evaluation across baselines, measure latency/RAM/VRAM/quantisation delta, build offline Streamlit UI, finalize reports | `reports/evaluation.json`, `reports/slm_benchmark.json`, `demo/streamlit_app.py`, updated `technical_report.md` & `model_card.md` |

---

## Detailed Phase Breakdown & Implementation Order

### Phase 2: Data Governance, Corpus & Dataset Curation (Immediate Next Phase)
**Prerequisites**: Coordinator/user confirmation of permitted public sources in `data/source_register.csv`.
1. **Update `data/source_register.csv` schema**: Add `source_name` and `document_type` columns alongside `document_name`, `source_url`, `download_date`, `licence_or_terms`, `review_status` (keeping `build_approved_dataset.py` compatible).
2. **Resolve Source Permissions**: Record documentary licence/terms for `DAP 2020`, `MoD Annual Report 2024-25`, or any additional open-licence public policy documents.
3. **Build & Verify Approved Corpus**:
   - Run `src/preprocessing/build_approved_dataset.py` and `src/preprocessing/check_dataset.py`.
   - Manually inspect `data/processed/scope_review.csv` if any pages are flagged.
4. **Curate Acronym & Summary Datasets**:
   - Run `src/preprocessing/build_acronym_dataset.py` and `src/preprocessing/build_summary_dataset.py`.
   - Manually verify procurement acronyms (`AoN`, `GSQR`, `QR`, `ToT`, `L1`, etc.) with contextual meanings and civilian-confusion notes; mark verified rows `APPROVED`.
5. **Create Leakage-Free Splits**:
   - Author `data/training/sft_train.jsonl` and `data/training/sft_val.jsonl` from approved pages.
   - Author exactly 100 held-out cases in `data/test/test_cases.jsonl` (covering `ask`, `summarize`, `acronym` including ambiguous cases, and `refusal`) with zero passage/question overlap with training/validation data.

### Phase 3: Offline Hybrid RAG & Acronym Disambiguation
1. **PDF Extraction Quality Check**: Add metrics in `src/preprocessing/` (printable-char ratio, empty-page count, hyphenation repair).
2. **Offline RAG Module (`src/retrieval/`)**:
   - Implement passage chunking with page/document provenance.
   - Implement local `SentenceTransformer` + `FAISS` (`IndexFlatIP`) index builder and hybrid dense + lexical retriever (`local_files_only=True`).
   - Add unit tests with mock/deterministic embeddings so CI remains fast and offline.
3. **Contextual Acronym Disambiguation**: Extend `src/acronym/acronym_expander.py` to rank/select contextual meaning using surrounding sentence context and verified dictionary entries.

### Phase 4: SLM Environment, LoRA/QLoRA Fine-Tuning & Quantisation
1. **Dedicated SLM Python Environment**: Create a Python 3.11 or 3.12 virtual environment (`.venv-slm` or compatible) with CUDA-enabled PyTorch + `requirements-slm.txt` (`transformers`, `peft`, `datasets`, `accelerate`, `bitsandbytes`, `sentence-transformers`, `faiss-cpu`).
2. **Local Model & Embedding Caching**: Download an open `<= 1.5B` model (e.g., `Qwen2.5-1.5B-Instruct` or `Qwen2.5-0.5B-Instruct`) and a small local embedding model (e.g., `BAAI/bge-small-en-v1.5`) into `models/` once, then verify `HF_HUB_OFFLINE=1` operation.
3. **Training & Guardrails (`src/training/train_lora.py`)**:
   - Add `sft_val.jsonl` validation evaluation and n-gram/semantic leakage checks against `test_cases.jsonl`.
   - Run LoRA/4-bit QLoRA tuned for **6 GB VRAM** (`per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `max_length=512`, `gradient_checkpointing=True`).
4. **Faithful Summarisation & Post-Generation Checks (`src/slm.py`)**:
   - Implement numeric/date/acronym consistency check against retrieved source chunks.
   - Verify 4-bit, 8-bit, and CPU fallback inference modes.

### Phase 5: Evaluation, Benchmarking & Offline Streamlit Interface
1. **Comprehensive Evaluation (`src/evaluation/evaluate.py`)**:
   - Evaluate: (a) Rules/RAG baseline, (b) Untrained base SLM, (c) Untrained 4-bit/8-bit SLM, (d) Fine-tuned LoRA SLM on the exact same 100-item `test_cases.jsonl`.
   - Measure ROUGE-L / BERTScore, acronym exact match & ambiguous subset accuracy, summary source-support & hallucination rate, and refusal suite (`25/25`).
2. **Hardware Benchmarking (`src/evaluation/benchmark_slm.py`)**:
   - Measure actual tokens/sec, query latency, peak system RAM (`psutil`), and peak CUDA VRAM (`torch.cuda.max_memory_allocated()`) on the RTX 3050 (6 GB) and CPU fallback.
3. **Offline Streamlit UI (`demo/streamlit_app.py`)**:
   - Build a clean offline Streamlit interface wired to the RAG + SLM + safety pipeline.
4. **Final Documentation**:
   - Populate `reports/model_card.md`, `reports/technical_report.md`, and `reports/submission_checklist.md` with measured results only.
