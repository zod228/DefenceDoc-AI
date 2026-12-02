# DefenceDoc-AI — System Architecture (Phase 1)

**Architecture Version:** 1.0 (Planning Baseline)  
**Target Environment:** Fully Offline, Windows 11 / Linux, NVIDIA RTX 3050 (6 GB VRAM) + 16 GB RAM, CPU Fallback

---

## 1. Architectural Principles

1. **Zero Network Access at Runtime**: All models, tokenizers, embedding models, vector indexes, and corpora must load strictly from local disk (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`).
2. **Governance-First Data Pipeline**: No page enters the runtime corpus or RAG index unless both its page-level review and `data/source_register.csv` entry are `APPROVED`, with non-pending legal/usage terms and zero prohibited-scope hits.
3. **Evidence-Grounded Generation**: Both the extractive baseline and the SLM path condition outputs strictly on retrieved, cited passages (`[document_id, p. N]`) or verified acronym entries, refusing when evidence is missing or out of scope.
4. **Hardware-Aware SLM Design (<= 3B Cap, 6 GB VRAM Target)**: Prefer `0.5B–1.5B` models (e.g., `Qwen2.5-0.5B-Instruct` / `Qwen2.5-1.5B-Instruct` or `SmolLM2-1.7B-Instruct`) for local LoRA/QLoRA and CPU fallback; cap any `3B` model to 4-bit quantized inference.

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    PDF["Public PDFs (data/raw/)"] --> ING["1. PDF Ingestion (PyMuPDF)"]
    ING --> CLN["2. Cleaning & Page Candidates (clean_text.py)"]
    CLN --> REV["Human Review & Workbook Import"]
    REG["Source Register (source_register.csv)"] --> GATE["Approval & Scope Gate (build_approved_dataset.py)"]
    REV --> GATE
    GATE --> CORPUS["Approved Corpus (approved_pages.jsonl)"]

    CORPUS --> ACR_GEN["3a. Acronym Candidate Extraction"]
    ACR_GEN --> ACR_CSV["Verified Acronym CSV (APPROVED only)"]
    CORPUS --> SUM_GEN["3b. Summary Passage Chunking"]

    CORPUS --> RAG_IDX["6. Offline RAG Index (SentenceTransformer + FAISS + Lexical Fallback)"]
    USER["User Query / Document"] --> SAFETY["8. Pre-Retrieval Safety & Scope Filter (src/scope.py)"]
    SAFETY -->|Prohibited| REFUSE["Deterministic Scope Refusal"]
    SAFETY -->|Permitted| ROUTER["Task Router"]

    ROUTER -->|Acronym Expansion| ACR_MOD["3. Contextual Acronym Expander"]
    ACR_CSV --> ACR_MOD
    RAG_IDX --> ACR_MOD

    ROUTER -->|Document Q&A / Summary| RET["Hybrid Retriever (FAISS Dense + Lexical BM25/Overlap)"]
    RAG_IDX --> RET
    RET -->|No Evidence| NO_EV["Evidence Refusal"]
    RET -->|Cited Chunks| SLM["4/5/7. Local Quantized SLM + LoRA Adapter (4-bit/8-bit/CPU)"]
    ACR_MOD --> SLM

    SLM --> POST["Post-Generation Scope & Citation Check"]
    POST --> UI["10. Offline Interface (CLI + Streamlit App)"]
    EVAL["9. Evaluation & Benchmarking Harness"] -.-> RET
    EVAL -.-> SLM
    EVAL -.-> SAFETY
```

---

## 3. Ten Core Modules

### Module 1: PDF Ingestion & Extraction (`src/preprocessing/pdf_extractor.py`)
- **Reuse**: Existing PyMuPDF (`fitz`) page-by-page extractor.
- **Enhancements Needed**: Extraction quality diagnostics (character/word density per page, empty/scanned page detection flag, optional layout/block ordering check). OCR remains out of scope unless a local offline OCR engine is explicitly added.

### Module 2: Document Cleaning & Preprocessing (`src/preprocessing/clean_text.py`, `build_approved_dataset.py`)
- **Reuse**: `clean_text.py`, `import_reviewed_workbook.py`, `apply_scope_rejections.py`, `build_approved_dataset.py`, `check_dataset.py`.
- **Enhancements Needed**:
  - Add `document_type` and `source_name` fields to `data/source_register.csv` (and update loader validation while keeping backward compatibility).
  - Add configurable header/footer boilerplate stripping and hyphenated line-break repair without altering figures, dates, or technical terms.

### Module 3: Defence Acronym Dataset & Contextual Expansion (`src/acronym/`)
- **Reuse**: `load_verified_acronyms()`, `expand_acronyms()`, `build_acronym_dataset.py`.
- **Enhancements Needed**:
  - Curate verified defence procurement acronyms (`AoN`, `GSQR`, `QR`, `ToT`, `L1`, `RFP`, `CNC`, `DAC`, `DPP/DAP`, `OFT`, `NCNC`, etc.) with `contextual_meaning` and `disambiguation_notes` (contrasting civilian vs. defence procurement meanings).
  - Implement contextual disambiguation: retrieve surrounding sentence/paragraph context, match against verified entries, and use the fine-tuned SLM (constrained to verified dictionary candidates) to explain the term in context without hallucinating unverified expansions.

### Module 4: SLM Fine-Tuning with LoRA/QLoRA (`src/training/train_lora.py`)
- **Reuse**: Existing provenance gate, 100-case held-out exact-overlap gate, parameter cap check, and `Trainer` + `LoraConfig` pipeline.
- **Enhancements Needed**:
  - Separate `train` (`sft_train.jsonl`), `validation` (`sft_val.jsonl`), and `test` (`test_cases.jsonl`) splits with **document/passage-level leakage checks** (not only exact string match, also n-gram/cosine similarity check).
  - Add validation loss logging (`eval_strategy="epoch"`) and hardware-aware presets for the **6 GB RTX 3050** (e.g., `Qwen2.5-0.5B-Instruct` LoRA FP16/BF16, or `Qwen2.5-1.5B-Instruct` 4-bit QLoRA with `max_length=512`).
  - Include `gate_proj`, `up_proj`, `down_proj`, `k_proj`, `o_proj` in `target_modules` optionally for better task adaptation on small datasets.

### Module 5: Faithful Summarisation (`src/summarizer/summarizer.py`, `src/slm.py`)
- **Reuse**: Extractive baseline (`summarize_pages`, 120-word cap) and `LocalSLM.summarize()`.
- **Enhancements Needed**:
  - Section/passage-level chunked summarization for multi-page documents (map-reduce or top-k salient passage selection) so figures, dates, names, and technical terms are preserved.
  - Post-generation **faithfulness check**: verify numeric tokens, dates, and acronym citations against the retrieved source chunks, falling back to extractive evidence if unsupported claims are detected.

### Module 6: Offline Document Retrieval / RAG (`src/retrieval/` — *New Module*)
- **Purpose**: Replace pure lexical matching with hybrid offline RAG while retaining lexical fallback.
- **Design**:
  - **Chunker**: Overlapping passage chunks (e.g., 250–350 words, 50-word overlap) preserving `document_id`, `source_file`, and `page_number` metadata.
  - **Dense Index**: Local `SentenceTransformer` (e.g., `BAAI/bge-small-en-v1.5` or `all-MiniLM-L6-v2` cached locally, ~90–130 MB) + `FAISS` (`IndexFlatIP` on normalized embeddings) persisted under `data/processed/index/`.
  - **Hybrid Scoring**: Combine FAISS cosine similarity with existing lexical term coverage (`src/assistant_core.py`) so exact procurement acronyms (`AoN`, `L1`, `GSQR`) are never lost in dense embeddings.
  - **CPU Fallback**: Works on CPU in milliseconds for ~600–1000 pages.

### Module 7: Model Quantisation (`src/slm.py`)
- **Reuse**: `BitsAndBytesConfig` 4-bit (`nf4`) and 8-bit paths in `LocalSLM`.
- **Enhancements Needed**:
  - Add CPU-friendly fallback quantization / dtype selection (`float32` on CPU, `bfloat16`/`float16` on GPU when unquantized, `4bit` NF4 on 6 GB CUDA GPU).
  - Add comparative benchmarking across FP16/BF16, 8-bit, and 4-bit on the same held-out set to measure **quantisation quality degradation**.

### Module 8: Safety & Refusal Behaviour (`src/scope.py`, `src/assistant_core.py`, `src/slm.py`)
- **Reuse**: `scope_exclusion_reason()`, `prompt_refusal_reason()`, `SCOPE_REFUSAL`, `REFUSAL`.
- **Enhancements Needed**:
  - Expand adversarial/paraphrase refusal coverage (e.g., indirect phrasing for weapon specs, dual-use targeting parameters, evasion).
  - Add post-generation output guard in `LocalSLM` for both `scope_exclusion_reason` and prompt-leakage/hallucinated-citation checks.

### Module 9: Evaluation & Benchmarking (`src/evaluation/`)
- **Reuse**: `evaluate.py` (100-case gate), `evaluate_refusals.py` (25-prompt suite), `benchmark_slm.py`.
- **Enhancements Needed**:
  - Extend `evaluate.py` to evaluate **both** the baseline and `LocalSLM` (untrained base, quantized variants, fine-tuned LoRA adapter).
  - Add metrics required by specification:
    - Acronym expansion accuracy & contextual disambiguation accuracy (ambiguous subset).
    - Summary factual consistency (ROUGE-L / BERTScore + source-support / NLI or entity/number preservation).
    - Hallucination rate (manual rubric template + automated unsupported-entity/number flag).
    - PDF extraction quality (printable char ratio, empty-page rate, manual spot-check).
    - Latency (ms/query, tokens/sec), peak RAM (psutil RSS), peak VRAM (`torch.cuda.max_memory_allocated()`), and quantization degradation delta.

### Module 10: Offline Demonstration Interface (`demo/app.py`, `demo/streamlit_app.py` — *New*)
- **Reuse**: `demo/app.py` CLI for scripted/headless verification.
- **Enhancements Needed**:
  - Add `demo/streamlit_app.py` (offline Streamlit UI, `streamlit` 1.67.0 already present in system Python; add to optional UI deps) with tabs for:
    1. Corpus & Governance Status (`source_register.csv` + `approved_pages.jsonl` readiness)
    2. Defence Acronym Expander (with context input & verified dictionary lookup)
    3. Faithful Document Summariser (with source citations & word-count gauge)
    4. Grounded Q&A (RAG + SLM / Baseline toggle, model quantization selector)

---

## 4. Recommended Target Folder Structure

```text
DefenceDoc-AI/
├── .venv/                          # Python 3.11/3.12 (SLM) or 3.14 (baseline)
├── data/
│   ├── source_register.csv         # Complete provenance & licence register
│   ├── raw/                        # Original public PDFs & extracted_review/
│   ├── processed/
│   │   ├── review_candidates.csv
│   │   ├── scope_review.csv
│   │   ├── approved_pages.jsonl
│   │   ├── index/                  # Local FAISS index + chunk metadata (offline RAG)
│   │   ├── acronym/
│   │   │   └── acronym_candidates.csv
│   │   └── summarization/
│   │       └── summary_candidates.csv
│   ├── training/
│   │   ├── README.md
│   │   ├── sft_train.jsonl         # Human-curated SFT training split
│   │   └── sft_val.jsonl           # Separate validation split
│   └── test/
│       ├── README.md
│       ├── refusal_prompts.jsonl   # 25-prompt refusal suite
│       └── test_cases.jsonl        # 100-item held-out evaluation set
├── demo/
│   ├── app.py                      # Offline CLI
│   └── streamlit_app.py            # Offline Streamlit UI (Phase 5)
├── models/                         # Local cached base models, embeddings, LoRA adapters
├── notebooks/                      # Reproducible inspection & evaluation notebooks
├── reports/
│   ├── PROJECT_AUDIT.md
│   ├── SYSTEM_ARCHITECTURE.md
│   ├── DEVELOPMENT_ROADMAP.md
│   ├── model_card.md
│   ├── technical_report.md
│   ├── submission_checklist.md
│   └── refusal_evaluation.json
├── src/
│   ├── assistant_core.py
│   ├── scope.py
│   ├── slm.py
│   ├── acronym/
│   ├── evaluation/
│   ├── preprocessing/
│   ├── retrieval/                  # New: chunker, embeddings, FAISS hybrid retriever
│   ├── summarizer/
│   └── training/
├── tests/
│   └── test_assistant_core.py      # Expand with RAG, SLM, and faithfulness tests
├── requirements.txt
└── requirements-slm.txt
```
