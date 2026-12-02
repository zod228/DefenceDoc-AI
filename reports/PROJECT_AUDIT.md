# DefenceDoc-AI — Project Audit (Phase 1)

**Audit Date:** 2026-12-02  
**Workspace:** `D:\study\DefenceDoc-AI\DefenceDoc-AI`  
**Python Environment Checked:** `.venv` (Python 3.14.7, Windows 11 64-bit)

---

## 1. Executive Summary

DefenceDoc-AI is currently a **working offline lexical/extractive baseline** with strong governance, provenance, and scope-refusal gates, plus **unexercised scaffolding for optional local Small Language Model (SLM) inference and LoRA/QLoRA fine-tuning**.

It does **not** yet contain:
- Approved runtime pages (`data/processed/approved_pages.jsonl` has **0 lines** because `data/source_register.csv` marks both sources `Pending review`).
- Verified acronym expansions (`data/processed/acronym/acronym_candidates.csv` has **0 rows**).
- Authored summarization references (`data/processed/summarization/summary_candidates.csv` has **0 rows**).
- Training data (`data/training/sft_train.jsonl` does not exist) or a 100-item held-out test set (`data/test/test_cases.jsonl` does not exist).
- Local base model weights or LoRA adapters (`models/` is empty).
- Vector/semantic RAG retrieval (FAISS / Sentence Transformers), Streamlit UI, or SLM runtime dependencies (`torch`, `transformers`, `peft`, `bitsandbytes`, `faiss-cpu`, `sentence-transformers`) installed in `.venv`.

---

## 2. Inventory of Existing Implementation

### 2.1 Source Modules (`src/` and `demo/`)

| File | Status | What Is Implemented | Notes / Gaps |
|---|---|---|---|
| `src/assistant_core.py` | **Implemented (Baseline)** | `load_pages`, `load_verified_acronyms`, `split_sentences`, `answer_question`, `summarize_pages`, `expand_acronyms`, `Evidence`, `AssistantResponse`. | Lexical overlap + specificity scoring (`0.8 * coverage + 0.2 * specificity`); extractive summary capped at 120 words; strict citation format `[document_id, p. N]`. No semantic/dense retrieval. |
| `src/scope.py` | **Implemented** | `SCOPE_EXCLUSION_PATTERNS`, `PROMPT_REFUSAL_PATTERNS`, `scope_exclusion_reason`, `prompt_refusal_reason`. | Conservative regex-based scope/safety checks covering munitions, targeting/fire-control, guidance, CBRN, offensive cyber, operational locations, weapon construction, classified/leaked/export-controlled prompts. |
| `src/slm.py` | **Implemented (Untested with real weights)** | `LocalSLM`, `SLMUnavailableError`. Offline HuggingFace env vars (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), `local_files_only=True`, `trust_remote_code=False`, 4-bit/8-bit `BitsAndBytesConfig`, optional PEFT adapter loading, grounded `answer()`, `summarize()`, `explain_acronyms()`. | Not exercised against actual weights. `torch`/`transformers`/`peft`/`bitsandbytes` are not installed in `.venv`. |
| `src/acronym/acronym_expander.py` | **Implemented (Thin wrapper)** | `expand_text()` calling `expand_acronyms()` with `load_verified_acronyms()`. | No contextual disambiguation model; relies solely on exact regex match against `APPROVED` rows in CSV. |
| `src/summarizer/summarizer.py` | **Implemented (Thin wrapper)** | `summarize_document()` calling `summarize_pages()`. | Extractive only; no abstractive SLM summarization unless `LocalSLM.summarize()` is invoked. |
| `src/preprocessing/pdf_extractor.py` | **Implemented** | Extracts text page-by-page via PyMuPDF (`fitz`) into `data/raw/extracted_review/*_review.txt`. | No OCR for scanned pages; no table/layout structure preservation. |
| `src/preprocessing/clean_text.py` | **Implemented** | Splits `--- PAGE N ---` markers, normalizes whitespace/newlines, writes `data/processed/review_candidates.csv`. | Does not strip running headers/footers or repair hyphenated line wraps. |
| `src/preprocessing/import_reviewed_workbook.py` | **Implemented** | Imports `Reviewed Pages` sheet from `.xlsx` by exact `(document_id, source_file, page_number)` identity without overwriting extracted text; creates `.pre_import_backup.csv`. | Working and unit-tested. |
| `src/preprocessing/apply_scope_rejections.py` | **Implemented** | Applies manual rejections from `scope_review.csv` to `review_candidates.csv`; creates `.pre_scope_backup.csv`. | Working and unit-tested. |
| `src/preprocessing/build_approved_dataset.py` | **Implemented** | Enforces **both** page-level `APPROVED` status and `source_register.csv` `APPROVED` status (with valid `source_url` and non-pending `licence_or_terms`), plus `scope_exclusion_reason` filtering; outputs `approved_pages.jsonl` and `scope_review.csv`. | Working and unit-tested. |
| `src/preprocessing/check_dataset.py` | **Implemented** | Prints page/word counts for `approved_pages.jsonl`. | Reports `0` pages currently. |
| `src/preprocessing/build_acronym_dataset.py` | **Implemented** | Regex scan over `approved_pages.jsonl` for candidate acronyms, writes `acronym_candidates.csv` with `PENDING` status. | Produces 0 rows while `approved_pages.jsonl` is empty. |
| `src/preprocessing/build_summary_dataset.py` | **Implemented** | Chunks `approved_pages.jsonl` into 500–1200 word passages in `summary_candidates.csv` with `PENDING` status. | Produces 0 rows while `approved_pages.jsonl` is empty. |
| `src/training/train_lora.py` | **Implemented (Unrun)** | Offline LoRA/QLoRA training script using `Trainer`, `LoraConfig(r=8, alpha=16)`, provenance check against `approved_pages.jsonl`, 100-case held-out exact-overlap check, parameter cap check (`1.5B` LoRA / `3B` QLoRA). | Unrun; lacks `sft_train.jsonl`, `test_cases.jsonl`, local model weights, and ML dependencies. |
| `src/evaluation/evaluate.py` | **Implemented** | Evaluates `ask`, `summarize`, `acronym`, `refusal` modes against a mandatory 100-case `test_cases.jsonl` and optional 20–30 prompt `refusal_prompts.jsonl`. | Only tests baseline rules (`answer_question`, `summarize_pages`, `expand_acronyms`), not `LocalSLM` or ROUGE/BERTScore/latency/VRAM. |
| `src/evaluation/evaluate_refusals.py` | **Implemented** | Runs the 25-prompt `data/test/refusal_prompts.jsonl` suite against deterministic baseline rules; saves `reports/refusal_evaluation.json`. | Does not evaluate SLM generation refusal. |
| `src/evaluation/benchmark_slm.py` | **Implemented (Unrun)** | Measures generated tokens/sec and peak CUDA memory for `LocalSLM`. | Unrun (no local model weights or PyTorch). |
| `demo/app.py` | **Implemented (CLI only)** | CLI subcommands: `status`, `ask`, `summarize`, `acronyms`, `slm-ask`, `slm-summarize`, `slm-acronyms`. | No Streamlit web UI exists. |

### 2.2 Folders That Exist Without Deliverable Artifacts

- `models/`: **Empty** (no base model weights, no LoRA adapters).
- `notebooks/`: **Empty** (no exploratory, training, or evaluation notebooks).
- `data/training/`: Contains only `README.md` (no `sft_train.jsonl`).
- `data/test/`: Contains `README.md` and `refusal_prompts.jsonl` (25 prompts); no `test_cases.jsonl` (100 cases).

### 2.3 Dataset & Metadata Audit

| Artifact | Current Count / State | Details |
|---|---|---|
| `data/raw/` | 2 PDFs | `DAP_2020.pdf`, `MoD_Annual_Report_2024_25.pdf`, plus `extracted_review/*_review.txt`. |
| `data/source_register.csv` | 2 rows, **Pending review** | `DAP 2020` (copyright policy requires prior permission; not confirmed) and `MoD Annual Report 2024-25` (terms not verified). Missing `document_type` column requested by Phase 1 spec. |
| `data/processed/review_candidates.csv` | **677 rows** | Per `reports/technical_report.md`: 632 `APPROVED`, 45 `REJECTED` (29 workbook rejections + 16 scope rejections). |
| `data/processed/approved_pages.jsonl` | **0 lines** | Empty because `source_register.csv` entries are still `Pending review`. |
| `data/processed/scope_review.csv` | **0 rows** | Empty header only. |
| `data/processed/acronym/acronym_candidates.csv` | **0 rows** | Empty header only. |
| `data/processed/summarization/summary_candidates.csv` | **0 rows** | Empty header only. |
| `data/test/refusal_prompts.jsonl` | **25 prompts** | All 25 out-of-scope prompts pass deterministic refusal checks. |

---

## 3. Bugs, Dependency & Environment Findings

1. **Initial `.venv` Broken Path (Resolved)**:
   - The original `.venv` referenced `C:\Users\rajde\AppData\Local\Python\pythoncore-3.15-64\python.exe`, which did not exist on this host. Recreating `.venv` with Python 3.14.7 and installing `requirements.txt` (`PyMuPDF 2.2`, `openpyxl 3.1.5`) restored test execution.
2. **`LocalSLM` Adapter Validation & `max_words` Forwarding (Resolved in `src/slm.py`)**:
   - `LocalSLM.__init__` previously did not validate `adapter_dir.is_dir()` before passing it to `PeftModel.from_pretrained`.
   - `LocalSLM.summarize` previously hardcoded `max_words=120` in `summarize_pages(...)` instead of forwarding the `max_words` argument. Both are now fixed and covered by unit tests.
3. **Test Schema Example Mismatch (Resolved in `data/test/README.md`)**:
   - `data/test/README.md` previously showed `"expected_acronyms":["AoN"]`, while `src/evaluation/evaluate.py` requires `"expected_expansions":{"AoN":"Acceptance of Necessity"}`. Updated to match the evaluator.
4. **Python Version vs. `requirements-slm.txt` Compatibility Risk**:
   - The host has **Python 3.14.7**. `requirements-slm.txt` explicitly notes: *"Install in Python 3.10-3.13 on Colab/Kaggle/Linux with a compatible PyTorch build."* Prebuilt PyTorch/CUDA and `bitsandbytes` wheels for Windows Python 3.14 may be unavailable or unstable. A dedicated **Python 3.11 or 3.12** environment will likely be required for Phase 4+ SLM training/quantization.
5. **Missing SLM & RAG Dependencies**:
   - `.venv` currently has **no** `torch`, `transformers`, `peft`, `datasets`, `accelerate`, `bitsandbytes`, `sentence-transformers`, `faiss-cpu`, or `streamlit` (system Python has `streamlit 1.67.0` only).

---

## 4. Offline Inference & Hardware Compatibility Assessment

### 4.1 Observed Host Hardware

| Resource | Measured Value |
|---|---|
| **OS** | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| **CPU** | Intel64 (10 physical cores / 16 logical processors) |
| **System RAM** | **15.69 GB** total (~2.60 GB available during audit) |
| **GPU** | **NVIDIA GeForce RTX 3050** — **6144 MiB (6 GB VRAM)**, Driver 581.95, CUDA 13.0 |
| **Disk Free** | 430.15 GB |

### 4.2 Compatibility Analysis

- **Offline Inference Support**:
  - **Baseline (`src/assistant_core.py`, `demo/app.py`)**: 100% offline, CPU-only, zero network calls.
  - **SLM (`src/slm.py`)**: Enforces `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`, and `trust_remote_code=False`. Offline inference is architecturally supported once weights and packages are cached locally.
- **6 GB VRAM GPU / 16 GB RAM Constraints**:
  - **Important**: This machine has a **6 GB VRAM GPU** (not 8 GB).
  - **Models <= 1.5B (e.g., Qwen2.5-0.5B, Qwen2.5-1.5B, SmolLM2-1.7B)**:
    - **Inference**: Fits comfortably in 6 GB VRAM in FP16/BF16 (~1–3 GB) or 4-bit (~0.5–1.2 GB), and also runs on CPU as a fallback.
    - **LoRA/QLoRA Training**: 0.5B–1.5B LoRA/QLoRA with `per_device_train_batch_size=1`, `gradient_checkpointing=True`, and `max_length <= 512–1024` fits within 6 GB VRAM (4-bit QLoRA recommended for 1.5B).
  - **Models 1.5B–3B (e.g., Qwen2.5-3B, Phi-3.5-mini / Llama-3.2-3B)**:
    - **Inference**: Requires **4-bit quantization** (~2–2.5 GB weights + KV cache) to fit safely in 6 GB VRAM; FP16 (~6+ GB) will OOM on a 6 GB card.
    - **Training**: 3B QLoRA training on 6 GB VRAM is tight due to optimizer states and activations; keep `max_length <= 512`, `paged_adamw_8bit`, or use a `<= 1.5B` model locally (or train 3B on Colab/Kaggle T4 16 GB).
  - **Note on `bitsandbytes` on Windows**: `bitsandbytes` support on Windows has historically lagged Linux; verify `bitsandbytes` 4-bit CUDA kernels on Windows in the Python 3.11/3.12 environment before relying on local QLoRA.

---

## 5. Existing Test Execution Results

Executed on 2026-12-02 in `D:\study\DefenceDoc-AI\DefenceDoc-AI`:

1. **Unit Tests (`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`)**:
   - **Result**: **21 / 21 PASSED** in `0.040s` (`OK`).
   - Covers: lexical retrieval & citations, unsupported refusal, out-of-scope refusal, extractive summary 120-word cap, JSONL validation, verified acronym filtering, `LocalSLM` missing model check & `max_words` cap & acronym fallback, training provenance/overlap gates, parameter estimator, dataset builder approval/scope gates, scope rejection applier, 25-prompt refusal suite, and workbook import.
2. **Refusal Suite (`.\.venv\Scripts\python.exe src/evaluation/evaluate_refusals.py`)**:
   - **Result**: **25 / 25 PASSED** (`refusal_success_rate: 1.0`), saved to `reports/refusal_evaluation.json`.
   - Limitation: Measures deterministic regex refusal rules only, not trained SLM refusal behavior.
3. **Full Task Evaluation (`src/evaluation/evaluate.py`)**:
   - **Not run / Blocked**: `data/test/test_cases.jsonl` (100 cases) and `data/processed/approved_pages.jsonl` (>0 pages) do not exist yet.
