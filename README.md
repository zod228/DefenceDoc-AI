# DefenceDoc-AI

An offline assistant prototype for public defence-procurement documents. The current
baseline performs page-cited sentence retrieval, extractive summarization, and lookup
of manually verified procurement acronyms. It uses no network service and runs on
CPU. It does **not** contain or claim to be a trained Small Language Model (SLM).

## Current status

- **Runnable Offline Baseline**: Lexical/TF-IDF hybrid retrieval (`src/assistant_core.py`, `src/retrieval/`), extractive document & page-wise summarization (`src/summarizer/summarizer.py`), contextual procurement acronym expansion & disambiguation (`src/acronym/acronym_expander.py`), page-by-page PyMuPDF extraction (`src/preprocessing/pdf_extractor.py`), and a 4-tab Streamlit UI (`demo/streamlit_app.py`).
- **Governance Gate**: The runtime corpus (`data/processed/approved_pages.jsonl`) currently has **0 pages** because `DAP 2020` is `BLOCKED_PENDING_PERMISSION` and `MoD Annual Report 2024-25` is `PENDING_REVIEW` in `data/source_register.csv`. All 632 page-approved `DAP 2020` rows in `review_candidates.csv` are blocked until source permissions are resolved.
- **Acronyms**: `acronym_candidates.csv` has 0 corpus-approved rows; `src/acronym/acronym_expander.py` also provides a clearly labeled `REFERENCE_VERIFIED` 12-term public procurement glossary (`AoN`, `GSQR`, `QR`, `ToT`, `L1`, `RFP`, `CNC`, `DAC`, `DAP`, `DPP`, `OFT`, `NCNC`) for offline demo use without modifying `acronym_candidates.csv`.
- **Test Sets**: `data/test/refusal_prompts.jsonl` (25 prompts) passes 25/25 deterministic refusal checks. `data/test/test_cases.jsonl` (corpus-derived) has `0/100` items; a separate synthetic 100-item evaluation proposal is provided in `evaluation/test_cases_100.jsonl`.
- **SLM Status**: `src/slm.py` and `src/training/train_lora.py` implement offline Transformers/PEFT/4-bit/8-bit loading and LoRA/QLoRA training gates, but **no base model weights, LoRA adapters, or trained SLM metrics exist** in this repository.

## Setup

Use Python 3.10 or later. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install streamlit
```

The baseline demo, PDF extractor, hybrid lexical RAG, and tests use Python 3.14, PyMuPDF, openpyxl, and Streamlit (for the web UI). No model download or GPU is needed for the current baseline. Optional SLM training/inference dependencies are listed separately in `requirements-slm.txt`; the repository does not include base-model weights or trained adapters.

## Run the Streamlit Offline UI

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run demo/streamlit_app.py
```

The 4-tab Streamlit UI provides:
- **Dashboard**: System status, approved corpus counts, model availability, and host hardware summary.
- **Acronym Expander**: Contextual expansion and civilian-vs-defence disambiguation for `AoN`, `GSQR`, `QR`, `ToT`, `L1`, `RFP`, `CNC`, `DAC`, `DAP`, `DPP`, `OFT`, `NCNC`, plus any corpus-`APPROVED` entries.
- **Document Summariser**: In-memory PDF upload, page-by-page extraction, page selection, document/page-wise extractive summaries, and word counts.
- **Document Question Answering**: Evidence-grounded Q&A with hybrid RAG chunks, page citations, and scope/evidence refusals.

## Review the data before use

1. Check each entry in `data/source_register.csv`. Verify the official source and its
	applicable terms, record the decision, and change `review_status` to `APPROVED`
	only when authorized for this use. Otherwise leave it pending or mark it rejected.
	If page decisions have been supplied in the reviewed workbook, import them by
	exact document/source/page identity (the extracted text is not overwritten):

	```powershell
	python src/preprocessing/import_reviewed_workbook.py "C:\path\to\DefenceDoc_AI_reviewed_candidates_FINAL.xlsx"
	```

	The importer creates `review_candidates.pre_import_backup.csv` once and rejects
	missing, duplicate, or extra page identities.
2. Review every row in `data/processed/review_candidates.csv`. Mark clean, relevant
	pages `APPROVED`; mark unsuitable pages `REJECTED` and give an `exclusion_reason`.
	Do not approve a page just to make the demo produce results.
3. Generate the runtime corpus:

	```powershell
	python src/preprocessing/build_approved_dataset.py
	python src/preprocessing/check_dataset.py
	```

	The builder independently checks the source register. Pending, rejected, or
	unregistered sources cannot enter the approved JSONL file. Potential scope hits
	are omitted from the runtime corpus and listed in `data/processed/scope_review.csv`
	for human review; keyword hits are flags, not automatic findings of prohibited
	content.
4. Generate acronym candidates and summary passages for human review:

	```powershell
	python src/preprocessing/build_acronym_dataset.py
	python src/preprocessing/build_summary_dataset.py
	```

	Verify each acronym's full form and contextual meaning against its cited source.
	Mark only verified rows `APPROVED` in
	`data/processed/acronym/acronym_candidates.csv`. Summary candidates are training
	or evaluation material only after their reference summaries have been authored
	and checked; the runtime summarizer does not use this CSV.

## Run the offline demo

```powershell
python demo/app.py status
python demo/app.py ask "What does the approved source say about procurement planning?"
python demo/app.py summarize DAP_2020_review --sentences 5
python demo/app.py acronyms "AoN is referenced in this passage."
```

Use an exact `document_id` from the approved JSONL file with `summarize`. Answers
consist of verbatim source sentences with document and page citations. When evidence
is missing, the assistant returns a refusal rather than generating an answer.

## Optional Local SLM

The SLM backend loads only model files already present on disk and sets Hugging Face
offline mode. It never downloads model files during inference or training. Use a
supported Python environment for the ML dependencies (the current project interpreter
may not have compatible PyTorch wheels):

```powershell
python -m pip install -r requirements-slm.txt
```

Prepare the reviewed JSONL training examples described in `data/training/README.md`,
the approved corpus, and the exactly 100-item held-out test set. Obtain a permitted
base model separately and place it in a local directory. For a model at or below 1.5B
parameters, run LoRA:

```powershell
python src/training/train_lora.py --base-model "C:\models\Qwen2.5-0.5B" --training-data data/training/sft_train.jsonl --test-data data/test/test_cases.jsonl
```

The optional `--qlora` mode requires a compatible CUDA/bitsandbytes setup and allows
up to 3B parameters, subject to the assignment memory limit. Training refuses to run
when the approved corpus, provenance, test-set size, or exact-overlap checks fail.
Its overlap check detects identical normalized input strings; it does not prove that
all paraphrase or passage-level contamination is absent.

Run the local model with approved evidence and optional CUDA quantization:

```powershell
python demo/app.py slm-ask "What does the approved source say about procurement planning?" --model-dir "C:\models\Qwen2.5-0.5B" --adapter-dir models/defencedoc-lora/adapter --quantization 4bit
python demo/app.py slm-summarize DAP_2020_review --model-dir "C:\models\Qwen2.5-0.5B" --adapter-dir models/defencedoc-lora/adapter --quantization 4bit
python demo/app.py slm-acronyms "AoN was granted for this proposal." --model-dir "C:\models\Qwen2.5-0.5B" --adapter-dir models/defencedoc-lora/adapter --quantization 4bit
```

SLM acronym explanations are restricted to manually verified dictionary entries; an
unverified or unknown acronym is not expanded by generation.

Measure generated tokens/second and peak CUDA memory on the target machine:

```powershell
python src/evaluation/benchmark_slm.py --model-dir "C:\models\Qwen2.5-0.5B" --adapter-dir models/defencedoc-lora/adapter --quantization 4bit
```

These commands cannot produce results until permitted source data, verified training
examples, the held-out set, compatible ML dependencies, and local model weights are
available. Do not report estimates as measurements.

## Tests and evaluation

Run the unit tests:

```powershell
python -m unittest discover -s tests -v
```

Run the 25-prompt scope/refusal suite independently of the 100-item task set:

```powershell
python src/evaluation/evaluate_refusals.py
```

This measures only deterministic baseline rules, not a trained model's refusal
behavior. Inspect `reports/refusal_evaluation.json` and report this limitation. The
suite must be run with an approved-pages file present; no evidence by itself is not
counted as a scope refusal.

Author exactly 100 unique held-out cases using the schema in
`data/test/README.md`, then run:

```powershell
python src/evaluation/evaluate.py
```

The evaluator reports retrieval answerability accuracy, scope refusal accuracy,
expected-term coverage, acronym exact match, ambiguous acronym exact match, extractive
summary source-support rate, and an aggregate check pass rate. These are baseline
metrics, not SLM metrics. Keep expected labels separate from any training data.

For acronym cases, provide `expected_expansions` as a mapping from acronym to exact
full form. Set `ambiguous` to `true` when the civilian meaning differs from the
procurement meaning; the evaluator reports that subset separately. Summary cases
report exact source-sentence support. Since the current baseline is extractive, this
does not replace manual semantic hallucination review.

## Limitations and next work

The current summary is extractive and the question-answering component is lexical
retrieval, not neural generation. This makes source attribution straightforward but
does not provide abstractive summaries, semantic retrieval, or model quantization.
PDF text extraction does not perform OCR; scanned pages and complex table structure
need manual validation. The project is not ready to claim trained-SLM performance
until source terms are approved, page data is curated, verified acronym labels and
100 held-out cases are authored, and a small offline model is trained or adapted and
evaluated. See `reports/model_card.md` and `reports/technical_report.md` for the
current disclosure and report scaffold.
See `reports/submission_checklist.md` for a current, evidence-based completion list.
