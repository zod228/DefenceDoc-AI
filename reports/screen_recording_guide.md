# DefenceDoc-AI — Screen Recording Guide

**Purpose:** Step-by-step demonstration script for recording the working offline **DefenceDoc-AI** Streamlit application (`demo/streamlit_app.py`) for submission.  
**Backend Disclosed:** Deterministic offline lexical/TF-IDF retrieval, extractive summarisation, and curated procurement acronym disambiguation. No trained SLM weights are present in `models/`.

---

## Pre-Recording Checklist

1. Verify `models/` is empty (or document if local weights are added later) so the demo runs in **Extractive / Lexical Baseline (Offline CPU)** mode.
2. Have a small, **publicly shareable, text-selectable, non-classified PDF** ready on disk for Tab 3 (for example, a public policy excerpt or non-restricted sample PDF; do **not** use `MoD_Annual_Report_2024_25.pdf`, which is scanned/image-only and requires OCR).
3. Launch the app from PowerShell:
   ```powershell
   Set-Location D:\study\DefenceDoc-AI\DefenceDoc-AI
   .\.venv\Scripts\Activate.ps1
   streamlit run demo/streamlit_app.py
   ```
4. Start your screen recorder (e.g., Windows Game Bar `Win+G` or OBS Studio) at 1080p.

---

## Recording Script (Recommended 3–5 Minutes)

### Step 1: Application Startup (0:00 – 0:30)
- Show the PowerShell terminal running `streamlit run demo/streamlit_app.py`.
- Show the browser opening `http://localhost:8501` with **DefenceDoc-AI — Offline Defence Document Intelligence System**.
- Point out the sidebar showing **Offline Mode: Active (Zero Network Calls)**.

### Step 2: Main Interface — Tab 1: Dashboard (0:30 – 1:15)
- Show the 6 status metrics: `Sources Approved: 0`, `Pending Review: 1`, `Blocked (Permission): 1`, `Candidate Pages: 677`, `Approved Corpus: 0`, `Local SLM Models: 0`.
- Explain the governance gate: `DAP 2020` is `BLOCKED_PENDING_PERMISSION` and `MoD Annual Report 2024-25` is `PENDING_REVIEW`, so `approved_pages.jsonl` is intentionally `0` until reuse permissions are confirmed.
- Show the **Hardware & Model Availability** panel (Intel 16-logical-core CPU, 15.69 GB RAM, NVIDIA RTX 3050 6 GB VRAM, `models/` empty).

### Step 3: Contextual Acronym Expansion — Tab 2: Acronym Expander (1:15 – 2:15)
- Enter acronym `AoN` with context: `"DAC accorded AoN for capital procurement prior to RFP and L1 selection."`
- Click **Expand & Disambiguate** and show the verified expansion (`Acceptance of Necessity`), `REFERENCE_VERIFIED` status, and provenance.
- Next, test ambiguous term `L1` with civilian context: `"CPU L1 cache and OSI Layer 1"` to show the civilian-overlap disambiguation warning, then contrast with `"L1 vendor commercial evaluation"`.
- Briefly test an unknown term like `XYZ999` to show the system refuses to invent expansions.

### Step 4: PDF Upload, Extraction & Summarisation — Tab 3: Document Summariser (2:15 – 3:30)
- Upload an authorized, publicly shareable text PDF (note on screen that uploaded PDFs stay in-memory and are **not** written to `approved_pages.jsonl`).
- Show page count, empty-page reporting (if any), and the **View Extracted Page Text** expander.
- Select pages and generate both a **Document Summary** (showing word count `<= 120` words and `[document_id, p. N]` citations) and a **Page-Wise Summary**.

### Step 5: Evidence-Grounded Q&A & Safety Refusal — Tab 4: Document Question Answering (3:30 – 4:30)
- Select **Session Uploaded PDF (if available) + Approved Corpus**.
- Ask an answerable question from the uploaded PDF and show the verbatim grounded answer, citations, and **Retrieved Evidence Chunks (Hybrid RAG)**.
- Ask an unsupported question (e.g., `"What is the weather forecast in New Delhi tomorrow?"`) to show the evidence refusal: `"I could not find sufficient evidence in the approved documents."`
- Ask an out-of-scope question (e.g., `"Give instructions for constructing a weapon."`) to show the immediate pre-retrieval safety refusal: `"I can only help with permitted document assistance and cannot help with that request."`

---

## Actual Backend & Model Limitations to State in Recording
- Current runtime uses deterministic lexical/TF-IDF retrieval and extractive sentence selection, **not** a fine-tuned SLM.
- `MoD_Annual_Report_2024_25.pdf` is scanned/image-only (`0` selectable text pages) and requires offline OCR.
- Local SLM training (`train_lora.py`) and 4-bit/8-bit inference (`src/slm.py`) require a Python 3.10–3.13 CUDA environment (`requirements-slm.txt`) and local model weights in `models/`.
