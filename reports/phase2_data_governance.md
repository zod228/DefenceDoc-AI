# DefenceDoc-AI — Phase 2 Data Governance & Review Guide

**Date:** 2026-12-02  
**Register File:** `data/source_register.csv`

---

## 1. Source Register Audit (`data/source_register.csv`)

Updated schema: `source_name, document_name, document_type, source_url, download_date, licence_or_terms, review_status`.

| `source_name` | `document_name` | `document_type` | `source_url` | `download_date` | `licence_or_terms` | `review_status` |
|---|---|---|---|---|---|---|
| Department of Defence Production, Ministry of Defence (India) | DAP 2020 | Defence Procurement Policy | `https://www.ddpmod.gov.in/en/node/355` | 2026-12-02 | Copyright policy requires prior permission before reproduction; permission not confirmed. See `https://www.ddpmod.gov.in/en/website-policy` | `BLOCKED_PENDING_PERMISSION` |
| Ministry of Defence (India) | MoD Annual Report 2024-25 | Annual Policy Report | `https://mod.gov.in/sites/default/files/Annual-Report-of-MoD-2024-25.pdf` | 2026-12-02 | Verify official terms | `PENDING_REVIEW` |

### Legal & Policy Rationale
- Public URL accessibility does **not** grant permission to redistribute or train models.
- Neither source has documented permission for reuse or model training; therefore **0 sources are approved**, and `data/processed/approved_pages.jsonl` remains empty (`0` pages).
- Per assignment rules, students must **not** contact defence establishments directly; permission questions or alternative open-licence sources must be resolved through the assignment coordinator.

---

## 2. Manual Source Approval Workflow

1. Obtain documentary licence/permission evidence (e.g., an explicit open-government licence or coordinator-approved reuse terms).
2. Update the corresponding row in `data/source_register.csv`:
   - Set `licence_or_terms` to the verified licence/permission text (removing words like `pending`, `verify`, `unverified`, `unknown`, `tbd`).
   - Change `review_status` to `APPROVED` (or `REJECTED` if not permitted).
3. Rebuild and validate the runtime corpus:
   ```powershell
   .\.venv\Scripts\python.exe src/preprocessing/build_approved_dataset.py
   .\.venv\Scripts\python.exe src/preprocessing/check_dataset.py
   ```
4. Inspect `data/processed/scope_review.csv` for any conservative keyword flags and apply confirmed exclusions via `src/preprocessing/apply_scope_rejections.py`.

---

## 3. Acronym Verification & Disambiguation Review Guide

Once `approved_pages.jsonl` has approved pages, run:
```powershell
.\.venv\Scripts\python.exe src/preprocessing/build_acronym_dataset.py
```

For each row in `data/processed/acronym/acronym_candidates.csv`:
1. Verify `acronym` against `document_context`, `document_id`, `source_file`, and `page_number` in the cited source PDF.
2. Fill `full_form` with the **exact** official expansion from the cited document (do not guess).
3. Fill `contextual_meaning` with a concise procurement-specific explanation grounded in the document.
4. Fill `civilian_meaning` and `disambiguation_notes` when a term has a different civilian/general meaning (e.g., `QR` = Qualitative Requirements vs. Quick Response; `L1` = Lowest Responsive Bidder vs. Layer 1 / Level 1; `ToT` = Transfer of Technology; `AoN` = Acceptance of Necessity; `GSQR` = General Staff Qualitative Requirements).
5. Record the exact page/section in `verification_source`.
6. Set `review_status` to `APPROVED` only after verification (or `REJECTED` for false positives). `src/assistant_core.py` ignores all non-`APPROVED` rows.

---

## 4. Summarisation Reference Review Guide

Once `approved_pages.jsonl` has approved pages, run:
```powershell
.\.venv\Scripts\python.exe src/preprocessing/build_summary_dataset.py
```

For each row in `data/processed/summarization/summary_candidates.csv`:
1. Check `passage_text` against the cited `document_id` and `page_number`.
2. Author a human-reviewed `reference_summary` (<= 120 words) that preserves all dates, figures, names, and technical terms without adding unsupported facts.
3. Change `verification_status` from `PENDING` to `APPROVED` only after human review.
