"""Offline Streamlit interface for DefenceDoc-AI."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.acronym.acronym_expander import (
    PROCUREMENT_ACRONYM_REFERENCE,
    disambiguate_acronyms,
    get_combined_acronym_registry,
)
from src.assistant_core import (
    ACRONYM_FILE,
    APPROVED_PAGES_FILE,
    SCOPE_REFUSAL,
    answer_question,
    load_pages,
    load_verified_acronyms,
)
from src.preprocessing.check_dataset import validate_all_datasets
from src.preprocessing.pdf_extractor import extract_pdf_pages
from src.retrieval.vector_store import HybridRetriever
from src.scope import prompt_refusal_reason
from src.slm import LocalSLM, SLMUnavailableError
from src.summarizer.summarizer import summarize_by_page, summarize_document


st.set_page_config(
    page_title="DefenceDoc-AI | Offline Defence Document Intelligence System",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean government-document theme (white/light background, navy/blue & subtle grey accents)
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F8FAFC;
        color: #1E293B;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    h1, h2, h3 {
        color: #1B365D;
    }
    .gov-banner {
        background-color: #1B365D;
        color: #FFFFFF;
        padding: 1rem 1.25rem;
        border-radius: 6px;
        margin-bottom: 1rem;
        border-left: 6px solid #0B5ED7;
    }
    .gov-banner h1 {
        color: #FFFFFF !important;
        margin: 0;
        font-size: 1.6rem;
    }
    .gov-banner p {
        color: #E2E8F0;
        margin: 0.25rem 0 0 0;
        font-size: 0.95rem;
    }
    .status-card {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_hardware_summary() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(PROJECT_DIR)
    gpu_info = "Not detected (CPU fallback active)"
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            gpu_info = proc.stdout.strip()
    except Exception:
        pass
    return {
        "os": platform.platform(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": os.cpu_count(),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "gpu": gpu_info,
    }


def list_local_models() -> list[str]:
    models_dir = PROJECT_DIR / "models"
    if not models_dir.is_dir():
        return []
    return sorted(p.name for p in models_dir.iterdir() if p.is_dir())


def _render_header() -> None:
    st.markdown(
        """
        <div class="gov-banner">
            <h1>DefenceDoc-AI</h1>
            <p>Offline Defence Document Intelligence System — Public Procurement &amp; Policy Assistant</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    _render_header()

    validation = validate_all_datasets(PROJECT_DIR)
    counts = validation["counts"]
    local_models = list_local_models()
    approved_pages = load_pages(APPROVED_PAGES_FILE) if APPROVED_PAGES_FILE.exists() else []
    corpus_acronyms = load_verified_acronyms(ACRONYM_FILE)

    if "uploaded_pdf_result" not in st.session_state:
        st.session_state["uploaded_pdf_result"] = None

    with st.sidebar:
        st.header("Navigation & Status")
        st.success("Offline Mode: Active (Zero Network Calls)")
        st.caption(f"Sources Approved: {counts['source_register_approved']} / {counts['source_register_total']}")
        st.caption(f"Sources Pending Review: {counts['source_register_pending']}")
        st.caption(f"Sources Blocked (Permission): {counts['source_register_blocked']}")
        st.caption(f"Candidate Pages: {counts['review_candidates']} ({counts['review_candidates_approved']} page-approved, {counts['review_candidates_rejected']} rejected)")
        st.caption(f"Approved Corpus Pages: {counts['approved_pages']}")
        st.caption(f"Corpus-Verified Acronyms: {counts['acronym_approved']}")
        st.caption(f"Local SLM Directories: {len(local_models)}")

        st.divider()
        st.subheader("Inference Configuration")
        backend_options = ["Extractive / Lexical Baseline (Offline CPU)"]
        if local_models:
            backend_options.append("Local SLM (Offline Transformers)")
        backend = st.radio("Active Backend", backend_options)

        model_dir_input = ""
        adapter_dir_input = ""
        quantization = None
        if backend == "Local SLM (Offline Transformers)":
            model_dir_input = st.text_input(
                "Local base model directory",
                value=str(PROJECT_DIR / "models" / local_models[0]) if local_models else "",
            )
            adapter_dir_input = st.text_input("Optional LoRA adapter directory", value="")
            quant_choice = st.selectbox("Quantization", ["None", "4bit", "8bit"])
            quantization = None if quant_choice == "None" else quant_choice
        else:
            st.info("No local SLM weights detected in models/. Using deterministic offline baseline.")

    tab_dash, tab_acr, tab_sum, tab_qa = st.tabs([
        "Dashboard",
        "Acronym Expander",
        "Document Summariser",
        "Document Question Answering",
    ])

    # TAB 1: Dashboard
    with tab_dash:
        st.subheader("System Overview & Readiness")
        st.write(
            "DefenceDoc-AI provides offline acronym expansion, contextual disambiguation, "
            "faithful document summarisation, PDF extraction, and evidence-grounded Q&A "
            "for publicly accessible, non-classified defence procurement and policy documents."
        )

        col1, col2, col3, col4, col5, col6 = st.columns(6)
        col1.metric("Sources Approved", counts["source_register_approved"])
        col2.metric("Pending Review", counts["source_register_pending"])
        col3.metric("Blocked (Permission)", counts["source_register_blocked"])
        col4.metric("Candidate Pages", counts["review_candidates"])
        col5.metric("Approved Corpus", counts["approved_pages"])
        col6.metric("Local SLM Models", len(local_models))

        left, right = st.columns(2)
        with left:
            st.markdown("#### Approved Corpus & Governance Status")
            st.write(
                f"- **Source Register (`source_register.csv`):** "
                f"{counts['source_register_approved']} approved, "
                f"{counts['source_register_pending']} pending review, "
                f"{counts['source_register_blocked']} blocked pending permission"
            )
            st.write(
                f"- **Candidate Pages (`review_candidates.csv`):** "
                f"{counts['review_candidates']} total "
                f"({counts['review_candidates_approved']} page-approved, "
                f"{counts['review_candidates_rejected']} rejected, "
                f"{counts['review_candidates_pending']} pending)"
            )
            st.write(f"- **Approved Corpus (`approved_pages.jsonl`):** {counts['approved_pages']} pages")
            if validation["governance_blockers"]:
                st.warning("Governance / Data Blockers:")
                for blocker in validation["governance_blockers"]:
                    st.write(f"- {blocker}")
            else:
                st.success("All governance and dataset gates satisfied.")
            st.write(f"- Refusal suite prompts: **{counts['refusal_prompts']}** (`25/25` deterministic rules)")
            st.write(f"- Held-out test cases: **{counts['test_cases']} / 100**")
            st.write(f"- Data leakage detected: **{validation['leakage']['leakage_detected']}**")

        with right:
            st.markdown("#### Hardware & Model Availability")
            hw = get_hardware_summary()
            st.write(f"- **OS:** {hw['os']}")
            st.write(f"- **CPU:** {hw['cpu_cores_physical']} physical / {hw['cpu_cores_logical']} logical cores")
            st.write(f"- **System RAM:** {hw['ram_total_gb']} GB total ({hw['ram_available_gb']} GB available)")
            st.write(f"- **GPU:** {hw['gpu']}")
            st.write(f"- **Disk Free:** {hw['disk_free_gb']} GB")
            st.write(
                f"- **Local SLM Weights (`models/`):** "
                f"{', '.join(local_models) if local_models else 'None cached (extractive baseline active)'}"
            )

    # TAB 2: Acronym Expander
    with tab_acr:
        st.subheader("Defence Acronym Expander & Contextual Disambiguation")
        st.caption(
            "Supports AoN, GSQR, QR, ToT, L1, RFP, CNC, DAC, DAP, DPP, OFT, NCNC, "
            "plus any APPROVED entries in data/processed/acronym/acronym_candidates.csv."
        )

        col_a, col_b = st.columns([1, 2])
        with col_a:
            acronym_input = st.text_input(
                "Acronym or term",
                placeholder="e.g., AoN, L1, QR, ToT, CNC",
            )
        with col_b:
            context_input = st.text_area(
                "Surrounding document context",
                placeholder="e.g., DAC accorded AoN for capital procurement prior to RFP and L1 selection.",
                height=90,
            )

        include_ref = st.checkbox(
            "Include curated public procurement reference glossary when corpus CSV has 0 approved rows",
            value=True,
        )

        if st.button("Expand & Disambiguate", key="acr_btn"):
            query_text = f"{acronym_input.strip()} {context_input.strip()}".strip()
            if not query_text:
                st.warning("Enter an acronym or surrounding context.")
            else:
                matches = disambiguate_acronyms(
                    query_text,
                    include_reference=include_ref,
                )
                if not matches:
                    st.info(
                        "Unverified or unknown acronym: no verified expansion found. "
                        "DefenceDoc-AI does not invent expansions."
                    )
                else:
                    for item in matches:
                        with st.container(border=True):
                            st.markdown(f"### {item['acronym']} — {item['full_form']}")
                            st.write(f"**Verification Status:** `{item['verification_status']}`")
                            st.write(f"**Contextual Meaning (Defence Procurement):** {item['contextual_meaning'] or 'Not supplied'}")
                            st.write(f"**Civilian Meaning (Disambiguation):** {item['civilian_meaning'] or 'None recorded'}")
                            st.write(f"**Disambiguation Explanation:** {item['disambiguation_notes']}")
                            st.caption(f"Provenance: {item['provenance']}")

        with st.expander("View Supported Procurement Reference Terms"):
            st.table([
                {
                    "Acronym": entry["acronym"],
                    "Full Form": entry["full_form"],
                    "Status": entry["verification_status"],
                }
                for entry in PROCUREMENT_ACRONYM_REFERENCE.values()
            ])

    # TAB 3: Document Summariser
    with tab_sum:
        st.subheader("Faithful Document Summariser & PDF Extractor")
        st.info(
            "Upload only publicly shareable, non-classified PDFs. Uploaded PDFs are processed "
            "in-memory for this session and are NOT added to data/processed/approved_pages.jsonl."
        )

        uploaded_file = st.file_uploader("Upload a public PDF document", type=["pdf"])
        if uploaded_file is not None:
            doc_id = Path(uploaded_file.name).stem
            extracted = extract_pdf_pages(uploaded_file.getvalue(), document_id=doc_id)
            st.session_state["uploaded_pdf_result"] = extracted

        extracted_data = st.session_state.get("uploaded_pdf_result")
        active_pages: list[dict[str, Any]] = []
        active_doc_id = ""

        if extracted_data is not None:
            active_doc_id = extracted_data["document_id"]
            if extracted_data["errors"]:
                for err in extracted_data["errors"]:
                    st.error(err)
            if extracted_data["empty_pages"]:
                st.warning(
                    f"Empty/non-text pages skipped ({len(extracted_data['empty_pages'])}): "
                    f"{extracted_data['empty_pages'][:20]}"
                )
            st.success(
                f"Extracted {len(extracted_data['pages'])} text pages out of "
                f"{extracted_data['total_pages']} total pages from `{active_doc_id}`."
            )
            active_pages = extracted_data["pages"]
        elif approved_pages:
            doc_ids = sorted({str(p["document_id"]) for p in approved_pages})
            active_doc_id = st.selectbox("Or select an approved corpus document", doc_ids)
            active_pages = [p for p in approved_pages if p["document_id"] == active_doc_id]
        else:
            st.info("Upload a public PDF above to extract and summarize pages.")

        if active_pages:
            page_numbers = [int(p["page_number"]) for p in active_pages]
            col_p1, col_p2, col_p3 = st.columns(3)
            with col_p1:
                summary_mode = st.selectbox("Summary Mode", ["Document Summary", "Page-Wise Summary"])
            with col_p2:
                selected_pages = st.multiselect(
                    "Select pages (leave empty for all)",
                    options=page_numbers,
                    default=page_numbers[: min(5, len(page_numbers))],
                )
            with col_p3:
                max_words = st.slider("Max summary words", 40, 120, 120)

            target_pages = (
                [p for p in active_pages if int(p["page_number"]) in set(selected_pages)]
                if selected_pages
                else active_pages
            )

            with st.expander("View Extracted Page Text"):
                for p in target_pages[:10]:
                    st.markdown(f"**[{p['document_id']}, p. {p['page_number']}]** ({p['word_count']} words)")
                    st.text(p["text"][:1500] + ("..." if len(p["text"]) > 1500 else ""))

            if st.button("Generate Faithful Summary", key="sum_btn") and target_pages:
                if summary_mode == "Page-Wise Summary":
                    page_summaries = summarize_by_page(target_pages, max_sentences_per_page=2, max_words_per_page=max_words)
                    for item in page_summaries:
                        st.markdown(f"**Page {item['page_number']}** (`{item['word_count']}` words)")
                        st.write(item["summary"])
                else:
                    if backend == "Local SLM (Offline Transformers)" and model_dir_input:
                        try:
                            slm = LocalSLM(
                                Path(model_dir_input),
                                adapter_dir=Path(adapter_dir_input) if adapter_dir_input.strip() else None,
                                quantization=quantization,
                            )
                            response = slm.summarize(target_pages, max_words=max_words)
                        except SLMUnavailableError as error:
                            st.error(str(error))
                            response = summarize_document(target_pages, max_sentences=5, max_words=max_words)
                    else:
                        response = summarize_document(target_pages, max_sentences=5, max_words=max_words)

                    st.markdown("#### Summary Output")
                    st.write(response.answer)
                    word_count = len(response.answer.split())
                    st.caption(f"Output word count (including citations): {word_count} words | Citations: {len(response.evidence)}")

    # TAB 4: Document Question Answering
    with tab_qa:
        st.subheader("Evidence-Grounded Document Question Answering")
        qa_source = st.radio(
            "Knowledge Source",
            ["Approved Corpus Only", "Session Uploaded PDF (if available) + Approved Corpus"],
            horizontal=True,
        )
        qa_pages = list(approved_pages)
        if qa_source.startswith("Session Uploaded") and st.session_state.get("uploaded_pdf_result"):
            qa_pages.extend(st.session_state["uploaded_pdf_result"]["pages"])

        question = st.text_input(
            "Ask a question about procurement or policy documents:",
            placeholder="e.g., What is the role of the Acquisition Wing or AoN?",
        )

        if st.button("Retrieve & Answer", key="qa_btn") and question.strip():
            if prompt_refusal_reason(question):
                st.error(SCOPE_REFUSAL)
            elif not qa_pages:
                st.warning(
                    "No approved corpus pages are available and no session PDF is uploaded. "
                    "Upload a public PDF in the Document Summariser tab or resolve source_register.csv."
                )
            else:
                retriever = HybridRetriever.from_pages(qa_pages)
                rag_hits = retriever.search(question, top_k=3)

                if backend == "Local SLM (Offline Transformers)" and model_dir_input:
                    try:
                        slm = LocalSLM(
                            Path(model_dir_input),
                            adapter_dir=Path(adapter_dir_input) if adapter_dir_input.strip() else None,
                            quantization=quantization,
                        )
                        response = slm.answer(question, qa_pages)
                    except SLMUnavailableError as error:
                        st.error(str(error))
                        response = answer_question(question, qa_pages)
                else:
                    response = answer_question(question, qa_pages)

                if response.supported:
                    st.markdown("#### Grounded Answer")
                    st.write(response.answer)
                else:
                    st.warning(response.answer)

                if rag_hits:
                    with st.expander("Retrieved Evidence Chunks (Hybrid RAG)"):
                        for chunk, score in rag_hits:
                            st.markdown(f"**{chunk.citation}** (score: `{score:.3f}`)")
                            st.write(chunk.text)


if __name__ == "__main__":
    main()
