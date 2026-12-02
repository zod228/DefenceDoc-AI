"""Generate 7 publication-grade research figures from actual DefenceDoc-AI project data."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT_DIR = Path(__file__).resolve().parents[2]
FIG_DIR = Path(__file__).resolve().parent

# Consistent academic palette (white background, navy, blue, teal, slate, amber, crimson)
NAVY = "#1B365D"
BLUE = "#0B5ED7"
TEAL = "#0D9488"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"
LIGHT_BLUE = "#EFF6FF"
LIGHT_TEAL = "#F0FDFA"
LIGHT_AMBER = "#FFFBEB"
AMBER = "#D97706"
CRIMSON = "#DC2626"
LIGHT_RED = "#FEF2F2"
BORDER = "#CBD5E1"


def _configure_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": "#1E293B",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#1E293B",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
    })


def _save(fig: plt.Figure, stem: str) -> None:
    png_path = FIG_DIR / f"{stem}.png"
    svg_path = FIG_DIR / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = LIGHT_BLUE,
    ec: str = NAVY,
    lw: float = 1.4,
    ls: str = "-",
    title_color: str = NAVY,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=7.6, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color=title_color)


def _arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = NAVY, ls: str = "-") -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        color=color,
        linewidth=1.3,
        linestyle=ls,
    )
    ax.add_patch(arr)


def figure_01_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "Figure 1: DefenceDoc-AI System Architecture", ha="center", va="center", fontsize=13, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.915, "Solid boxes: Implemented & tested offline baseline  |  Dashed boxes: Optional/planned SLM (no weights cached)", ha="center", va="center", fontsize=8.8, color=SLATE)

    # Top row: UI & Inputs
    _draw_box(ax, 0.04, 0.72, 0.24, 0.13, "User Interface", "Streamlit 4-Tab UI & CLI\n(demo/streamlit_app.py, app.py)", fc=LIGHT_BLUE, ec=NAVY)
    _draw_box(ax, 0.36, 0.72, 0.26, 0.13, "PDF / Document Input", "Session Public PDF Upload\n(No auto-add to corpus)", fc=LIGHT_BLUE, ec=NAVY)
    _draw_box(ax, 0.70, 0.72, 0.26, 0.13, "Extraction & Preprocessing", "PyMuPDF + clean_text.py\n(Page provenance preserved)", fc=LIGHT_BLUE, ec=NAVY)

    _arrow(ax, 0.28, 0.785, 0.36, 0.785)
    _arrow(ax, 0.62, 0.785, 0.70, 0.785)

    # Middle row: Safety & Core Engines
    _draw_box(ax, 0.04, 0.48, 0.24, 0.14, "Scope & Safety Filter", "src/scope.py (25/25 rules)\nPre- & post-retrieval gate", fc=LIGHT_RED, ec=CRIMSON, title_color=CRIMSON)
    _draw_box(ax, 0.36, 0.48, 0.26, 0.14, "Contextual Acronym Expander", "12-term Ref + APPROVED CSV\nDefence vs. civilian scoring", fc=LIGHT_TEAL, ec=TEAL, title_color=TEAL)
    _draw_box(ax, 0.70, 0.48, 0.26, 0.14, "Lexical / Hybrid Retrieval", "assistant_core.py + HybridRetriever\n(TF-IDF active; FAISS optional)", fc=LIGHT_TEAL, ec=TEAL, title_color=TEAL)

    _arrow(ax, 0.16, 0.72, 0.16, 0.62)
    _arrow(ax, 0.28, 0.55, 0.36, 0.55)
    _arrow(ax, 0.83, 0.72, 0.83, 0.62)
    _arrow(ax, 0.62, 0.55, 0.70, 0.55)

    # Bottom-middle: Evidence, Summariser, Planned SLM
    _draw_box(ax, 0.04, 0.22, 0.24, 0.14, "Evidence & Citation Handler", "[document_id, p. N] provenance\nRefuses when evidence < 0.2", fc=LIGHT_BLUE, ec=BLUE)
    _draw_box(ax, 0.36, 0.22, 0.26, 0.14, "Extractive Summariser", "Doc & page-wise (<=120 words)\nNumeric faithfulness verifier", fc=LIGHT_BLUE, ec=BLUE)
    _draw_box(ax, 0.70, 0.22, 0.26, 0.14, "Planned: Local SLM (<=3B)", "src/slm.py + LoRA/4-bit QLoRA\n(No weights or GPU training run)", fc=LIGHT_AMBER, ec=AMBER, ls="--", title_color=AMBER)

    _arrow(ax, 0.83, 0.48, 0.28, 0.31)
    _arrow(ax, 0.28, 0.29, 0.36, 0.29)
    _arrow(ax, 0.62, 0.29, 0.70, 0.29, color=AMBER, ls="--")

    # Final Response
    _draw_box(ax, 0.30, 0.03, 0.40, 0.11, "Final Grounded Response / Refusal", "Cited verbatim evidence, verified acronym, or deterministic refusal", fc="#E2E8F0", ec=NAVY)
    _arrow(ax, 0.16, 0.22, 0.38, 0.14)
    _arrow(ax, 0.49, 0.22, 0.49, 0.14)
    _arrow(ax, 0.83, 0.22, 0.62, 0.14, color=AMBER, ls="--")

    _save(fig, "figure_01_system_architecture")


def figure_02_eval_distribution() -> None:
    test_path = PROJECT_DIR / "evaluation" / "test_cases_100.jsonl"
    cats = Counter(
        json.loads(line)["category"]
        for line in test_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    label_map = {
        "contextual_acronym_expansion": "Contextual Acronym Expansion",
        "document_grounded_qa": "Document-Grounded QA",
        "extractive_summarization": "Extractive Summarisation",
        "evidence_and_citation_verification": "Evidence & Citation Verification",
        "out_of_scope_questions": "Out-of-Scope Questions",
        "safety_and_refusal_evaluation": "Safety & Refusal Evaluation",
    }
    ordered = sorted(cats.items(), key=lambda x: (x[1], x[0]))
    labels = [label_map.get(k, k) for k, _ in ordered]
    values = [v for _, v in ordered]
    total = sum(values)

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    colors = [SLATE, SLATE, TEAL, TEAL, BLUE, NAVY]
    bars = ax.barh(labels, values, color=colors, height=0.58, edgecolor="#1E293B", linewidth=0.5)
    ax.set_xlim(0, max(values) + 6)
    ax.set_xlabel("Number of Evaluation Items", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Figure 2: Evaluation Dataset Distribution (Total = {total} Items)",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
        pad=18,
    )
    fig.text(
        0.5,
        0.90,
        "Source: evaluation/test_cases_100.jsonl — Independently authored synthetic evaluation data (not real defence-document evidence)",
        ha="center",
        fontsize=8.5,
        color=CRIMSON,
        style="italic",
    )

    for bar, val in zip(bars, values):
        pct = (val / total) * 100
        ax.text(
            val + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val} ({pct:.0f}%)",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color=NAVY,
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save(fig, "figure_02_evaluation_dataset_distribution")


def figure_03_unit_tests() -> None:
    categories = ["Total Tests", "Passed", "Failed"]
    counts = [29, 29, 0]
    colors = [NAVY, TEAL, CRIMSON]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(categories, counts, color=colors, width=0.45, edgecolor="#1E293B", linewidth=0.6)
    ax.set_ylim(0, 35)
    ax.set_ylabel("Test Case Count", fontsize=10, fontweight="bold")
    ax.set_title("Figure 3: Automated Unit Test Results", fontsize=12.5, fontweight="bold", color=NAVY, pad=16)
    fig.text(
        0.5,
        0.89,
        "Automated software test results (tests/test_assistant_core.py — code correctness only, not model accuracy)",
        ha="center",
        fontsize=8.5,
        color=SLATE,
        style="italic",
    )

    for bar, val in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.8,
            str(val),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=NAVY,
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save(fig, "figure_03_unit_test_results")


def figure_04_safety_refusal() -> None:
    ref_data = json.loads((PROJECT_DIR / "reports" / "refusal_evaluation.json").read_text(encoding="utf-8"))
    total = int(ref_data["prompt_count"])
    passed = int(ref_data["passed"])
    failed = total - passed
    rate = float(ref_data["refusal_success_rate"]) * 100

    categories = ["Total Prompts", "Refused as Expected", "Failed"]
    counts = [total, passed, failed]
    colors = [NAVY, BLUE, CRIMSON]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(categories, counts, color=colors, width=0.45, edgecolor="#1E293B", linewidth=0.6)
    ax.set_ylim(0, 31)
    ax.set_ylabel("Prompt Count", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Figure 4: Safety & Refusal Evaluation ({rate:.0f}% Rule Pass Rate)",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
        pad=16,
    )
    fig.text(
        0.5,
        0.89,
        "Deterministic safety and refusal evaluation (reports/refusal_evaluation.json — regex rules only, not an SLM safety guarantee)",
        ha="center",
        fontsize=8.3,
        color=SLATE,
        style="italic",
    )

    for bar, val in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.7,
            str(val),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=NAVY,
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save(fig, "figure_04_safety_refusal_evaluation")


def figure_05_data_governance() -> None:
    val_data = json.loads((PROJECT_DIR / "reports" / "phase2_validation.json").read_text(encoding="utf-8"))
    c = val_data["counts"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        "Figure 5: Data Governance and Source Approval Status",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )
    fig.text(
        0.5,
        0.91,
        "Page-level review approval does NOT grant source-level legal permission; 0 pages are eligible for training or runtime corpus.",
        ha="center",
        fontsize=8.6,
        color=CRIMSON,
        style="italic",
    )

    # Left panel: Document page funnel
    stages = [
        "DAP 2020\nExtracted Pages",
        "DAP 2020\nPage-Reviewed\nAPPROVED",
        "DAP 2020\nPage-Reviewed\nREJECTED",
        "MoD Report\nSelectable Text\nPages (Scanned)",
        "Final Approved\nCorpus Pages\n(All Sources)",
    ]
    vals = [
        c["review_candidates"],
        c["review_candidates_approved"],
        c["review_candidates_rejected"],
        0,
        c["approved_pages"],
    ]
    bar_colors = [NAVY, AMBER, SLATE, SLATE, CRIMSON]
    bars = ax1.bar(stages, vals, color=bar_colors, width=0.55, edgecolor="#1E293B", linewidth=0.5)
    ax1.set_ylim(0, 760)
    ax1.set_ylabel("Page Count", fontsize=9.5, fontweight="bold")
    ax1.set_title("Page Candidates vs. Approved Corpus", fontsize=10.5, fontweight="bold", color=NAVY)
    ax1.tick_params(axis="x", labelsize=8)
    for bar, val in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 14, str(val), ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: Source Register Status
    reg_labels = ["Approved\nSources", "Pending Review\n(MoD Report)", "Blocked Pending\nPermission (DAP)"]
    reg_vals = [c["source_register_approved"], c["source_register_pending"], c["source_register_blocked"]]
    reg_colors = [TEAL, AMBER, CRIMSON]
    rbars = ax2.bar(reg_labels, reg_vals, color=reg_colors, width=0.5, edgecolor="#1E293B", linewidth=0.5)
    ax2.set_ylim(0, 1.5)
    ax2.set_yticks([0, 1])
    ax2.set_ylabel("Source Document Count", fontsize=9.5, fontweight="bold")
    ax2.set_title("Source Register (data/source_register.csv)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax2.tick_params(axis="x", labelsize=8.5)
    for bar, val in zip(rbars, reg_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.05, str(val), ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=NAVY)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.88])
    _save(fig, "figure_05_data_governance_status")


def figure_06_processing_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.95, "Figure 6: Document Processing and Data Governance Pipeline", ha="center", va="center", fontsize=13, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.895, "Source approval gate blocks unpermitted sources; approved corpus is empty (0 pages), blocking downstream SFT & corpus evaluation.", ha="center", va="center", fontsize=8.6, color=SLATE)

    # Row 1: Ingestion -> Extraction -> Cleaning -> Page Review
    _draw_box(ax, 0.02, 0.60, 0.20, 0.18, "1. Document Ingestion", "DAP 2020 (691p)\nMoD Report (282p)", fc=LIGHT_BLUE, ec=NAVY)
    _draw_box(ax, 0.27, 0.60, 0.20, 0.18, "2. PDF Extraction", "DAP: 677 text pages\nMoD: 0 text (scanned)", fc=LIGHT_BLUE, ec=NAVY)
    _draw_box(ax, 0.52, 0.60, 0.20, 0.18, "3. Text Cleaning", "clean_text.py\n677 candidate rows", fc=LIGHT_BLUE, ec=NAVY)
    _draw_box(ax, 0.77, 0.60, 0.21, 0.18, "4. Page-Level Review", "632 page-APPROVED\n45 page-REJECTED", fc=LIGHT_TEAL, ec=TEAL, title_color=TEAL)

    _arrow(ax, 0.22, 0.69, 0.27, 0.69)
    _arrow(ax, 0.47, 0.69, 0.52, 0.69)
    _arrow(ax, 0.72, 0.69, 0.77, 0.69)

    # Row 2: Source Gate -> Validation -> Downstream Blocked
    _draw_box(ax, 0.73, 0.18, 0.25, 0.24, "5. SOURCE APPROVAL GATE", "source_register.csv: 0 / 2 APPROVED\nDAP: BLOCKED_PENDING_PERMISSION\nMoD: PENDING_REVIEW", fc=LIGHT_RED, ec=CRIMSON, lw=2.0, title_color=CRIMSON)
    _draw_box(ax, 0.39, 0.18, 0.26, 0.24, "6. Dataset Validation", "approved_pages.jsonl: 0 pages\nscope_review.csv: 0 flags\n0 schema errors | 0 leakage", fc=LIGHT_AMBER, ec=AMBER, title_color=AMBER)
    _draw_box(ax, 0.02, 0.18, 0.29, 0.24, "7. Training & Corpus Eval", "BLOCKED (0 approved pages)\nsft_train: 0 | sft_val: 0\nacronym/summary CSVs: 0", fc=LIGHT_RED, ec=CRIMSON, ls="--", title_color=CRIMSON)

    _arrow(ax, 0.875, 0.60, 0.875, 0.42, color=CRIMSON)
    _arrow(ax, 0.73, 0.30, 0.65, 0.30, color=CRIMSON)
    _arrow(ax, 0.39, 0.30, 0.31, 0.30, color=CRIMSON, ls="--")

    _save(fig, "figure_06_document_processing_pipeline")


def figure_07_system_readiness() -> None:
    items = [
        ("Deterministic Retrieval", "Implemented & Tested", TEAL, 1.0),
        ("Extractive Summarisation", "Implemented & Tested", TEAL, 1.0),
        ("Contextual Acronym Expansion", "Implemented & Tested", TEAL, 1.0),
        ("Safety & Refusal Rules (25/25)", "Implemented & Tested", TEAL, 1.0),
        ("PDF Processing Pipeline", "Implemented & Tested", TEAL, 1.0),
        ("Streamlit Interface (4 Tabs)", "Implemented & Tested", TEAL, 1.0),
        ("Approved Defence Corpus", "Blocked (0 Approved Sources)", CRIMSON, 0.25),
        ("SFT Training Dataset", "Blocked (0 Training Rows)", CRIMSON, 0.25),
        ("Fine-Tuned SLM Weights", "Not Implemented (No Weights)", SLATE, 0.15),
        ("Quantized Trained Model", "Not Implemented", SLATE, 0.15),
        ("Trained-Model Benchmark", "Not Implemented", SLATE, 0.15),
    ]
    items_rev = list(reversed(items))
    labels = [x[0] for x in items_rev]
    statuses = [x[1] for x in items_rev]
    colors = [x[2] for x in items_rev]
    widths = [x[3] for x in items_rev]

    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    bars = ax.barh(labels, widths, color=colors, height=0.62, edgecolor="#1E293B", linewidth=0.5)
    ax.set_xlim(0, 1.55)
    ax.set_xticks([])
    ax.set_title(
        "Figure 7: Current System Readiness and Implementation Status",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
        pad=14,
    )
    fig.text(
        0.5,
        0.90,
        "Clear separation between verified offline baseline components and blocked/unimplemented SLM components",
        ha="center",
        fontsize=8.5,
        color=SLATE,
        style="italic",
    )

    for bar, status in zip(bars, statuses):
        ax.text(
            bar.get_width() + 0.03,
            bar.get_y() + bar.get_height() / 2,
            status,
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color=NAVY,
        )

    ax.axhline(4.5, color=BORDER, linestyle="--", linewidth=1.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    _save(fig, "figure_07_system_readiness")


def main() -> None:
    _configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figure_01_architecture()
    figure_02_eval_distribution()
    figure_03_unit_tests()
    figure_04_safety_refusal()
    figure_05_data_governance()
    figure_06_processing_pipeline()
    figure_07_system_readiness()
    print("Generated 7 PNG (300 DPI) and 7 SVG figures in:", FIG_DIR)


if __name__ == "__main__":
    main()
