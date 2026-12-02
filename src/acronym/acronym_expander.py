"""Verified procurement-acronym lookup and contextual disambiguation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.assistant_core import (
	ACRONYM_FILE,
	STOP_WORDS,
	TOKEN_PATTERN,
	expand_acronyms,
	load_verified_acronyms,
)

# Publicly documented Indian defence-procurement reference glossary.
# Kept separate from data/processed/acronym/acronym_candidates.csv so pending
# corpus sources are never automatically marked APPROVED.
PROCUREMENT_ACRONYM_REFERENCE: dict[str, dict[str, str]] = {
	"aon": {
		"acronym": "AoN",
		"full_form": "Acceptance of Necessity",
		"contextual_meaning": "Formal approval by the Defence Acquisition Council or competent authority to initiate capital procurement.",
		"civilian_meaning": "All-or-None (finance/networking) or Angle of Arrival variants.",
		"disambiguation_notes": "In Indian defence procurement (DAP/DPP), AoN is the mandatory go-ahead stage before issuing an RFP.",
		"verification_status": "REFERENCE_VERIFIED",
		"provenance": "Public Defence Procurement Glossary (reference)",
	},
	"gsqr": {
		"acronym": "GSQR",
		"full_form": "General Staff Qualitative Requirements",
		"contextual_meaning": "Operational, technical, and performance parameters formulated by the Services for Army/Air Force/Joint equipment.",
		"civilian_meaning": "No standard civilian equivalent.",
		"disambiguation_notes": "Defines what capability is required without specifying proprietary vendor designs.",
		"verification_status": "REFERENCE_VERIFIED",
		"provenance": "Public Defence Procurement Glossary (reference)",
	},
	"qr": {
		"acronym": "QR",
		"full_form": "Qualitative Requirements",
		"contextual_meaning": "Technical and operational specifications defining required system performance for procurement.",
		"civilian_meaning": "Quick Response (QR code / retail inventory).",
		"disambiguation_notes": "Distinguish procurement Qualitative Requirements (e.g., GSQR/NSQR/ASQR) from civilian Quick Response codes.",
		"verification_status": "REFERENCE_VERIFIED",
		"provenance": "Public Defence Procurement Glossary (reference)",
	},
	"tot": {
		"acronym": "ToT",
		"full_form": "Transfer of Technology",
		"contextual_meaning": "Contractual transfer of manufacturing know-how, technical documentation, and production capability to an Indian entity.",
		"civilian_meaning": "Time on Target / Terms of Trade / Training of Trainers.",
		"disambiguation_notes": "In procurement contracts (Buy & Make / Strategic Partnership), ToT refers to industrial technology transfer.",
		"verification_status": "REFERENCE_VERIFIED",
		"provenance": "Public Defence Procurement Glossary (reference)",
	},
	"l1": {
		"acronym": "L1",
		"full_form": "Lowest Responsive Bidder",
		"contextual_meaning": "The technically compliant bidder offering the lowest evaluated commercial bid.",
		"civilian_meaning": "OSI Layer 1 (networking), CPU L1 cache, or Level 1 support.",
		"disambiguation_notes": "In public procurement, L1 denotes commercial price ranking among technically qualified vendors.",
		"verification_status": "REFERENCE_VERIFIED",
		"provenance": "Public Defence Procurement Glossary (reference)",
	},
	"rfp": {
		"acronym": "RFP",
		"full_form": "Request for Proposal",
		"contextual_meaning": "Formal solicitation document inviting technical and commercial bids from shortlisted or eligible vendors.",
		"civilian_meaning": "Request for Proposal (general enterprise/IT procurement).",
		"disambiguation_notes": "Issued after AoN approval in capital acquisition cases.",
		"verification_status": "REFERENCE_VERIFIED",
		"provenance": "Public Defence Procurement Glossary (reference)",
	},
	"cnc": {
		"acronym": "CNC",
		"full_form": "Contract Negotiation Committee",
		"contextual_meaning": "Committee constituted to verify commercial reasonableness and negotiate contract terms with the L1 bidder.",
		"civilian_meaning": "Computer Numerical Control (machining/manufacturing).",
		"disambiguation_notes": "Distinguish Contract Negotiation Committee (procurement governance) from CNC machine tools.",
		"verification_status": "REFERENCE_VERIFIED",
		"provenance": "Public Defence Procurement Glossary (reference)",
	},
	"dac": {
		"acronym": "DAC",
		"full_form": "Defence Acquisition Council",
		"contextual_meaning": "Apex body chaired by the Raksha Mantri overseeing capital acquisition policy and granting AoN.",
		"civilian_meaning": "Digital-to-Analog Converter (electronics) or Direct Air Capture (climate).",
		"disambiguation_notes": "In policy/acquisition contexts, DAC is the highest procurement decision council.",
		"verification_status": "REFERENCE_VERIFIED",
		"provenance": "Public Defence Procurement Glossary (reference)",
	},
	"dap": {
		"acronym": "DAP",
		"full_form": "Defence Acquisition Procedure",
		"contextual_meaning": "Policy framework governing capital acquisitions for the Indian Armed Forces (e.g., DAP 2020).",
		"civilian_meaning": "Delivered at Place (Incoterms) or Di-Ammonium Phosphate (agriculture).",
		"disambiguation_notes": "Replaced DPP 2016 as the governing capital procurement manual in 2020.",
		"verification_status": "REFERENCE_VERIFIED",
		"provenance": "Public Defence Procurement Glossary (reference)",
	},
	"dpp": {
		"acronym": "DPP",
		"full_form": "Defence Procurement Procedure",
		"contextual_meaning": "Predecessor policy framework to DAP 2020 governing Indian defence capital procurement.",
		"civilian_meaning": "Data Protection Officer/Policy variants or Digital Product Passport.",
		"disambiguation_notes": "Historical procurement manuals (e.g., DPP 2016) prior to DAP 2020.",
		"verification_status": "REFERENCE_VERIFIED",
		"provenance": "Public Defence Procurement Glossary (reference)",
	},
	"oft": {
		"acronym": "OFT",
		"full_form": "Offset / Field Evaluation Trial (context-dependent)",
		"contextual_meaning": "Depending on context, refers to Field Evaluation Trials or offset/testing milestones; requires surrounding sentence check.",
		"civilian_meaning": "Often / Open File Table.",
		"disambiguation_notes": "Flagged as context-dependent; verify exact expansion against the cited source document.",
		"verification_status": "AMBIGUOUS_VERIFY_IN_CONTEXT",
		"provenance": "Public Defence Procurement Glossary (reference)",
	},
	"ncnc": {
		"acronym": "NCNC",
		"full_form": "No Cost No Commitment",
		"contextual_meaning": "Trial or demonstration arrangement where the vendor bears all costs with no obligation on the buyer to procure.",
		"civilian_meaning": "No standard civilian equivalent.",
		"disambiguation_notes": "Commonly used for field trials and equipment demonstrations before commercial commitment.",
		"verification_status": "REFERENCE_VERIFIED",
		"provenance": "Public Defence Procurement Glossary (reference)",
	},
}


def _content_terms(text: str) -> set[str]:
	return {
		tok.casefold()
		for tok in TOKEN_PATTERN.findall(text)
		if tok.casefold() not in STOP_WORDS
	}


def expand_text(text: str, acronym_file: Path = ACRONYM_FILE) -> list[dict[str, str]]:
	"""Find expansions that have been manually marked APPROVED in the CSV."""
	return expand_acronyms(text, load_verified_acronyms(acronym_file))


def get_combined_acronym_registry(
	acronym_file: Path = ACRONYM_FILE,
	include_reference: bool = True,
) -> dict[str, dict[str, str]]:
	"""Load corpus-APPROVED acronyms, optionally supplemented by reference glossary entries."""
	registry: dict[str, dict[str, str]] = {}
	if include_reference:
		for key, entry in PROCUREMENT_ACRONYM_REFERENCE.items():
			registry[key] = dict(entry)

	corpus_approved = load_verified_acronyms(acronym_file)
	for key, entry in corpus_approved.items():
		registry[key] = {
			**entry,
			"verification_status": "APPROVED",
			"provenance": "Verified in data/processed/acronym/acronym_candidates.csv",
		}
	return registry


def disambiguate_acronyms(
	text: str,
	approved: dict[str, dict[str, str]] | None = None,
	acronym_file: Path = ACRONYM_FILE,
	include_reference: bool = False,
) -> list[dict[str, Any]]:
	"""Match verified acronyms and score defence-context alignment vs. civilian meanings."""
	if approved is not None:
		registry = approved
	else:
		registry = get_combined_acronym_registry(acronym_file, include_reference=include_reference)

	matches = expand_acronyms(text, registry)
	if not matches:
		return []

	context_terms = _content_terms(text)
	results: list[dict[str, Any]] = []
	for entry in matches:
		defence_terms = _content_terms(
			f"{entry.get('full_form', '')} {entry.get('contextual_meaning', '')}"
		)
		civilian_terms = _content_terms(entry.get("civilian_meaning", ""))
		defence_overlap = len(context_terms & defence_terms)
		civilian_overlap = len(context_terms & civilian_terms)

		if civilian_overlap > defence_overlap and entry.get("civilian_meaning"):
			note = (
				"Warning: surrounding context overlaps civilian meaning; "
				"verify whether procurement meaning applies."
			)
		elif defence_overlap > 0:
			note = "Context aligns with verified defence-procurement meaning."
		else:
			note = "Verified procurement acronym; limited surrounding context."

		results.append({
			"acronym": entry["acronym"],
			"full_form": entry["full_form"],
			"contextual_meaning": entry.get("contextual_meaning", ""),
			"civilian_meaning": entry.get("civilian_meaning", ""),
			"disambiguation_notes": entry.get("disambiguation_notes", "") or note,
			"verification_status": entry.get("verification_status", "APPROVED"),
			"provenance": entry.get("provenance", "Corpus / Reference"),
			"defence_overlap": defence_overlap,
			"civilian_overlap": civilian_overlap,
		})
	return results
