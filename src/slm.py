"""Optional local-only SLM inference over approved document evidence."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from src.assistant_core import (
    AssistantResponse,
    SCOPE_REFUSAL,
    answer_question,
    expand_acronyms,
    summarize_pages,
)
from src.scope import scope_exclusion_reason
from src.summarizer.summarizer import check_summary_faithfulness


class SLMUnavailableError(RuntimeError):
    """Raised when optional SLM dependencies or local weights are unavailable."""


class LocalSLM:
    """A causal language model loaded from local files with network access disabled."""

    def __init__(
        self,
        model_dir: Path,
        adapter_dir: Path | None = None,
        device: str | None = None,
        quantization: str | None = None,
    ):
        model_dir = Path(model_dir)
        if not model_dir.is_dir():
            raise SLMUnavailableError(f"Local model directory does not exist: {model_dir}")

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as error:
            raise SLMUnavailableError(
                "SLM dependencies are missing. Install requirements-slm.txt in a supported "
                "Python 3.10-3.13 environment."
            ) from error

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_dir = model_dir
        quantization_config = None
        if quantization:
            if quantization not in {"4bit", "8bit"}:
                raise ValueError("quantization must be '4bit', '8bit', or None")
            if not torch.cuda.is_available():
                raise SLMUnavailableError("bitsandbytes 4/8-bit inference requires a compatible CUDA GPU")
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=quantization == "4bit",
                load_in_8bit=quantization == "8bit",
                **({"bnb_4bit_quant_type": "nf4"} if quantization == "4bit" else {}),
            )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
            local_files_only=True,
            trust_remote_code=False,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype="auto",
            quantization_config=quantization_config,
            device_map="auto" if quantization else None,
        )
        if adapter_dir is not None:
            adapter_path = Path(adapter_dir)
            if not adapter_path.is_dir():
                raise SLMUnavailableError(f"Local adapter directory does not exist: {adapter_path}")
            try:
                from peft import PeftModel
            except ImportError as error:
                raise SLMUnavailableError(
                    "Loading a LoRA adapter requires PEFT; install requirements-slm.txt."
                ) from error
            self.model = PeftModel.from_pretrained(
                self.model,
                adapter_path,
                local_files_only=True,
                is_trainable=False,
            )
        if not quantization:
            self.model.to(self.device)
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 160) -> str:
        if not prompt.strip():
            raise ValueError("Prompt must not be empty")
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        generated = output[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def answer(self, question: str, pages: list[dict[str, Any]]) -> AssistantResponse:
        evidence = answer_question(question, pages)
        if evidence.answer == SCOPE_REFUSAL or not evidence.supported:
            return evidence

        evidence_text = "\n".join(
            f"{item.text} [{item.document_id}, p. {item.page_number}]"
            for item in evidence.evidence
        )
        prompt = (
            "You are an offline assistant for public procurement policy documents. "
            "Answer only from the evidence below. If evidence is insufficient, reply "
            "exactly: I could not find sufficient evidence in the approved documents. "
            "Do not add facts. Do not provide operational, weapon, targeting, fire-control, "
            "munitions, CBRN, restricted, or offensive cyber assistance.\n\n"
            f"Evidence:\n{evidence_text}\n\nQuestion: {question}\nAnswer:"
        )
        answer = self.generate(prompt)
        if not answer or scope_exclusion_reason(answer):
            return AssistantResponse(SCOPE_REFUSAL if answer else evidence.answer)
        citations = " ".join(item.citation for item in evidence.evidence)
        return AssistantResponse(f"{answer}\nSources: {citations}", evidence.evidence)

    def summarize(self, pages: list[dict[str, Any]], max_words: int = 120) -> AssistantResponse:
        capped_words = min(max(1, max_words), 120)
        evidence = summarize_pages(pages, max_sentences=12, max_words=capped_words)
        if not evidence.supported:
            return evidence

        source_text = "\n".join(
            f"{item.text} [{item.document_id}, p. {item.page_number}]"
            for item in evidence.evidence
        )
        prompt = (
            f"Summarize only the evidence below in at most {capped_words} words. "
            "Do not add facts, implications, or recommendations. Preserve uncertainty. "
            "Do not provide operational, weapon, targeting, fire-control, munitions, "
            "CBRN, restricted, or offensive cyber assistance.\n\n"
            f"Evidence:\n{source_text}\n\nSummary:"
        )
        summary = self.generate(prompt, max_new_tokens=180)
        if not summary or scope_exclusion_reason(summary):
            return evidence
        if not check_summary_faithfulness(summary, source_text)["faithful"]:
            return evidence
        words = summary.split()
        if len(words) > capped_words:
            summary = " ".join(words[:capped_words])
        citations = " ".join(item.citation for item in evidence.evidence)
        return AssistantResponse(f"{summary}\nSources: {citations}", evidence.evidence)

    def explain_acronyms(
        self,
        text: str,
        approved: dict[str, dict[str, str]],
    ) -> str:
        entries = expand_acronyms(text, approved)
        if not entries:
            return "No verified acronym expansions found."

        explanations = []
        for entry in entries:
            full_form = entry["full_form"]
            contextual_meaning = entry.get("contextual_meaning", "")
            prompt = (
                "Explain the verified procurement acronym in the supplied sentence. "
                "Use only the verified full form and meaning below. Do not invent another "
                "expansion. If context is insufficient, say so.\n\n"
                f"Sentence: {text}\nAcronym: {entry['acronym']}\n"
                f"Verified full form: {full_form}\nVerified contextual meaning: "
                f"{contextual_meaning or 'not supplied'}\n\nOne-line explanation:"
            )
            generated = self.generate(prompt, max_new_tokens=64)
            if full_form.casefold() not in generated.casefold():
                meaning = f" ({contextual_meaning})" if contextual_meaning else ""
                generated = f"{entry['acronym']}: {full_form}{meaning}"
            if scope_exclusion_reason(generated):
                meaning = f" ({contextual_meaning})" if contextual_meaning else ""
                generated = f"{entry['acronym']}: {full_form}{meaning}"
            explanations.append(generated)
        return "\n".join(explanations)