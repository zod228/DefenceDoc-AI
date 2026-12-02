"""Offline LoRA fine-tuning with approved-source and test-contamination gates."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.assistant_core import APPROVED_PAGES_FILE
from src.evaluation.evaluate import load_test_cases
from src.preprocessing.check_dataset import check_split_leakage


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} in {path}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object on line {line_number} in {path}")
            rows.append(row)
    return rows


def validate_training_data(
    examples: list[dict[str, Any]],
    approved_pages: list[dict[str, Any]],
    test_cases: list[dict[str, Any]],
    expected_test_count: int = 100,
) -> dict[str, int]:
    if not examples:
        raise ValueError("Training examples are empty; author reviewed examples first")
    if len(test_cases) != expected_test_count:
        raise ValueError(
            f"Expected exactly {expected_test_count} held-out test cases; found {len(test_cases)}"
        )
    approved_sources = {
        (
            str(page.get("document_id", "")),
            str(page.get("source_file", "")),
            int(page.get("page_number", 0)),
        )
        for page in approved_pages
    }
    test_texts = set()
    for case in test_cases:
        for field in ("query", "text", "source_text", "input"):
            value = case.get(field)
            if isinstance(value, str) and value.strip():
                test_texts.add(normalize_text(value))

    seen_ids: set[str] = set()
    for index, example in enumerate(examples, start=1):
        example_id = str(example.get("id", "")).strip()
        if not example_id or example_id in seen_ids:
            raise ValueError(f"Training example {index} needs a unique non-empty id")
        seen_ids.add(example_id)
        for field in ("instruction", "input", "output", "document_id", "source_file"):
            if not str(example.get(field, "")).strip():
                raise ValueError(f"Training example {example_id} is missing {field}")
        try:
            identity = (
                str(example["document_id"]),
                str(example["source_file"]),
                int(example["page_number"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Training example {example_id} has invalid source page provenance") from error
        if identity not in approved_sources:
            raise ValueError(f"Training example {example_id} cites a page outside the approved corpus")
        normalized_input = normalize_text(str(example["input"]))
        if normalized_input in test_texts:
            raise ValueError(f"Training example {example_id} exactly overlaps held-out test text")

    leakage = check_split_leakage(examples, [], test_cases)
    if leakage["ngram_overlap"]["train_test"] > 0:
        raise ValueError("Training examples share n-gram overlap with held-out test cases")

    return {"training_examples": len(examples), "held_out_cases": len(test_cases)}


def format_example(example: dict[str, Any], eos_token: str) -> str:
    task = str(example.get("task", "document assistance")).strip()
    instruction = str(example["instruction"]).strip()
    user_input = str(example["input"]).strip()
    output = str(example["output"]).strip()
    return (
        f"### Task: {task}\n### Instruction:\n{instruction}\n"
        f"### Input:\n{user_input}\n### Response:\n{output}{eos_token}"
    )


def estimate_parameters(config: Any) -> int:
    """Estimate decoder-only parameter count from common HF config attributes."""
    declared = getattr(config, "num_parameters", None)
    if declared:
        return int(declared)
    hidden = getattr(config, "hidden_size", None)
    layers = getattr(config, "num_hidden_layers", None)
    intermediate = getattr(config, "intermediate_size", None)
    vocab = getattr(config, "vocab_size", None)
    if not all((hidden, layers, intermediate, vocab)):
        raise ValueError("Cannot estimate model size from this config; use a supported decoder-only model")
    heads = getattr(config, "num_attention_heads", None)
    kv_heads = getattr(config, "num_key_value_heads", heads)
    if not heads or not kv_heads or hidden % heads:
        raise ValueError("Invalid attention dimensions in model config")
    head_dim = getattr(config, "head_dim", hidden // heads)
    kv_width = int(kv_heads) * int(head_dim)
    attention = 2 * hidden * hidden + 2 * hidden * kv_width
    gated_mlp = getattr(config, "model_type", "") in {
        "llama", "qwen2", "gemma", "gemma2", "smollm", "smollm2", "mistral"
    }
    mlp = (3 if gated_mlp else 2) * hidden * intermediate
    embedding = vocab * hidden
    output = 0 if getattr(config, "tie_word_embeddings", False) else vocab * hidden
    return int(embedding + output + layers * (attention + mlp + 4 * hidden))


def train(args: argparse.Namespace) -> dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    base_model = Path(args.base_model)
    if not base_model.is_dir():
        raise FileNotFoundError(f"Base model must be present locally: {base_model}")
    if not args.training_data.is_file():
        raise FileNotFoundError(f"Training data not found: {args.training_data}")
    if not args.test_data.is_file():
        raise FileNotFoundError(f"Held-out test data not found: {args.test_data}")
    if not APPROVED_PAGES_FILE.is_file():
        raise FileNotFoundError(f"Approved corpus not found: {APPROVED_PAGES_FILE}")

    approved_pages = load_jsonl(APPROVED_PAGES_FILE)
    examples = load_jsonl(args.training_data)
    test_cases = load_test_cases(args.test_data)
    data_report = validate_training_data(
        examples, approved_pages, test_cases, expected_test_count=args.expected_test_count
    )

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except ImportError as error:
        raise RuntimeError(
            "SLM training dependencies are missing. Install requirements-slm.txt in "
            "a supported Python 3.10-3.13 Colab/Kaggle/Linux environment."
        ) from error

    config = AutoConfig.from_pretrained(base_model, local_files_only=True, trust_remote_code=False)
    estimated_parameters = estimate_parameters(config)
    max_parameters = 3_000_000_000 if args.qlora else 1_500_000_000
    if estimated_parameters > max_parameters:
        raise ValueError(
            f"Model config estimates {estimated_parameters} parameters; cap is {max_parameters}"
        )
    if args.qlora and not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires CUDA in this training script; use LoRA on a smaller model")

    tokenizer = AutoTokenizer.from_pretrained(
        base_model, local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = None
    if args.qlora:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        local_files_only=True,
        trust_remote_code=False,
        quantization_config=quantization_config,
        device_map="auto" if args.qlora else None,
        torch_dtype=None if args.qlora else (torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32),
    )
    actual_parameters = sum(parameter.numel() for parameter in model.parameters())
    if actual_parameters > max_parameters:
        raise ValueError(f"Loaded model has {actual_parameters} parameters, above cap {max_parameters}")

    if args.qlora:
        model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    eos = tokenizer.eos_token or ""
    dataset = Dataset.from_list([{"text": format_example(row, eos)} for row in examples])

    def tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_length,
            padding="max_length",
        )

    tokenized = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=2e-4,
        logging_steps=5,
        save_strategy="epoch",
        report_to="none",
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        optim="paged_adamw_8bit" if args.qlora else "adamw_torch",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    train_result = trainer.train()
    model.save_pretrained(output_dir / "adapter")
    tokenizer.save_pretrained(output_dir / "adapter")

    report = {
        **data_report,
        "base_model_path": str(base_model.resolve()),
        "estimated_parameters": estimated_parameters,
        "loaded_parameters": actual_parameters,
        "method": "QLoRA 4-bit" if args.qlora else "LoRA",
        "epochs": args.epochs,
        "max_sequence_length": args.max_length,
        "train_loss": train_result.training_loss,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "note": "Training run metadata only; evaluate separately on held-out cases.",
    }
    (output_dir / "training_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True, help="Local base model directory; network access is disabled")
    parser.add_argument("--training-data", type=Path, default=PROJECT_DIR / "data/training/sft_train.jsonl")
    parser.add_argument("--test-data", type=Path, default=PROJECT_DIR / "data/test/test_cases.jsonl")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "models/defencedoc-lora")
    parser.add_argument("--expected-test-count", type=int, default=100)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--qlora", action="store_true", help="Use CUDA 4-bit QLoRA; permits up to 3B parameters")
    args = parser.parse_args()
    try:
        report = train(args)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()