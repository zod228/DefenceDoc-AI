"""Measure local SLM generation speed and peak CUDA memory."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import psutil

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.slm import LocalSLM, SLMUnavailableError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--quantization", choices=["4bit", "8bit"])
    parser.add_argument("--prompt", default="Summarize: Public policy documents should be interpreted using their stated scope.")
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "reports/slm_benchmark.json")
    args = parser.parse_args()

    try:
        model = LocalSLM(
            args.model_dir,
            adapter_dir=args.adapter_dir,
            quantization=args.quantization,
        )
        torch = model.torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        started = time.perf_counter()
        output = model.generate(args.prompt, max_new_tokens=args.new_tokens)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        token_count = len(model.tokenizer.encode(output, add_special_tokens=False))
        process = psutil.Process(os.getpid())
        result = {
            "model_dir": str(args.model_dir.resolve()),
            "adapter_dir": str(args.adapter_dir.resolve()) if args.adapter_dir else None,
            "quantization": args.quantization or "model-file default",
            "device": model.device,
            "generated_tokens": token_count,
            "elapsed_seconds": elapsed,
            "tokens_per_second": token_count / elapsed if elapsed else None,
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
            "system_ram_rss_bytes": process.memory_info().rss,
            "output": output,
            "note": "Measure repeatedly on the target machine; one run is not a stable benchmark.",
        }
    except (SLMUnavailableError, ValueError) as error:
        raise SystemExit(str(error)) from error

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved benchmark to {args.output}")


if __name__ == "__main__":
    main()