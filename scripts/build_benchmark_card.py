from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.failure_analysis import (
    benchmark_card,
    benchmark_card_markdown,
    write_benchmark_card_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an evidence-oriented VLM benchmark card.")
    parser.add_argument("--predictions", default="outputs/qwen_benchmark/qwen_adapter_existing_eval24_predictions.jsonl")
    parser.add_argument("--baseline", default="")
    parser.add_argument("--output-md", default="outputs/qwen_benchmark/benchmark_card.md")
    parser.add_argument("--output-json", default="outputs/qwen_benchmark/benchmark_card.json")
    parser.add_argument("--min-slice-n", type=int, default=2)
    parser.add_argument("--max-examples", type=int, default=5)
    args = parser.parse_args()

    card = benchmark_card(
        args.predictions,
        baseline_path=args.baseline or None,
        min_slice_n=args.min_slice_n,
        max_examples=args.max_examples,
    )
    markdown = benchmark_card_markdown(card)
    output_md = Path(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(markdown, encoding="utf-8")
    write_benchmark_card_json(card, args.output_json)
    print(markdown)


if __name__ == "__main__":
    main()
