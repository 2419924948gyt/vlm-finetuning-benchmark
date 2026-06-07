from __future__ import annotations

import argparse
import random

from src.vlm_benchmark.converters import to_llava_record, to_qwen_vl_messages
from src.vlm_benchmark.dataset import load_samples, save_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate, split, and convert VLM samples.")
    parser.add_argument("--input", default="data/sample.jsonl")
    parser.add_argument("--output-dir", default="outputs/dataset")
    parser.add_argument("--format", choices=["qwen", "llava"], default="qwen")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    samples = load_samples(args.input)
    random.Random(args.seed).shuffle(samples)
    val_size = max(1, int(len(samples) * args.val_ratio)) if len(samples) > 1 else 0
    val_samples = samples[:val_size]
    train_samples = samples[val_size:]

    converter = to_qwen_vl_messages if args.format == "qwen" else to_llava_record
    save_jsonl([converter(sample) for sample in train_samples], f"{args.output_dir}/train_{args.format}.jsonl")
    save_jsonl([converter(sample) for sample in val_samples], f"{args.output_dir}/val_{args.format}.jsonl")
    print(f"Prepared {len(train_samples)} train and {len(val_samples)} validation samples")


if __name__ == "__main__":
    main()

