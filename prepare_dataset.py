from __future__ import annotations

import argparse
from collections import defaultdict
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
    parser.add_argument(
        "--grouped-split",
        action="store_true",
        help="Keep samples with the same split_group or image in the same split.",
    )
    args = parser.parse_args()

    samples = load_samples(args.input)
    train_samples, val_samples = split_samples(samples, args.val_ratio, args.seed, args.grouped_split)

    converter = to_qwen_vl_messages if args.format == "qwen" else to_llava_record
    save_jsonl([converter(sample) for sample in train_samples], f"{args.output_dir}/train_{args.format}.jsonl")
    save_jsonl([converter(sample) for sample in val_samples], f"{args.output_dir}/val_{args.format}.jsonl")
    print(f"Prepared {len(train_samples)} train and {len(val_samples)} validation samples")


def split_samples(samples, val_ratio: float, seed: int, grouped_split: bool = False):
    shuffled = list(samples)
    rng = random.Random(seed)
    if not grouped_split:
        rng.shuffle(shuffled)
        val_size = max(1, int(len(shuffled) * val_ratio)) if len(shuffled) > 1 else 0
        return shuffled[val_size:], shuffled[:val_size]

    grouped = defaultdict(list)
    for sample in shuffled:
        group_key = sample.split_group or sample.image
        grouped[group_key].append(sample)
    groups = list(grouped.values())
    rng.shuffle(groups)

    target_val_size = max(1, int(len(shuffled) * val_ratio)) if len(shuffled) > 1 else 0
    val_samples = []
    train_samples = []
    for group in groups:
        if len(val_samples) < target_val_size:
            val_samples.extend(group)
        else:
            train_samples.extend(group)
    return train_samples, val_samples


if __name__ == "__main__":
    main()
