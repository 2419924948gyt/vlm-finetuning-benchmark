from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prepare_dataset import split_samples
from src.vlm_benchmark.dataset import load_samples, save_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Split a VLM JSONL dataset with optional group leakage protection.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--train-output", required=True)
    parser.add_argument("--val-output", required=True)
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
    save_jsonl([sample.to_dict() for sample in train_samples], args.train_output)
    save_jsonl([sample.to_dict() for sample in val_samples], args.val_output)
    print(f"Split {len(samples)} samples into {len(train_samples)} train and {len(val_samples)} validation samples")


if __name__ == "__main__":
    main()
