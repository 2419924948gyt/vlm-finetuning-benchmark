from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.dataset import load_samples, save_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a balanced evaluation subset by change type and polarity.")
    parser.add_argument("--input", default="outputs/dataset/synthetic_change_vqa.jsonl")
    parser.add_argument("--output", default="outputs/dataset/synthetic_change_eval_24.jsonl")
    parser.add_argument("--per-cell", type=int, default=2, help="samples per (change_type, answer_polarity) cell")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    subset = make_subset(args.input, per_cell=args.per_cell, seed=args.seed)
    save_jsonl([sample.to_dict() for sample in subset], args.output)
    print(f"Wrote {len(subset)} balanced samples to {args.output}")


def make_subset(path: str | Path, per_cell: int = 2, seed: int = 42):
    if per_cell <= 0:
        raise ValueError("--per-cell must be positive.")
    rng = random.Random(seed)
    cells = defaultdict(list)
    for sample in load_samples(path):
        cells[(sample.change_type, sample.answer_polarity)].append(sample)

    subset = []
    for key in sorted(cells):
        items = cells[key]
        if len(items) < per_cell:
            raise ValueError(f"Not enough samples for {key}: have {len(items)}, need {per_cell}")
        chosen = items.copy()
        rng.shuffle(chosen)
        subset.extend(chosen[:per_cell])
    return subset


if __name__ == "__main__":
    main()
