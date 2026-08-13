from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.dataset import load_samples, save_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter a VLM JSONL dataset by metadata equality.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--where", action="append", default=[], help="Metadata predicate in field=value form; repeatable.")
    args = parser.parse_args()

    predicates = [_parse_predicate(item) for item in args.where]
    samples = load_samples(args.input)
    filtered = [
        sample
        for sample in samples
        if all(getattr(sample, field) == value for field, value in predicates)
    ]
    save_jsonl([sample.to_dict() for sample in filtered], args.output)
    print(f"Filtered {len(filtered)} of {len(samples)} samples into {args.output}")


def _parse_predicate(raw: str) -> tuple[str, str]:
    if "=" not in raw:
        raise ValueError(f"Expected field=value predicate, got: {raw}")
    field, value = raw.split("=", 1)
    field = field.strip()
    value = value.strip()
    if not field or not value:
        raise ValueError(f"Expected non-empty field=value predicate, got: {raw}")
    return field, value


if __name__ == "__main__":
    main()
