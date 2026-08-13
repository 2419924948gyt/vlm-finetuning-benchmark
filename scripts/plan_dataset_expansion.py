from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.curation import dataset_audit


TARGET_CHANGE_TYPES = ["building", "water", "vegetation", "road", "fire", "damage"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan VLM dataset expansion targets by change type and polarity.")
    parser.add_argument("--input", default="outputs/dataset/instruction_variants.jsonl")
    parser.add_argument("--target-per-change-type", type=int, default=60)
    parser.add_argument("--target-positive-ratio", type=float, default=0.5)
    parser.add_argument("--output-md", default="outputs/dataset_expansion_plan.md")
    parser.add_argument("--output-csv", default="outputs/dataset_expansion_plan.csv")
    args = parser.parse_args()

    plan = expansion_plan(args.input, args.target_per_change_type, args.target_positive_ratio)
    _write_markdown(plan, args.output_md)
    _write_csv(plan, args.output_csv)
    print(Path(args.output_md).read_text(encoding="utf-8"))


def expansion_plan(path: str | Path, target_per_change_type: int = 60, target_positive_ratio: float = 0.5) -> dict:
    audit = dataset_audit(path)
    positive_target = int(round(target_per_change_type * target_positive_ratio))
    negative_target = target_per_change_type - positive_target
    rows = []
    for change_type in TARGET_CHANGE_TYPES:
        existing_total = audit["change_type_counts"].get(change_type, 0)
        # The audit stores global polarity counts, so exact per-type polarity should be filled during annotation.
        rows.append(
            {
                "change_type": change_type,
                "existing_total": existing_total,
                "target_total": target_per_change_type,
                "total_gap": max(0, target_per_change_type - existing_total),
                "target_positive": positive_target,
                "target_negative": negative_target,
                "recommended_sources": _recommended_sources(change_type),
            }
        )
    return {
        "dataset": str(path),
        "target_per_change_type": target_per_change_type,
        "target_positive_ratio": target_positive_ratio,
        "current_samples": audit["samples"],
        "target_total": target_per_change_type * len(TARGET_CHANGE_TYPES),
        "rows": rows,
    }


def _recommended_sources(change_type: str) -> str:
    return {
        "building": "urban expansion, construction, post-disaster building footprints",
        "water": "flood events, reservoir/river seasonal changes",
        "vegetation": "crop growth, deforestation/reforestation",
        "road": "transport construction, bridge/road damage",
        "fire": "wildfire burn scars, smoke/fire aftermath",
        "damage": "earthquake, flood, conflict, storm damage scenes",
    }[change_type]


def _write_markdown(plan: dict, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Dataset Expansion Plan",
        "",
        f"- Dataset: {plan['dataset']}",
        f"- Current samples: {plan['current_samples']}",
        f"- Target samples: {plan['target_total']}",
        f"- Target per change type: {plan['target_per_change_type']}",
        f"- Target positive ratio: {plan['target_positive_ratio']:.2f}",
        "",
        "| Change Type | Existing | Target | Gap | Positive Target | Negative Target | Recommended Sources |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in plan["rows"]:
        lines.append(
            f"| {row['change_type']} | {row['existing_total']} | {row['target_total']} | {row['total_gap']} | "
            f"{row['target_positive']} | {row['target_negative']} | {row['recommended_sources']} |"
        )
    lines.append("")
    output.write_text("\n".join(lines), encoding="utf-8")


def _write_csv(plan: dict, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "change_type",
        "existing_total",
        "target_total",
        "total_gap",
        "target_positive",
        "target_negative",
        "recommended_sources",
    ]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in plan["rows"]:
            writer.writerow(row)


if __name__ == "__main__":
    main()
