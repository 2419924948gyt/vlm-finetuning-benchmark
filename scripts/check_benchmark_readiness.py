from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.curation import dataset_audit


DEFAULT_MIN_SAMPLES = 300
DEFAULT_MIN_PER_CHANGE_TYPE = 30
DEFAULT_MIN_HARD_NEGATIVE_RATIO = 0.25
DEFAULT_MIN_EVIDENCE_BBOX_RATIO = 0.80


def main() -> None:
    parser = argparse.ArgumentParser(description="Check whether a VLM dataset is ready for portfolio-grade benchmark claims.")
    parser.add_argument("--input", default="outputs/dataset/hard_negatives.jsonl")
    parser.add_argument("--output", default="outputs/benchmark_readiness.md")
    parser.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES)
    parser.add_argument("--min-per-change-type", type=int, default=DEFAULT_MIN_PER_CHANGE_TYPE)
    parser.add_argument("--min-hard-negative-ratio", type=float, default=DEFAULT_MIN_HARD_NEGATIVE_RATIO)
    parser.add_argument("--min-evidence-bbox-ratio", type=float, default=DEFAULT_MIN_EVIDENCE_BBOX_RATIO)
    args = parser.parse_args()

    report = readiness_markdown(
        readiness_checks(
            args.input,
            min_samples=args.min_samples,
            min_per_change_type=args.min_per_change_type,
            min_hard_negative_ratio=args.min_hard_negative_ratio,
            min_evidence_bbox_ratio=args.min_evidence_bbox_ratio,
        )
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report)


def readiness_checks(
    path: str | Path,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    min_per_change_type: int = DEFAULT_MIN_PER_CHANGE_TYPE,
    min_hard_negative_ratio: float = DEFAULT_MIN_HARD_NEGATIVE_RATIO,
    min_evidence_bbox_ratio: float = DEFAULT_MIN_EVIDENCE_BBOX_RATIO,
) -> dict:
    audit = dataset_audit(path)
    samples = audit["samples"]
    hard_negative_ratio = audit["hard_negative_pairs"] / max(1, samples)
    change_counts = audit["change_type_counts"]
    polarity_counts = audit["polarity_counts"]
    positive = polarity_counts.get("positive", 0)
    negative = polarity_counts.get("negative", 0)
    known_polarity = positive + negative
    minority_polarity_ratio = min(positive, negative) / max(1, known_polarity)
    evidence_bbox_ratio = audit["evidence_bbox_count"] / max(1, samples)

    checks = [
        {
            "name": "sample_count",
            "passed": samples >= min_samples,
            "value": samples,
            "target": f">= {min_samples}",
            "action": "Expand labeled image-question-answer pairs before claiming model-quality improvement.",
        },
        {
            "name": "change_type_coverage",
            "passed": all(count >= min_per_change_type for count in change_counts.values()) and len(change_counts) >= 4,
            "value": change_counts,
            "target": f">= {min_per_change_type} per type across at least 4 types",
            "action": "Collect more samples for underrepresented change types.",
        },
        {
            "name": "hard_negative_ratio",
            "passed": hard_negative_ratio >= min_hard_negative_ratio,
            "value": round(hard_negative_ratio, 4),
            "target": f">= {min_hard_negative_ratio:.2f}",
            "action": "Generate or annotate more counterfactual no-change questions.",
        },
        {
            "name": "polarity_balance",
            "passed": minority_polarity_ratio >= 0.25,
            "value": round(minority_polarity_ratio, 4),
            "target": ">= 0.25 minority positive/negative ratio",
            "action": "Balance yes/no answers to avoid a trivial polarity prior.",
        },
        {
            "name": "split_group_available",
            "passed": bool(audit["split_groups"]),
            "value": len(audit["split_groups"]),
            "target": "> 0 groups",
            "action": "Set split_group by scene/source to prevent image leakage.",
        },
        {
            "name": "evidence_bbox_coverage",
            "passed": evidence_bbox_ratio >= min_evidence_bbox_ratio,
            "value": round(evidence_bbox_ratio, 4),
            "target": f">= {min_evidence_bbox_ratio:.2f}",
            "action": "Add evidence_bbox metadata so failure cases can be traced to spatial evidence.",
        },
        {
            "name": "image_integrity",
            "passed": len(audit["missing_images"]) == 0,
            "value": len(audit["missing_images"]),
            "target": "0 missing images",
            "action": "Fix missing image paths before training or evaluation.",
        },
    ]
    return {"dataset": str(path), "ready": all(item["passed"] for item in checks), "checks": checks}


def readiness_markdown(result: dict) -> str:
    lines = [
        "# Benchmark Readiness Check",
        "",
        f"- Dataset: {result['dataset']}",
        f"- Ready for model-quality claims: {'yes' if result['ready'] else 'no'}",
        "",
        "| Check | Pass | Value | Target | Action |",
        "| --- | --- | --- | --- | --- |",
    ]
    for check in result["checks"]:
        lines.append(
            f"| {check['name']} | {'yes' if check['passed'] else 'no'} | "
            f"{check['value']} | {check['target']} | {check['action']} |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
