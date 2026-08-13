from __future__ import annotations

import argparse
from pathlib import Path

from src.vlm_benchmark.analysis import (
    bootstrap_confidence_intervals,
    confusion_matrices,
    error_taxonomy,
    load_prediction_scores,
    summary_markdown,
    worst_slices,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate prediction JSONL.")
    parser.add_argument("--predictions", default="data/predictions_sample.jsonl")
    parser.add_argument("--output", default="outputs/eval_report.md")
    parser.add_argument("--max-error-cases", type=int, default=25)
    args = parser.parse_args()

    results = load_prediction_scores(args.predictions)
    report = _build_report(args.predictions, results, max_error_cases=args.max_error_cases)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report)


def _build_report(prediction_path: str, results: list[dict], max_error_cases: int = 25) -> str:
    exact = sum(1 for item in results if item["exact_match"]) / max(1, len(results))
    overlap = sum(item["token_overlap"] for item in results) / max(1, len(results))
    char_f1 = sum(item["char_f1"] for item in results) / max(1, len(results))
    bleu1 = sum(item["bleu1"] for item in results) / max(1, len(results))
    bleu4 = sum(item["bleu4"] for item in results) / max(1, len(results))
    rouge_l = sum(item["rouge_l"] for item in results) / max(1, len(results))
    polarity_items = [item for item in results if item["polarity_correct"] is not None]
    change_type_items = [item for item in results if item["change_type_correct"] is not None]
    polarity_accuracy = sum(item["polarity_correct"] for item in polarity_items) / max(1, len(polarity_items))
    change_type_accuracy = sum(item["change_type_correct"] for item in change_type_items) / max(1, len(change_type_items))
    hallucination_rate = sum(item["hallucination_rate"] for item in results) / max(1, len(results))
    lines = [
        "# VLM Evaluation Report",
        "",
        f"- Samples: {len(results)}",
        f"- Exact match: {exact:.4f}",
        f"- Token overlap: {overlap:.4f}",
        f"- Character F1: {char_f1:.4f}",
        f"- BLEU-1: {bleu1:.4f}",
        f"- BLEU-4: {bleu4:.4f}",
        f"- ROUGE-L: {rouge_l:.4f}",
        f"- Semantic polarity accuracy: {polarity_accuracy:.4f} (covered={len(polarity_items)})",
        f"- Change-type accuracy: {change_type_accuracy:.4f} (covered={len(change_type_items)})",
        f"- Unsupported visual-term rate: {hallucination_rate:.4f}",
        "",
        "## Slice Diagnostics",
        "",
        summary_markdown(
            {
                "prediction_file": prediction_path,
                "samples": len(results),
                "overall": {
                    "n": len(results),
                    "exact_match": exact,
                    "char_f1": char_f1,
                    "bleu1": bleu1,
                    "rouge_l": rouge_l,
                    "semantic_score": sum(item["semantic_score"] for item in results) / max(1, len(results)),
                    "polarity_accuracy": polarity_accuracy,
                    "change_type_accuracy": change_type_accuracy,
                    "unsupported_visual_term_rate": hallucination_rate,
                    "error_rate": sum(1 for item in results if item.get("error_types") != ["ok"]) / max(1, len(results)),
                },
                "confidence_intervals": bootstrap_confidence_intervals(results),
                "error_taxonomy": error_taxonomy(results),
                "confusion_matrices": confusion_matrices(results),
                "worst_slices": worst_slices(results),
                "groups": _group_summaries(results),
            }
        ),
    ]
    lines.extend(["", "## Error Cases"])
    error_count = 0
    for item in results:
        diagnostic_error = item.get("error_types") != ["ok"]
        if diagnostic_error:
            if error_count >= max_error_cases:
                continue
            error_count += 1
            lines.append(f"- Q: {item.get('question', '')}")
            lines.append(f"  - prediction: {item['prediction']}")
            lines.append(f"  - reference: {item['reference']}")
            lines.append(
                "  - semantic: "
                f"polarity={item['predicted_polarity']}/{item['reference_polarity']}, "
                f"change_type={item['predicted_change_type']}/{item['reference_change_type']}, "
                f"unsupported_terms={item['hallucination_terms']}"
            )
    total_errors = sum(
        1
        for item in results
        if item.get("error_types") != ["ok"]
    )
    if total_errors > error_count:
        lines.append(f"- ... {total_errors - error_count} more error cases omitted")
    lines.append("")
    return "\n".join(lines)


def _group_summaries(results: list[dict]) -> dict:
    from src.vlm_benchmark.analysis import GROUP_FIELDS, aggregate_scores, group_by

    return {
        field: {
            value: aggregate_scores(items)
            for value, items in sorted(group_by(results, field).items())
        }
        for field in GROUP_FIELDS
    }


if __name__ == "__main__":
    main()
