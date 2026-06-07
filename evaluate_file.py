from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.vlm_benchmark.metrics import evaluate_answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate prediction JSONL.")
    parser.add_argument("--predictions", default="data/predictions_sample.jsonl")
    parser.add_argument("--output", default="outputs/eval_report.md")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.predictions).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    results = []
    by_category = defaultdict(list)
    for row in rows:
        result = evaluate_answer(row["prediction"], row["reference"])
        record = {**row, **result.to_dict()}
        results.append(record)
        by_category[row.get("category", "unknown")].append(result)

    report = _build_report(results, by_category)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report)


def _build_report(results, by_category) -> str:
    exact = sum(1 for item in results if item["exact_match"]) / max(1, len(results))
    overlap = sum(item["token_overlap"] for item in results) / max(1, len(results))
    char_f1 = sum(item["char_f1"] for item in results) / max(1, len(results))
    bleu1 = sum(item["bleu1"] for item in results) / max(1, len(results))
    bleu4 = sum(item["bleu4"] for item in results) / max(1, len(results))
    rouge_l = sum(item["rouge_l"] for item in results) / max(1, len(results))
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
        "",
        "## Category Breakdown",
    ]
    for category, items in by_category.items():
        cat_exact = sum(item.exact_match for item in items) / len(items)
        cat_f1 = sum(item.char_f1 for item in items) / len(items)
        cat_bleu1 = sum(item.bleu1 for item in items) / len(items)
        cat_rouge_l = sum(item.rouge_l for item in items) / len(items)
        lines.append(
            f"- {category}: exact={cat_exact:.4f}, char_f1={cat_f1:.4f}, "
            f"bleu1={cat_bleu1:.4f}, rouge_l={cat_rouge_l:.4f}, n={len(items)}"
        )
    lines.extend(["", "## Error Cases"])
    for item in results:
        if not item["exact_match"]:
            lines.append(f"- Q: {item.get('question', '')}")
            lines.append(f"  - prediction: {item['prediction']}")
            lines.append(f"  - reference: {item['reference']}")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
