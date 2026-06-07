from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.vlm_benchmark.metrics import evaluate_answer


METRICS = ["exact_match", "token_overlap", "char_f1", "bleu1", "bleu4", "rouge_l"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare base and adapted VLM prediction files.")
    parser.add_argument("--base", default="data/predictions_base_sample.jsonl")
    parser.add_argument("--adapted", default="data/predictions_lora_sample.jsonl")
    parser.add_argument("--output", default="outputs/comparison_report.md")
    args = parser.parse_args()

    base_rows = _load_rows(args.base)
    adapted_rows = _load_rows(args.adapted)
    if len(base_rows) != len(adapted_rows):
        raise ValueError("Base and adapted prediction files must contain the same number of rows.")

    base_scores = [_score(row) for row in base_rows]
    adapted_scores = [_score(row) for row in adapted_rows]
    report = _build_report(args.base, args.adapted, base_rows, adapted_rows, base_scores, adapted_scores)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report)


def _load_rows(path: str) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _score(row: dict) -> dict:
    return evaluate_answer(row["prediction"], row["reference"]).to_dict()


def _average(scores: list[dict], metric: str) -> float:
    return sum(float(item[metric]) for item in scores) / max(1, len(scores))


def _build_report(
    base_path: str,
    adapted_path: str,
    base_rows: list[dict],
    adapted_rows: list[dict],
    base_scores: list[dict],
    adapted_scores: list[dict],
) -> str:
    lines = [
        "# VLM Before-After Comparison",
        "",
        f"- Base predictions: {base_path}",
        f"- Adapted predictions: {adapted_path}",
        f"- Samples: {len(base_rows)}",
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | Base | Adapted | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for metric in METRICS:
        base_value = _average(base_scores, metric)
        adapted_value = _average(adapted_scores, metric)
        lines.append(f"| {metric} | {base_value:.4f} | {adapted_value:.4f} | {adapted_value - base_value:+.4f} |")

    lines.extend(["", "## Improved Cases"])
    improved = 0
    for base_row, adapted_row, base_score, adapted_score in zip(base_rows, adapted_rows, base_scores, adapted_scores):
        if adapted_score["char_f1"] <= base_score["char_f1"]:
            continue
        improved += 1
        lines.append(f"- Q: {adapted_row.get('question', '')}")
        lines.append(f"  - base: {base_row['prediction']}")
        lines.append(f"  - adapted: {adapted_row['prediction']}")
        lines.append(f"  - reference: {adapted_row['reference']}")
        lines.append(f"  - char_f1_delta: {adapted_score['char_f1'] - base_score['char_f1']:+.4f}")
    if improved == 0:
        lines.append("- No improved cases found.")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
