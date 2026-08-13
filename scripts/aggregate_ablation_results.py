from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.analysis import summarize_predictions


METRICS = [
    "semantic_score",
    "polarity_accuracy",
    "change_type_accuracy",
    "unsupported_visual_term_rate",
    "char_f1",
    "rouge_l",
    "bleu1",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate prediction metrics across QLoRA ablation runs.")
    parser.add_argument("--plan", default="outputs/ablations/ablation_plan.json")
    parser.add_argument("--prediction-name", default="predictions.jsonl")
    parser.add_argument("--output-md", default="outputs/ablations/ablation_results.md")
    parser.add_argument("--output-csv", default="outputs/ablations/ablation_results.csv")
    args = parser.parse_args()

    rows = aggregate_ablation_results(args.plan, args.prediction_name)
    _write_markdown(rows, args.output_md)
    _write_csv(rows, args.output_csv)
    print(Path(args.output_md).read_text(encoding="utf-8"))


def aggregate_ablation_results(plan_path: str | Path, prediction_name: str = "predictions.jsonl") -> list[dict]:
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    rows = []
    for run in plan["runs"]:
        prediction_path = Path(run["output_dir"]) / prediction_name
        row = {
            "run_id": run["run_id"],
            "factor": run["factor"],
            "value": run["value"],
            "prediction_file": str(prediction_path),
            "status": "missing",
            "n": 0,
        }
        for metric in METRICS:
            row[metric] = 0.0
        if prediction_path.exists():
            summary = summarize_predictions(prediction_path)
            overall = summary["overall"]
            row.update(
                {
                    "status": "ok",
                    "n": overall["n"],
                    **{metric: overall[metric] for metric in METRICS},
                }
            )
        rows.append(row)
    return rows


def _write_markdown(rows: list[dict], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Qwen-VL QLoRA Ablation Results",
        "",
        "| Run ID | Factor | Value | Status | N | Semantic | Polarity | Change Type | Unsupported Terms | Char F1 | ROUGE-L | BLEU-1 |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['run_id']} | {row['factor']} | {row['value']} | {row['status']} | {row['n']} | "
            f"{row['semantic_score']:.4f} | {row['polarity_accuracy']:.4f} | "
            f"{row['change_type_accuracy']:.4f} | {row['unsupported_visual_term_rate']:.4f} | "
            f"{row['char_f1']:.4f} | {row['rouge_l']:.4f} | {row['bleu1']:.4f} |"
        )
    lines.append("")
    output.write_text("\n".join(lines), encoding="utf-8")


def _write_csv(rows: list[dict], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["run_id", "factor", "value", "status", "n", *METRICS, "prediction_file"]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fieldnames})


if __name__ == "__main__":
    main()
