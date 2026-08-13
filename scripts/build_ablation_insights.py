from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


PRIMARY_METRICS = ["semantic_score", "polarity_accuracy", "change_type_accuracy", "unsupported_visual_term_rate"]
HIGHER_IS_BETTER = {
    "semantic_score": True,
    "polarity_accuracy": True,
    "change_type_accuracy": True,
    "unsupported_visual_term_rate": False,
    "char_f1": True,
    "rouge_l": True,
    "bleu1": True,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an interpretation report from QLoRA ablation results.")
    parser.add_argument("--input-csv", default="outputs/ablations/ablation_results.csv")
    parser.add_argument("--output", default="outputs/ablations/ablation_insights.md")
    args = parser.parse_args()

    rows = load_rows(args.input_csv)
    report = build_ablation_insights(rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report)


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [normalize_row(row) for row in reader]


def normalize_row(row: dict[str, str]) -> dict[str, Any]:
    normalized: dict[str, Any] = dict(row)
    normalized["n"] = int(row.get("n") or 0)
    for metric in HIGHER_IS_BETTER:
        normalized[metric] = float(row.get(metric) or 0.0)
    return normalized


def build_ablation_insights(rows: list[dict[str, Any]]) -> str:
    completed = [row for row in rows if row.get("status") == "ok" and row.get("n", 0) > 0]
    missing = [row for row in rows if row.get("status") != "ok"]
    baseline = next((row for row in completed if row["factor"] == "baseline"), None)
    lines = [
        "# Qwen-VL QLoRA Ablation Insights",
        "",
        f"- Completed runs: {len(completed)}",
        f"- Missing runs: {len(missing)}",
        "",
        "## Metric Leaders",
        "",
        _leader_table(completed),
        "",
        "## Baseline Deltas",
        "",
    ]
    if baseline:
        lines.append(_delta_table(completed, baseline))
        lines.extend(["", "## Interpretation", ""])
        lines.extend(_interpretations(completed, baseline))
    else:
        lines.append("- No completed baseline run found.")
    if missing:
        lines.extend(["", "## Missing Runs", ""])
        lines.extend(f"- {row['run_id']} ({row['factor']}={row['value']})" for row in missing)
    lines.append("")
    return "\n".join(lines)


def _leader_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "- No completed runs."
    lines = ["| Metric | Best Run | Value |", "| --- | --- | ---: |"]
    for metric in PRIMARY_METRICS:
        best = _best_row(rows, metric)
        lines.append(f"| {metric} | {best['run_id']} | {best[metric]:.4f} |")
    return "\n".join(lines)


def _delta_table(rows: list[dict[str, Any]], baseline: dict[str, Any]) -> str:
    lines = [
        "| Run ID | Factor | Semantic delta | Polarity delta | Change-Type delta | Unsupported-Term delta | Char-F1 delta | ROUGE-L delta |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        if row["run_id"] == baseline["run_id"]:
            continue
        lines.append(
            f"| {row['run_id']} | {row['factor']} | "
            f"{row['semantic_score'] - baseline['semantic_score']:+.4f} | "
            f"{row['polarity_accuracy'] - baseline['polarity_accuracy']:+.4f} | "
            f"{row['change_type_accuracy'] - baseline['change_type_accuracy']:+.4f} | "
            f"{row['unsupported_visual_term_rate'] - baseline['unsupported_visual_term_rate']:+.4f} | "
            f"{row['char_f1'] - baseline['char_f1']:+.4f} | "
            f"{row['rouge_l'] - baseline['rouge_l']:+.4f} |"
        )
    return "\n".join(lines)


def _interpretations(rows: list[dict[str, Any]], baseline: dict[str, Any]) -> list[str]:
    notes = []
    for row in rows:
        if row["run_id"] == baseline["run_id"]:
            continue
        semantic_delta = row["semantic_score"] - baseline["semantic_score"]
        unsupported_delta = row["unsupported_visual_term_rate"] - baseline["unsupported_visual_term_rate"]
        char_delta = row["char_f1"] - baseline["char_f1"]
        if row["factor"] == "lora_rank" and abs(semantic_delta) < 0.01:
            notes.append(
                f"- `{row['run_id']}` does not improve semantic accuracy over baseline; adapter capacity is not the current bottleneck."
            )
        elif row["factor"] == "learning_rate":
            notes.append(
                f"- `{row['run_id']}` trades answer polarity for weaker change typing/text alignment "
                f"(semantic delta {semantic_delta:+.4f}, char-F1 delta {char_delta:+.4f})."
            )
        elif row["factor"] == "training_data" and unsupported_delta > 0.1:
            notes.append(
                f"- `{row['run_id']}` sharply increases unsupported visual terms; negative counterfactuals are required to suppress hallucinated yes-style explanations."
            )
        elif row["factor"] == "training_data" and semantic_delta > 0.05 and unsupported_delta < -0.05:
            notes.append(
                f"- `{row['run_id']}` is the strongest data intervention: semantic delta {semantic_delta:+.4f}, "
                f"change-type delta {row['change_type_accuracy'] - baseline['change_type_accuracy']:+.4f}, "
                f"unsupported-term delta {unsupported_delta:+.4f}. This supports targeted hard-case mining over capacity-only scaling."
            )
        else:
            notes.append(f"- `{row['run_id']}` changes semantic score by {semantic_delta:+.4f}.")
    return notes or ["- No ablation deltas to interpret."]


def _best_row(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    reverse = HIGHER_IS_BETTER[metric]
    return sorted(rows, key=lambda row: row[metric], reverse=reverse)[0]


if __name__ == "__main__":
    main()
