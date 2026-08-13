from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .metrics import evaluate_answer


GROUP_FIELDS = ["category", "task_type", "change_type", "answer_polarity", "difficulty", "source"]


def load_prediction_scores(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        score = evaluate_answer(
            row["prediction"],
            row["reference"],
            row.get("question", ""),
            reference_polarity=row.get("answer_polarity"),
            reference_change_type=row.get("change_type"),
        ).to_dict()
        scored = {**row, **score, "semantic_score": semantic_score(score)}
        scored["error_types"] = classify_error(scored)
        rows.append(scored)
    return rows


def summarize_predictions(path: str | Path) -> dict[str, Any]:
    rows = load_prediction_scores(path)
    return {
        "prediction_file": str(path),
        "samples": len(rows),
        "overall": aggregate_scores(rows),
        "confidence_intervals": bootstrap_confidence_intervals(rows),
        "error_taxonomy": error_taxonomy(rows),
        "confusion_matrices": confusion_matrices(rows),
        "worst_slices": worst_slices(rows),
        "groups": {
            field: {
                value: aggregate_scores(items)
                for value, items in sorted(group_by(rows, field).items())
            }
            for field in GROUP_FIELDS
        },
    }


def aggregate_scores(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    if not rows:
        return {
            "n": 0,
            "exact_match": 0.0,
            "char_f1": 0.0,
            "bleu1": 0.0,
            "rouge_l": 0.0,
            "semantic_score": 0.0,
            "polarity_accuracy": 0.0,
            "change_type_accuracy": 0.0,
            "unsupported_visual_term_rate": 0.0,
            "error_rate": 0.0,
        }
    polarity_rows = [row for row in rows if row["polarity_correct"] is not None]
    change_rows = [row for row in rows if row["change_type_correct"] is not None]
    return {
        "n": len(rows),
        "exact_match": _mean(rows, "exact_match"),
        "char_f1": _mean(rows, "char_f1"),
        "bleu1": _mean(rows, "bleu1"),
        "rouge_l": _mean(rows, "rouge_l"),
        "semantic_score": _mean(rows, "semantic_score"),
        "polarity_accuracy": _bool_mean(polarity_rows, "polarity_correct"),
        "change_type_accuracy": _bool_mean(change_rows, "change_type_correct"),
        "unsupported_visual_term_rate": _mean(rows, "hallucination_rate"),
        "error_rate": round(sum(1 for row in rows if row.get("error_types") != ["ok"]) / len(rows), 4),
    }


def bootstrap_confidence_intervals(
    rows: list[dict[str, Any]],
    metrics: list[str] | None = None,
    iterations: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    metrics = metrics or [
        "char_f1",
        "rouge_l",
        "semantic_score",
        "polarity_accuracy",
        "change_type_accuracy",
        "unsupported_visual_term_rate",
        "error_rate",
    ]
    return {
        metric: _bootstrap_metric_ci(rows, metric, iterations=iterations, seed=seed)
        for metric in metrics
    }


def worst_slices(
    rows: list[dict[str, Any]],
    metric: str = "semantic_score",
    min_n: int = 5,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    slices = []
    for field in GROUP_FIELDS:
        for value, items in group_by(rows, field).items():
            if value == "unknown" or len(items) < min_n:
                continue
            scores = aggregate_scores(items)
            slices.append(
                {
                    "field": field,
                    "value": value,
                    "n": scores["n"],
                    "metric": metric,
                    "score": scores[metric],
                    "error_rate": scores["error_rate"],
                }
            )
    return sorted(slices, key=lambda item: (float(item["score"]), -float(item["error_rate"]), str(item["field"])))[:top_k]


def semantic_score(score: dict[str, Any]) -> float:
    values = []
    if score["polarity_correct"] is not None:
        values.append(float(score["polarity_correct"]))
    if score["change_type_correct"] is not None:
        values.append(float(score["change_type_correct"]))
    values.append(1.0 - float(score["hallucination_rate"]))
    return round(sum(values) / max(1, len(values)), 4)


def group_by(rows: list[dict[str, Any]], field: str) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(field) or "unknown")].append(row)
    return groups


def classify_error(row: dict[str, Any]) -> list[str]:
    errors = []
    if row.get("polarity_correct") is False:
        errors.append("polarity_error")
    if row.get("change_type_correct") is False:
        errors.append("change_type_error")
    if row.get("hallucination_terms"):
        errors.append("visual_hallucination")
    if float(row.get("char_f1", 0.0)) < 0.6 and float(row.get("semantic_score", 0.0)) < 1.0:
        errors.append("weak_text_match")
    if not errors:
        return ["ok"]
    return errors


def error_taxonomy(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        for error_type in row.get("error_types", ["ok"]):
            counts[error_type] += 1
    return dict(sorted(counts.items()))


def confusion_matrices(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, int]]]:
    return {
        "polarity": _confusion_matrix(rows, "reference_polarity", "predicted_polarity"),
        "change_type": _confusion_matrix(rows, "reference_change_type", "predicted_change_type"),
    }


def summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# VLM Prediction Summary",
        "",
        f"- Prediction file: {summary['prediction_file']}",
        f"- Samples: {summary['samples']}",
        "",
        "## Overall",
        "",
        _metric_table([("overall", summary["overall"])]),
        "",
    ]
    if summary.get("confidence_intervals"):
        lines.extend(["## Bootstrap 95% CI", "", _ci_table(summary["confidence_intervals"]), ""])
    lines.extend(["## Error Taxonomy", ""])
    lines.extend(f"- {error_type}: {count}" for error_type, count in summary.get("error_taxonomy", {}).items())
    if summary.get("confusion_matrices"):
        lines.extend(["", "## Confusion Matrices", ""])
        for name, matrix in summary["confusion_matrices"].items():
            lines.extend([f"### {name}", "", _confusion_table(matrix), ""])
    if summary.get("worst_slices"):
        lines.extend(["", "## Worst Slices", "", _worst_slice_table(summary["worst_slices"])])
    for field, groups in summary["groups"].items():
        lines.extend(["", f"## By {field}", "", _metric_table(groups.items())])
    lines.append("")
    return "\n".join(lines)


def _metric_table(items) -> str:
    lines = [
        "| Slice | N | Exact | Char F1 | BLEU-1 | ROUGE-L | Semantic | Polarity | Change Type | Unsupported Terms | Error Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in items:
        lines.append(
            f"| {name} | {metrics['n']} | {metrics['exact_match']:.4f} | {metrics['char_f1']:.4f} | "
            f"{metrics['bleu1']:.4f} | {metrics['rouge_l']:.4f} | {metrics['semantic_score']:.4f} | "
            f"{metrics['polarity_accuracy']:.4f} | {metrics['change_type_accuracy']:.4f} | "
            f"{metrics['unsupported_visual_term_rate']:.4f} | {metrics['error_rate']:.4f} |"
        )
    return "\n".join(lines)


def _mean(rows: list[dict[str, Any]], field: str) -> float:
    return round(sum(float(row[field]) for row in rows) / max(1, len(rows)), 4)


def _bool_mean(rows: list[dict[str, Any]], field: str) -> float:
    return round(sum(float(row[field]) for row in rows) / max(1, len(rows)), 4)


def _ci_table(confidence_intervals: dict[str, dict[str, float]]) -> str:
    lines = [
        "| Metric | Mean | 95% CI |",
        "| --- | ---: | ---: |",
    ]
    for metric, values in confidence_intervals.items():
        lines.append(f"| {metric} | {values['mean']:.4f} | [{values['low']:.4f}, {values['high']:.4f}] |")
    return "\n".join(lines)


def _worst_slice_table(items: list[dict[str, Any]]) -> str:
    lines = [
        "| Field | Value | N | Metric | Score | Error Rate |",
        "| --- | --- | ---: | --- | ---: | ---: |",
    ]
    for item in items:
        lines.append(
            f"| {item['field']} | {item['value']} | {item['n']} | {item['metric']} | "
            f"{item['score']:.4f} | {item['error_rate']:.4f} |"
        )
    return "\n".join(lines)


def _bootstrap_metric_ci(
    rows: list[dict[str, Any]],
    metric: str,
    iterations: int,
    seed: int,
) -> dict[str, float]:
    values = [_metric_value(row, metric) for row in rows]
    values = [value for value in values if value is not None]
    if not values:
        return {"mean": 0.0, "low": 0.0, "high": 0.0}

    mean = sum(values) / len(values)
    rng = random.Random(seed)
    sampled = []
    for _ in range(iterations):
        draw = [values[rng.randrange(len(values))] for _ in range(len(values))]
        sampled.append(sum(draw) / len(draw))
    sampled.sort()
    low_index = int(0.025 * (iterations - 1))
    high_index = int(0.975 * (iterations - 1))
    return {
        "mean": round(mean, 4),
        "low": round(sampled[low_index], 4),
        "high": round(sampled[high_index], 4),
    }


def _metric_value(row: dict[str, Any], metric: str) -> float | None:
    if metric == "polarity_accuracy":
        return None if row["polarity_correct"] is None else float(row["polarity_correct"])
    if metric == "change_type_accuracy":
        return None if row["change_type_correct"] is None else float(row["change_type_correct"])
    if metric == "unsupported_visual_term_rate":
        return float(row["hallucination_rate"])
    if metric == "error_rate":
        return float(row.get("error_types") != ["ok"])
    return float(row[metric])


def _confusion_matrix(
    rows: list[dict[str, Any]],
    reference_field: str,
    prediction_field: str,
) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        reference = str(row.get(reference_field) or "unknown")
        prediction = str(row.get(prediction_field) or "unknown")
        if reference == "unknown":
            continue
        matrix[reference][prediction] += 1
    return {
        reference: dict(sorted(predictions.items()))
        for reference, predictions in sorted(matrix.items())
    }


def _confusion_table(matrix: dict[str, dict[str, int]]) -> str:
    labels = sorted({label for label in matrix} | {label for predictions in matrix.values() for label in predictions})
    if not labels:
        return "- none"
    lines = [
        "| Reference \\ Predicted | " + " | ".join(labels) + " |",
        "| --- | " + " | ".join("---:" for _ in labels) + " |",
    ]
    for reference in labels:
        predictions = matrix.get(reference, {})
        counts = [str(predictions.get(label, 0)) for label in labels]
        lines.append(f"| {reference} | " + " | ".join(counts) + " |")
    return "\n".join(lines)
