from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .analysis import GROUP_FIELDS, load_prediction_scores, summarize_predictions


KEY_METRICS = [
    "semantic_score",
    "polarity_accuracy",
    "change_type_accuracy",
    "unsupported_visual_term_rate",
    "char_f1",
    "rouge_l",
]


def benchmark_card(
    prediction_path: str | Path,
    *,
    baseline_path: str | Path | None = None,
    min_slice_n: int = 2,
    max_examples: int = 5,
) -> dict[str, Any]:
    """Build a compact, evidence-oriented card for a VLM prediction file."""
    rows = load_prediction_scores(prediction_path)
    summary = summarize_predictions(prediction_path)
    card: dict[str, Any] = {
        "prediction_file": str(prediction_path),
        "samples": len(rows),
        "overall": summary["overall"],
        "confidence_intervals": summary["confidence_intervals"],
        "error_taxonomy": summary["error_taxonomy"],
        "risk_register": risk_register(summary),
        "slice_gaps": slice_gaps(summary, min_n=min_slice_n),
        "representative_failures": representative_failures(rows, max_examples=max_examples),
        "dataset_coverage": dataset_coverage(rows),
    }
    if baseline_path:
        card["baseline_comparison"] = paired_delta_summary(baseline_path, prediction_path)
    return card


def benchmark_card_markdown(card: dict[str, Any]) -> str:
    lines = [
        "# VLM Benchmark Card",
        "",
        f"- Prediction file: {card['prediction_file']}",
        f"- Samples: {card['samples']}",
        "",
        "## Overall Metrics",
        "",
        _overall_table(card["overall"]),
        "",
        "## Uncertainty",
        "",
        _ci_table(card["confidence_intervals"]),
        "",
        "## Error Taxonomy",
        "",
    ]
    lines.extend(f"- {name}: {count}" for name, count in card["error_taxonomy"].items())
    lines.extend(["", "## Risk Register", "", _risk_table(card["risk_register"])])
    lines.extend(["", "## Largest Slice Gaps", "", _slice_gap_table(card["slice_gaps"])])
    if "baseline_comparison" in card:
        lines.extend(["", "## Baseline Comparison", "", _baseline_table(card["baseline_comparison"])])
    lines.extend(["", "## Dataset Coverage", "", _coverage_table(card["dataset_coverage"])])
    lines.extend(["", "## Representative Failures", ""])
    failures = card["representative_failures"]
    if not failures:
        lines.append("- No representative failures found.")
    for item in failures:
        lines.append(f"- [{item['rank']}] {item['question']}")
        lines.append(f"  - image: {item['image']}")
        lines.append(f"  - reference: {item['reference']}")
        lines.append(f"  - prediction: {item['prediction']}")
        lines.append(f"  - errors: {', '.join(item['error_types'])}")
        lines.append(
            "  - scores: "
            f"semantic={item['semantic_score']:.4f}, "
            f"char_f1={item['char_f1']:.4f}, "
            f"rouge_l={item['rouge_l']:.4f}"
        )
    lines.append("")
    return "\n".join(lines)


def risk_register(summary: dict[str, Any]) -> list[dict[str, Any]]:
    overall = summary["overall"]
    risks = []
    _add_risk(
        risks,
        "polarity_bias",
        1.0 - float(overall["polarity_accuracy"]),
        "High polarity error suggests the model may answer yes/no from priors instead of visual evidence.",
    )
    _add_risk(
        risks,
        "change_type_confusion",
        1.0 - float(overall["change_type_accuracy"]),
        "Low change-type accuracy means the model detects change poorly or names the wrong visual phenomenon.",
    )
    _add_risk(
        risks,
        "visual_hallucination",
        float(overall["unsupported_visual_term_rate"]),
        "Unsupported visual terms indicate object or event hallucination relative to the prompt and reference.",
    )
    _add_risk(
        risks,
        "free_form_mismatch",
        1.0 - float(overall["rouge_l"]),
        "Low ROUGE-L can flag verbose, under-specified, or reference-misaligned answers.",
    )
    return sorted(risks, key=lambda item: item["severity"], reverse=True)


def slice_gaps(summary: dict[str, Any], min_n: int = 2) -> list[dict[str, Any]]:
    overall = summary["overall"]
    items = []
    for field in GROUP_FIELDS:
        for value, metrics in summary["groups"].get(field, {}).items():
            if metrics["n"] < min_n or value == "unknown":
                continue
            semantic_gap = float(overall["semantic_score"]) - float(metrics["semantic_score"])
            error_gap = float(metrics["error_rate"]) - float(overall["error_rate"])
            if semantic_gap <= 0 and error_gap <= 0:
                continue
            items.append(
                {
                    "field": field,
                    "value": value,
                    "n": metrics["n"],
                    "semantic_score": metrics["semantic_score"],
                    "semantic_gap": round(semantic_gap, 4),
                    "error_rate": metrics["error_rate"],
                    "error_gap": round(error_gap, 4),
                }
            )
    return sorted(items, key=lambda item: (item["semantic_gap"], item["error_gap"]), reverse=True)[:10]


def representative_failures(rows: list[dict[str, Any]], max_examples: int = 5) -> list[dict[str, Any]]:
    failures = [row for row in rows if row.get("error_types") != ["ok"]]
    failures.sort(key=lambda row: (float(row["semantic_score"]), float(row["char_f1"]), float(row["rouge_l"])))
    examples = []
    for rank, row in enumerate(failures[:max_examples], start=1):
        examples.append(
            {
                "rank": rank,
                "image": row.get("image", ""),
                "question": row.get("question", ""),
                "reference": row.get("reference", ""),
                "prediction": row.get("prediction", ""),
                "error_types": row.get("error_types", []),
                "semantic_score": row["semantic_score"],
                "char_f1": row["char_f1"],
                "rouge_l": row["rouge_l"],
            }
        )
    return examples


def dataset_coverage(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    coverage: dict[str, dict[str, int]] = {}
    for field in ["change_type", "answer_polarity", "difficulty", "source"]:
        counts: dict[str, int] = defaultdict(int)
        for row in rows:
            counts[str(row.get(field) or "unknown")] += 1
        coverage[field] = dict(sorted(counts.items()))
    return coverage


def paired_delta_summary(baseline_path: str | Path, candidate_path: str | Path) -> dict[str, Any]:
    baseline = load_prediction_scores(baseline_path)
    candidate = load_prediction_scores(candidate_path)
    if len(baseline) != len(candidate):
        raise ValueError("Baseline and candidate prediction files must have the same number of rows.")
    deltas = []
    for base, cand in zip(baseline, candidate):
        deltas.append(
            {
                "semantic_delta": round(float(cand["semantic_score"]) - float(base["semantic_score"]), 4),
                "char_f1_delta": round(float(cand["char_f1"]) - float(base["char_f1"]), 4),
                "rouge_l_delta": round(float(cand["rouge_l"]) - float(base["rouge_l"]), 4),
            }
        )
    return {
        "baseline_file": str(baseline_path),
        "candidate_file": str(candidate_path),
        "samples": len(deltas),
        "semantic_wins": sum(1 for item in deltas if item["semantic_delta"] > 0),
        "semantic_ties": sum(1 for item in deltas if item["semantic_delta"] == 0),
        "semantic_losses": sum(1 for item in deltas if item["semantic_delta"] < 0),
        "mean_semantic_delta": _mean_delta(deltas, "semantic_delta"),
        "mean_char_f1_delta": _mean_delta(deltas, "char_f1_delta"),
        "mean_rouge_l_delta": _mean_delta(deltas, "rouge_l_delta"),
    }


def write_benchmark_card_json(card: dict[str, Any], output: str | Path) -> None:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _add_risk(items: list[dict[str, Any]], name: str, severity: float, evidence: str) -> None:
    items.append(
        {
            "risk": name,
            "severity": round(max(0.0, min(1.0, severity)), 4),
            "evidence": evidence,
        }
    )


def _mean_delta(deltas: list[dict[str, float]], field: str) -> float:
    if not deltas:
        return 0.0
    return round(sum(item[field] for item in deltas) / len(deltas), 4)


def _overall_table(metrics: dict[str, Any]) -> str:
    lines = ["| Metric | Value |", "| --- | ---: |"]
    for metric in KEY_METRICS:
        lines.append(f"| {metric} | {float(metrics[metric]):.4f} |")
    lines.append(f"| error_rate | {float(metrics['error_rate']):.4f} |")
    return "\n".join(lines)


def _ci_table(items: dict[str, dict[str, float]]) -> str:
    lines = ["| Metric | Mean | 95% CI |", "| --- | ---: | ---: |"]
    for metric in KEY_METRICS:
        if metric not in items:
            continue
        values = items[metric]
        lines.append(f"| {metric} | {values['mean']:.4f} | [{values['low']:.4f}, {values['high']:.4f}] |")
    return "\n".join(lines)


def _risk_table(items: list[dict[str, Any]]) -> str:
    lines = ["| Risk | Severity | Evidence |", "| --- | ---: | --- |"]
    for item in items:
        lines.append(f"| {item['risk']} | {item['severity']:.4f} | {item['evidence']} |")
    return "\n".join(lines)


def _slice_gap_table(items: list[dict[str, Any]]) -> str:
    if not items:
        return "- No below-average slices found."
    lines = [
        "| Field | Value | N | Semantic | Semantic Gap | Error Rate | Error Gap |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in items:
        lines.append(
            f"| {item['field']} | {item['value']} | {item['n']} | "
            f"{item['semantic_score']:.4f} | {item['semantic_gap']:+.4f} | "
            f"{item['error_rate']:.4f} | {item['error_gap']:+.4f} |"
        )
    return "\n".join(lines)


def _baseline_table(item: dict[str, Any]) -> str:
    lines = [
        f"- Baseline file: {item['baseline_file']}",
        f"- Candidate file: {item['candidate_file']}",
        f"- Samples: {item['samples']}",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| semantic_wins | {item['semantic_wins']} |",
        f"| semantic_ties | {item['semantic_ties']} |",
        f"| semantic_losses | {item['semantic_losses']} |",
        f"| mean_semantic_delta | {item['mean_semantic_delta']:+.4f} |",
        f"| mean_char_f1_delta | {item['mean_char_f1_delta']:+.4f} |",
        f"| mean_rouge_l_delta | {item['mean_rouge_l_delta']:+.4f} |",
    ]
    return "\n".join(lines)


def _coverage_table(coverage: dict[str, dict[str, int]]) -> str:
    lines = ["| Field | Values |", "| --- | --- |"]
    for field, counts in coverage.items():
        value_text = ", ".join(f"{key}={value}" for key, value in counts.items())
        lines.append(f"| {field} | {value_text} |")
    return "\n".join(lines)
