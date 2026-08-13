from __future__ import annotations

import argparse
import math
import json
import random
from pathlib import Path

from src.vlm_benchmark.metrics import evaluate_answer


METRICS = ["exact_match", "token_overlap", "char_f1", "bleu1", "bleu4", "rouge_l"]
SEMANTIC_METRICS = ["polarity_accuracy", "change_type_accuracy", "unsupported_visual_term_rate"]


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
    return evaluate_answer(
        row["prediction"],
        row["reference"],
        row.get("question", ""),
        reference_polarity=row.get("answer_polarity"),
        reference_change_type=row.get("change_type"),
    ).to_dict()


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

    lines.extend(["", "## Semantic Metrics", "", "| Metric | Base | Adapted | Delta |", "| --- | ---: | ---: | ---: |"])
    for metric in SEMANTIC_METRICS:
        base_value = _semantic_average(base_scores, metric)
        adapted_value = _semantic_average(adapted_scores, metric)
        lines.append(f"| {metric} | {base_value:.4f} | {adapted_value:.4f} | {adapted_value - base_value:+.4f} |")

    lines.extend(
        [
            "",
            "## Paired Bootstrap Delta CI",
            "",
            "| Metric | Mean Delta | 95% CI |",
            "| --- | ---: | ---: |",
        ]
    )
    for metric in ["char_f1", "rouge_l", "semantic_score"]:
        mean_delta, low, high = _bootstrap_delta_ci(base_scores, adapted_scores, metric)
        lines.append(f"| {metric} | {mean_delta:+.4f} | [{low:+.4f}, {high:+.4f}] |")

    lines.extend(
        [
            "",
            "## Paired Significance",
            "",
            "| Metric | Wins | Ties | Losses | Win Rate | Exact Sign-Test p |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for metric in ["char_f1", "rouge_l", "semantic_score"]:
        paired = _paired_win_loss(base_scores, adapted_scores, metric)
        lines.append(
            f"| {metric} | {paired['wins']} | {paired['ties']} | {paired['losses']} | "
            f"{paired['win_rate']:.4f} | {paired['sign_test_p']:.4f} |"
        )

    lines.extend(["", "## Improved Cases"])
    improved = 0
    for base_row, adapted_row, base_score, adapted_score in zip(base_rows, adapted_rows, base_scores, adapted_scores):
        semantic_gain = _case_semantic_score(adapted_score) > _case_semantic_score(base_score)
        if adapted_score["char_f1"] <= base_score["char_f1"] and not semantic_gain:
            continue
        improved += 1
        lines.append(f"- Q: {adapted_row.get('question', '')}")
        lines.append(f"  - base: {base_row['prediction']}")
        lines.append(f"  - adapted: {adapted_row['prediction']}")
        lines.append(f"  - reference: {adapted_row['reference']}")
        lines.append(f"  - char_f1_delta: {adapted_score['char_f1'] - base_score['char_f1']:+.4f}")
        lines.append(
            "  - semantic_delta: "
            f"base={_case_semantic_score(base_score):.4f}, "
            f"adapted={_case_semantic_score(adapted_score):.4f}"
        )
    if improved == 0:
        lines.append("- No improved cases found.")
    lines.append("")
    return "\n".join(lines)


def _semantic_average(scores: list[dict], metric: str) -> float:
    if metric == "unsupported_visual_term_rate":
        return sum(float(item["hallucination_rate"]) for item in scores) / max(1, len(scores))
    if metric == "polarity_accuracy":
        items = [item for item in scores if item["polarity_correct"] is not None]
        return sum(float(item["polarity_correct"]) for item in items) / max(1, len(items))
    if metric == "change_type_accuracy":
        items = [item for item in scores if item["change_type_correct"] is not None]
        return sum(float(item["change_type_correct"]) for item in items) / max(1, len(items))
    raise ValueError(f"Unknown semantic metric: {metric}")


def _case_semantic_score(score: dict) -> float:
    values = []
    if score["polarity_correct"] is not None:
        values.append(float(score["polarity_correct"]))
    if score["change_type_correct"] is not None:
        values.append(float(score["change_type_correct"]))
    values.append(1.0 - float(score["hallucination_rate"]))
    return sum(values) / max(1, len(values))


def _metric_value(score: dict, metric: str) -> float:
    if metric == "semantic_score":
        return _case_semantic_score(score)
    return float(score[metric])


def _bootstrap_delta_ci(
    base_scores: list[dict],
    adapted_scores: list[dict],
    metric: str,
    iterations: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    if len(base_scores) != len(adapted_scores):
        raise ValueError("Bootstrap requires paired score lists of equal length.")
    n = len(base_scores)
    if n == 0:
        return 0.0, 0.0, 0.0

    deltas = [
        _metric_value(adapted, metric) - _metric_value(base, metric)
        for base, adapted in zip(base_scores, adapted_scores)
    ]
    mean_delta = sum(deltas) / n
    rng = random.Random(seed)
    sampled_means = []
    for _ in range(iterations):
        sampled = [deltas[rng.randrange(n)] for _ in range(n)]
        sampled_means.append(sum(sampled) / n)
    sampled_means.sort()
    low_index = int(0.025 * (iterations - 1))
    high_index = int(0.975 * (iterations - 1))
    return mean_delta, sampled_means[low_index], sampled_means[high_index]


def _paired_win_loss(
    base_scores: list[dict],
    adapted_scores: list[dict],
    metric: str,
    tolerance: float = 1e-12,
) -> dict[str, float | int]:
    if len(base_scores) != len(adapted_scores):
        raise ValueError("Paired comparison requires score lists of equal length.")

    wins = ties = losses = 0
    for base, adapted in zip(base_scores, adapted_scores):
        delta = _metric_value(adapted, metric) - _metric_value(base, metric)
        if delta > tolerance:
            wins += 1
        elif delta < -tolerance:
            losses += 1
        else:
            ties += 1

    decisive = wins + losses
    return {
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate": wins / decisive if decisive else 0.0,
        "sign_test_p": _two_sided_sign_test_p(wins, losses),
    }


def _two_sided_sign_test_p(wins: int, losses: int) -> float:
    trials = wins + losses
    if trials == 0:
        return 1.0
    tail = min(wins, losses)
    probability = sum(math.comb(trials, k) for k in range(tail + 1)) / (2**trials)
    return min(1.0, 2.0 * probability)


if __name__ == "__main__":
    main()
