from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class EvaluationResult:
    exact_match: bool
    token_overlap: float
    char_f1: float
    bleu1: float
    bleu4: float
    rouge_l: float
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_answer(prediction: str, reference: str) -> EvaluationResult:
    """Evaluate a generated answer against a reference answer."""
    pred_norm = _normalize(prediction)
    ref_norm = _normalize(reference)
    pred_tokens = set(pred_norm.split())
    ref_tokens = set(ref_norm.split())

    if not ref_tokens:
        overlap = 0.0
    else:
        overlap = len(pred_tokens & ref_tokens) / len(ref_tokens)

    return EvaluationResult(
        exact_match=pred_norm == ref_norm,
        token_overlap=round(overlap, 4),
        char_f1=round(_char_f1(pred_norm, ref_norm), 4),
        bleu1=round(_bleu(pred_norm, ref_norm, max_n=1), 4),
        bleu4=round(_bleu(pred_norm, ref_norm, max_n=4), 4),
        rouge_l=round(_rouge_l(pred_norm, ref_norm), 4),
        notes=[
            "This lightweight evaluator is dependency-free and suitable for local smoke tests.",
            "BLEU and ROUGE-L complement exact match for free-form VLM answers.",
            "For production evaluation, add CIDEr/SPICE and GPT-based judging on sampled cases.",
        ],
    )


def _normalize(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _char_f1(prediction: str, reference: str) -> float:
    if not prediction or not reference:
        return 0.0
    pred_chars = list(prediction)
    ref_chars = list(reference)
    overlap = 0
    ref_remaining = ref_chars.copy()
    for char in pred_chars:
        if char in ref_remaining:
            overlap += 1
            ref_remaining.remove(char)
    precision = overlap / len(pred_chars)
    recall = overlap / len(ref_chars)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _bleu(prediction: str, reference: str, max_n: int) -> float:
    pred_tokens = prediction.split()
    ref_tokens = reference.split()
    if not pred_tokens or not ref_tokens:
        return 0.0

    precisions = []
    for n in range(1, max_n + 1):
        pred_ngrams = _ngram_counts(pred_tokens, n)
        ref_ngrams = _ngram_counts(ref_tokens, n)
        total = sum(pred_ngrams.values())
        if total == 0:
            precisions.append(0.0)
            continue
        clipped = sum(min(count, ref_ngrams.get(ngram, 0)) for ngram, count in pred_ngrams.items())
        precisions.append(clipped / total)

    if any(score == 0 for score in precisions):
        return 0.0
    brevity_penalty = 1.0 if len(pred_tokens) > len(ref_tokens) else pow(2.718281828, 1 - len(ref_tokens) / len(pred_tokens))
    geometric_mean = pow(_product(precisions), 1 / max_n)
    return brevity_penalty * geometric_mean


def _rouge_l(prediction: str, reference: str) -> float:
    pred_tokens = prediction.split()
    ref_tokens = reference.split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ref_tokens)
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _ngram_counts(tokens: list[str], n: int) -> dict[tuple[str, ...], int]:
    counts: dict[tuple[str, ...], int] = {}
    for index in range(0, len(tokens) - n + 1):
        ngram = tuple(tokens[index : index + n])
        counts[ngram] = counts.get(ngram, 0) + 1
    return counts


def _product(values: list[float]) -> float:
    result = 1.0
    for value in values:
        result *= value
    return result


def _lcs_length(left: list[str], right: list[str]) -> int:
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]
