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
    predicted_polarity: str
    reference_polarity: str
    polarity_correct: bool | None
    predicted_change_type: str
    reference_change_type: str
    change_type_correct: bool | None
    hallucination_terms: list[str]
    hallucination_rate: float
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_answer(
    prediction: str,
    reference: str,
    question: str = "",
    reference_polarity: str | None = None,
    reference_change_type: str | None = None,
) -> EvaluationResult:
    """Evaluate a generated answer against a reference answer."""
    pred_norm = _normalize(prediction)
    ref_norm = _normalize(reference)
    question_norm = _normalize(question)
    pred_tokens = set(pred_norm.split())
    ref_tokens = set(ref_norm.split())
    semantic = _semantic_score(
        pred_norm,
        ref_norm,
        question_norm,
        reference_polarity=reference_polarity,
        reference_change_type=reference_change_type,
    )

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
        predicted_polarity=semantic["predicted_polarity"],
        reference_polarity=semantic["reference_polarity"],
        polarity_correct=semantic["polarity_correct"],
        predicted_change_type=semantic["predicted_change_type"],
        reference_change_type=semantic["reference_change_type"],
        change_type_correct=semantic["change_type_correct"],
        hallucination_terms=semantic["hallucination_terms"],
        hallucination_rate=semantic["hallucination_rate"],
        notes=[
            "This lightweight evaluator is dependency-free and suitable for local smoke tests.",
            "BLEU and ROUGE-L complement exact match for free-form VLM answers.",
            "Semantic polarity, change-type, and hallucination checks are rule-based portfolio metrics.",
            "For production evaluation, add CIDEr/SPICE and GPT-based judging on sampled cases.",
        ],
    )


def _normalize(text: str) -> str:
    return " ".join(text.strip().lower().split())


NEGATION_TERMS = {
    "no",
    "not",
    "none",
    "without",
    "absent",
    "absence",
    "unchanged",
    "no obvious",
    "not visible",
    "not observed",
    "cannot see",
}

POSITIVE_CHANGE_TERMS = {
    "appears",
    "visible",
    "expanded",
    "expansion",
    "increased",
    "new",
    "changed",
    "growth",
    "damage",
    "flooded",
}

CHANGE_TYPE_TERMS = {
    "building": {"building", "buildings", "structure", "construction", "roof"},
    "water": {"water", "water-body", "waterbody", "flood", "flooding", "river", "lake"},
    "vegetation": {"vegetation", "forest", "trees", "green", "crop", "farmland"},
    "road": {"road", "roads", "bridge", "runway", "highway"},
    "fire": {"fire", "burn", "burned", "smoke", "scorch"},
    "damage": {"damage", "damaged", "collapse", "debris", "destroyed"},
}


def _semantic_score(
    prediction: str,
    reference: str,
    question: str = "",
    reference_polarity: str | None = None,
    reference_change_type: str | None = None,
) -> dict[str, Any]:
    pred_polarity = _infer_polarity(prediction)
    ref_polarity = reference_polarity or _infer_polarity(reference)
    question_change_type = _infer_change_type(question)
    pred_change_type = _infer_change_type(prediction)
    ref_change_type = reference_change_type or _infer_change_type(reference)
    if pred_change_type == "unknown":
        pred_change_type = question_change_type
    if ref_change_type == "unknown":
        ref_change_type = question_change_type
    hallucination_terms = _unsupported_change_terms(prediction, reference, question)

    return {
        "predicted_polarity": pred_polarity,
        "reference_polarity": ref_polarity,
        "polarity_correct": None if ref_polarity == "unknown" else pred_polarity == ref_polarity,
        "predicted_change_type": pred_change_type,
        "reference_change_type": ref_change_type,
        "change_type_correct": None if ref_change_type == "unknown" else pred_change_type == ref_change_type,
        "hallucination_terms": hallucination_terms,
        "hallucination_rate": round(float(bool(hallucination_terms)), 4),
    }


def _infer_polarity(text: str) -> str:
    if not text:
        return "unknown"
    if any(term in text for term in NEGATION_TERMS):
        return "negative"
    if any(term in text for term in POSITIVE_CHANGE_TERMS):
        return "positive"
    return "unknown"


def _infer_change_type(text: str) -> str:
    matches = []
    tokens = set(_tokenize_semantic_text(text))
    for change_type, terms in CHANGE_TYPE_TERMS.items():
        if terms & tokens or any(term in text for term in terms if " " in term or "-" in term):
            matches.append(change_type)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        return "multiple"
    return "unknown"


def _unsupported_change_terms(prediction: str, reference: str, question: str = "") -> list[str]:
    reference_terms = set()
    prediction_terms = set()
    for change_type, terms in CHANGE_TYPE_TERMS.items():
        if _contains_any(reference, terms) or _contains_any(question, terms):
            reference_terms.add(change_type)
        if _contains_any(prediction, terms):
            prediction_terms.add(change_type)
    return sorted(prediction_terms - reference_terms)


def _contains_any(text: str, terms: set[str]) -> bool:
    tokens = set(_tokenize_semantic_text(text))
    return bool(terms & tokens) or any(term in text for term in terms if " " in term or "-" in term)


def _tokenize_semantic_text(text: str) -> list[str]:
    cleaned = text
    for char in ".,;:!?()[]{}":
        cleaned = cleaned.replace(char, " ")
    cleaned = cleaned.replace("-", " ")
    return cleaned.split()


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
