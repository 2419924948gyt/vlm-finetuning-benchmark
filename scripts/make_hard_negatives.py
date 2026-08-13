from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.dataset import VLMSample, load_samples, save_jsonl


NEGATIVE_QUESTIONS = {
    "building": "Is there a visible new building or structure in the highlighted region?",
    "water": "Is there a visible water-body expansion?",
    "vegetation": "Is there an obvious vegetation expansion?",
    "road": "Is there a newly visible road or bridge?",
    "fire": "Is there visible fire or burn damage?",
    "damage": "Is there obvious structural damage?",
}

NEGATIVE_ANSWERS = {
    "building": "No obvious new building or structure is visible.",
    "water": "No obvious water-body expansion is visible.",
    "vegetation": "No obvious vegetation expansion is visible.",
    "road": "No newly visible road or bridge is present.",
    "fire": "No visible fire or burn damage is present.",
    "damage": "No obvious structural damage is visible.",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create rule-based hard-negative VLM VQA samples.")
    parser.add_argument("--input", default="data/sample.jsonl")
    parser.add_argument("--output", default="outputs/dataset/hard_negatives.jsonl")
    parser.add_argument("--include-original", action="store_true")
    args = parser.parse_args()

    samples = load_samples(args.input)
    generated = make_hard_negatives(samples)
    rows = [sample.to_dict() for sample in samples] if args.include_original else []
    rows.extend(sample.to_dict() for sample in generated)
    save_jsonl(rows, args.output)
    print(f"Wrote {len(generated)} hard-negative samples to {args.output}")


def make_hard_negatives(samples: list[VLMSample]) -> list[VLMSample]:
    generated = []
    for index, sample in enumerate(samples):
        true_type = sample.change_type if sample.change_type != "unknown" else _infer_type_from_text(sample.answer)
        for negative_type, question in NEGATIVE_QUESTIONS.items():
            if negative_type == true_type:
                continue
            generated.append(
                VLMSample(
                    image=sample.image,
                    question=question,
                    answer=NEGATIVE_ANSWERS[negative_type],
                    category=sample.category,
                    task_type="change_presence",
                    change_type=negative_type,
                    answer_polarity="negative",
                    difficulty="hard",
                    source=f"hard_negative:{sample.source}",
                    split_group=sample.split_group or sample.image,
                    negative_of=f"{sample.image}#{index}",
                )
            )
    return generated


def _infer_type_from_text(text: str) -> str:
    normalized = text.lower()
    for change_type, terms in {
        "building": ["building", "structure"],
        "water": ["water", "flood"],
        "vegetation": ["vegetation", "forest", "tree", "green"],
        "road": ["road", "bridge"],
        "fire": ["fire", "burn", "smoke"],
        "damage": ["damage", "collapse", "destroyed"],
    }.items():
        if any(term in normalized for term in terms):
            return change_type
    return "unknown"


if __name__ == "__main__":
    main()
