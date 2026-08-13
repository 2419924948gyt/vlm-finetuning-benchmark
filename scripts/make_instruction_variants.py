from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.dataset import VLMSample, load_samples, save_jsonl


POSITIVE_EXISTENCE_QUESTIONS = {
    "building": "Is there a newly visible building or structure?",
    "water": "Is there a visible water-body expansion?",
    "vegetation": "Is there visible vegetation growth?",
    "road": "Is there a newly visible road or bridge?",
    "fire": "Is there visible fire or burn damage?",
    "damage": "Is there visible structural damage?",
}

POSITIVE_EXISTENCE_ANSWERS = {
    "building": "Yes, a new building-like structure is visible.",
    "water": "Yes, a water-body expansion is visible.",
    "vegetation": "Yes, vegetation growth is visible.",
    "road": "Yes, a new road or bridge is visible.",
    "fire": "Yes, fire or burn damage is visible.",
    "damage": "Yes, structural damage is visible.",
}

NEGATIVE_PARAPHRASES = {
    "water": [
        ("Does the image show water expansion?", "No, the image does not show obvious water expansion."),
        ("Can you identify an expanded water body?", "No expanded water body is visible."),
    ],
    "building": [
        ("Does the image show a new building?", "No obvious new building is visible."),
        ("Can you identify a new structure?", "No new structure is visible."),
    ],
    "vegetation": [
        ("Does the image show vegetation expansion?", "No vegetation expansion is visible."),
        ("Can you identify increased vegetation?", "No increased vegetation is visible."),
    ],
    "road": [
        ("Does the image show a new road or bridge?", "No new road or bridge is visible."),
        ("Can you identify new transport infrastructure?", "No new transport infrastructure is visible."),
    ],
    "fire": [
        ("Does the image show fire or burn damage?", "No fire or burn damage is visible."),
        ("Can you identify a burned area?", "No burned area is visible."),
    ],
    "damage": [
        ("Does the image show structural damage?", "No structural damage is visible."),
        ("Can you identify destroyed structures?", "No destroyed structures are visible."),
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create metadata-preserving instruction variants for VLM VQA samples.")
    parser.add_argument("--input", default="data/sample.jsonl")
    parser.add_argument("--output", default="outputs/dataset/instruction_variants.jsonl")
    parser.add_argument("--include-original", action="store_true")
    args = parser.parse_args()

    samples = load_samples(args.input)
    variants = make_instruction_variants(samples)
    rows = [sample.to_dict() for sample in samples] if args.include_original else []
    rows.extend(sample.to_dict() for sample in variants)
    save_jsonl(rows, args.output)
    print(f"Wrote {len(variants)} instruction variants to {args.output}")


def make_instruction_variants(samples: list[VLMSample]) -> list[VLMSample]:
    variants = []
    for index, sample in enumerate(samples):
        base_id = f"{sample.image}#{index}"
        if sample.answer_polarity == "positive":
            variants.extend(_positive_variants(sample, base_id))
        elif sample.answer_polarity == "negative":
            variants.extend(_negative_variants(sample, base_id))
    return variants


def _positive_variants(sample: VLMSample, base_id: str) -> list[VLMSample]:
    change_type = sample.change_type
    variants = [
        VLMSample(
            image=sample.image,
            question="What is the main visual change in the highlighted region?",
            answer=sample.answer,
            category=sample.category,
            task_type="change_type",
            change_type=change_type,
            answer_polarity="positive",
            difficulty="medium",
            source=f"instruction_variant:{sample.source}",
            split_group=sample.split_group or sample.image,
            negative_of=base_id,
        )
    ]
    if change_type in POSITIVE_EXISTENCE_QUESTIONS:
        variants.append(
            VLMSample(
                image=sample.image,
                question=POSITIVE_EXISTENCE_QUESTIONS[change_type],
                answer=POSITIVE_EXISTENCE_ANSWERS[change_type],
                category=sample.category,
                task_type="change_presence",
                change_type=change_type,
                answer_polarity="positive",
                difficulty="medium",
                source=f"instruction_variant:{sample.source}",
                split_group=sample.split_group or sample.image,
                negative_of=base_id,
            )
        )
    return variants


def _negative_variants(sample: VLMSample, base_id: str) -> list[VLMSample]:
    change_type = sample.change_type
    variants = []
    for question, answer in NEGATIVE_PARAPHRASES.get(change_type, []):
        variants.append(
            VLMSample(
                image=sample.image,
                question=question,
                answer=answer,
                category=sample.category,
                task_type="change_presence",
                change_type=change_type,
                answer_polarity="negative",
                difficulty="medium",
                source=f"instruction_variant:{sample.source}",
                split_group=sample.split_group or sample.image,
                negative_of=base_id,
            )
        )
    return variants


if __name__ == "__main__":
    main()
