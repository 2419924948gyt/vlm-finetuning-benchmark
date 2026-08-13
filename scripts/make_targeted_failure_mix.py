from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_synthetic_change_dataset import (
    CHANGE_TYPES,
    NEGATIVE_ANSWERS,
    POSITIVE_ANSWERS,
    QUESTIONS,
    _scene,
    _write_png,
)
from src.vlm_benchmark.dataset import VLMSample, load_samples, save_jsonl


DEFAULT_TARGET_TYPES = ["damage", "building", "fire", "road"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Augment a train split with targeted synthetic samples for weak validation slices."
    )
    parser.add_argument("--input", required=True, help="Base raw VLM JSONL train split.")
    parser.add_argument("--output", required=True, help="Augmented raw VLM JSONL output.")
    parser.add_argument("--image-dir", default="images/synthetic_change_targeted")
    parser.add_argument("--target-change-types", nargs="+", default=DEFAULT_TARGET_TYPES)
    parser.add_argument("--per-change-type", type=int, default=24)
    parser.add_argument("--seed", type=int, default=314)
    args = parser.parse_args()

    base_samples = load_samples(args.input)
    targeted = generate_targeted_samples(
        image_dir=args.image_dir,
        target_change_types=args.target_change_types,
        per_change_type=args.per_change_type,
        seed=args.seed,
    )
    save_jsonl([sample.to_dict() for sample in [*base_samples, *targeted]], args.output)
    print(f"Wrote {len(base_samples)} base + {len(targeted)} targeted samples to {args.output}")


def generate_targeted_samples(
    image_dir: str | Path,
    target_change_types: list[str] | tuple[str, ...] = DEFAULT_TARGET_TYPES,
    per_change_type: int = 24,
    seed: int = 314,
) -> list[VLMSample]:
    if per_change_type <= 0 or per_change_type % 2 != 0:
        raise ValueError("--per-change-type must be a positive even number.")
    unknown = sorted(set(target_change_types) - set(CHANGE_TYPES))
    if unknown:
        raise ValueError(f"Unknown change types: {unknown}")

    rng = random.Random(seed)
    output_dir = Path(image_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    samples: list[VLMSample] = []
    half = per_change_type // 2
    for change_type in target_change_types:
        for index in range(half):
            image_path = output_dir / f"{change_type}_targeted_pos_{index:03d}.png"
            canvas, bbox = _scene(change_type, rng, positive=True)
            _write_png(image_path, canvas)
            samples.append(_targeted_sample(image_path, change_type, "positive", index, bbox))

        decoys = _decoy_cycle(change_type, target_change_types)
        for index in range(half):
            decoy = decoys[index % len(decoys)]
            image_path = output_dir / f"{change_type}_targeted_neg_{index:03d}.png"
            canvas, bbox = _scene(decoy, rng, positive=True)
            _write_png(image_path, canvas)
            samples.append(_targeted_sample(image_path, change_type, "negative", index, bbox, decoy))
    return samples


def _decoy_cycle(change_type: str, target_change_types: list[str] | tuple[str, ...]) -> list[str]:
    preferred = [item for item in target_change_types if item != change_type]
    fallback = [item for item in CHANGE_TYPES if item != change_type and item not in preferred]
    return [*preferred, *fallback]


def _targeted_sample(
    image_path: Path,
    change_type: str,
    polarity: str,
    index: int,
    evidence_bbox: tuple[int, int, int, int],
    decoy_change_type: str = "",
) -> VLMSample:
    prompt = QUESTIONS[change_type]
    answer = POSITIVE_ANSWERS[change_type] if polarity == "positive" else NEGATIVE_ANSWERS[change_type]
    return VLMSample(
        image=str(image_path).replace("\\", "/"),
        question=prompt,
        answer=answer,
        category="remote_sensing_change",
        task_type="change_presence",
        change_type=change_type,
        answer_polarity=polarity,
        difficulty="hard",
        source="synthetic_targeted_failure_mix",
        split_group=f"targeted_{change_type}_{polarity}_{index:03d}",
        negative_of="" if polarity == "positive" else f"targeted_decoy_for_{change_type}_{index:03d}",
        evidence_bbox=",".join(str(value) for value in evidence_bbox),
        decoy_change_type=decoy_change_type,
    )


if __name__ == "__main__":
    main()
