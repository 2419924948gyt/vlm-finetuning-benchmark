from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_sample_assets import HEIGHT, WIDTH, _ellipse, _label_bar, _line, _rect, _rect_outline, _write_png
from src.vlm_benchmark.dataset import VLMSample, save_jsonl


CHANGE_TYPES = ["building", "water", "vegetation", "road", "fire", "damage"]
QUESTIONS = {
    "building": "Is there a newly visible building or structure?",
    "water": "Is there a visible water-body expansion?",
    "vegetation": "Is there visible vegetation growth?",
    "road": "Is there a newly visible road or bridge?",
    "fire": "Is there visible fire or burn damage?",
    "damage": "Is there visible structural damage?",
}
POSITIVE_ANSWERS = {
    "building": "Yes, a new building-like structure is visible.",
    "water": "Yes, a water-body expansion is visible.",
    "vegetation": "Yes, vegetation growth is visible.",
    "road": "Yes, a new road or bridge is visible.",
    "fire": "Yes, fire or burn damage is visible.",
    "damage": "Yes, structural damage is visible.",
}
NEGATIVE_ANSWERS = {
    "building": "No obvious new building or structure is visible.",
    "water": "No obvious water-body expansion is visible.",
    "vegetation": "No obvious vegetation growth is visible.",
    "road": "No newly visible road or bridge is present.",
    "fire": "No visible fire or burn damage is present.",
    "damage": "No visible structural damage is present.",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a controlled synthetic remote-sensing change VQA dataset.")
    parser.add_argument("--output", default="outputs/dataset/synthetic_change_vqa.jsonl")
    parser.add_argument("--image-dir", default="images/synthetic_change")
    parser.add_argument("--per-change-type", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    samples = generate_dataset(args.image_dir, args.per_change_type, args.seed)
    save_jsonl([sample.to_dict() for sample in samples], args.output)
    print(f"Wrote {len(samples)} samples to {args.output}")


def generate_dataset(image_dir: str | Path, per_change_type: int = 60, seed: int = 42) -> list[VLMSample]:
    if per_change_type % 2 != 0:
        raise ValueError("--per-change-type must be even to keep positive/negative balance.")
    rng = random.Random(seed)
    output_dir = Path(image_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    half = per_change_type // 2
    for change_type in CHANGE_TYPES:
        for index in range(half):
            image_path = output_dir / f"{change_type}_pos_{index:03d}.png"
            canvas, bbox = _scene(change_type, rng, positive=True)
            _write_png(image_path, canvas)
            samples.append(_sample(image_path, change_type, "positive", index, "synthetic_controlled", bbox))
        for index in range(half):
            decoy = CHANGE_TYPES[(CHANGE_TYPES.index(change_type) + 1 + index) % len(CHANGE_TYPES)]
            image_path = output_dir / f"{change_type}_neg_{index:03d}.png"
            canvas, bbox = _scene(decoy, rng, positive=True)
            _write_png(image_path, canvas)
            samples.append(
                _sample(
                    image_path,
                    change_type,
                    "negative",
                    index,
                    "synthetic_controlled_hard_negative",
                    bbox,
                    decoy_change_type=decoy,
                )
            )
    return samples


def _sample(
    image_path: Path,
    change_type: str,
    polarity: str,
    index: int,
    source: str,
    evidence_bbox: tuple[int, int, int, int],
    decoy_change_type: str = "",
) -> VLMSample:
    return VLMSample(
        image=str(image_path).replace("\\", "/"),
        question=QUESTIONS[change_type],
        answer=POSITIVE_ANSWERS[change_type] if polarity == "positive" else NEGATIVE_ANSWERS[change_type],
        category="remote_sensing_change",
        task_type="change_presence",
        change_type=change_type,
        answer_polarity=polarity,
        difficulty="hard" if polarity == "negative" else "medium",
        source=source,
        split_group=f"synthetic_{change_type}_{polarity}_{index:03d}",
        negative_of="" if polarity == "positive" else f"decoy_change_for_{change_type}_{index:03d}",
        evidence_bbox=",".join(str(value) for value in evidence_bbox),
        decoy_change_type=decoy_change_type,
    )


def _scene(
    change_type: str,
    rng: random.Random,
    positive: bool,
) -> tuple[list[list[tuple[int, int, int]]], tuple[int, int, int, int]]:
    canvas = _base_scene(rng)
    bbox = (286, 48, 472, 244)
    if positive:
        bbox = _draw_change(canvas, change_type, rng)
    _rect_outline(canvas, 286, 48, 472, 244, (210, 50, 48), 4)
    _label_bar(canvas, 40, 258, 226, "before")
    _label_bar(canvas, 286, 258, 472, "after")
    return canvas, bbox


def _base_scene(rng: random.Random) -> list[list[tuple[int, int, int]]]:
    canvas = [[(224, 228, 218) for _ in range(WIDTH)] for _ in range(HEIGHT)]
    _rect(canvas, 40, 48, 226, 244, (94, 128, 88))
    _rect(canvas, 286, 48, 472, 244, (94, 128, 88))
    for offset in range(-3, 4):
        _line(canvas, 40, 202 + offset, 226, 98 + offset, (154, 146, 128))
        _line(canvas, 286, 202 + offset, 472, 98 + offset, (154, 146, 128))
    return canvas


def _draw_change(
    canvas: list[list[tuple[int, int, int]]],
    change_type: str,
    rng: random.Random,
) -> tuple[int, int, int, int]:
    x_shift = rng.randrange(-16, 17)
    y_shift = rng.randrange(-12, 13)
    if change_type == "building":
        bbox = (348 + x_shift, 126 + y_shift, 414 + x_shift, 180 + y_shift)
        _rect(canvas, *bbox, (184, 188, 180))
        _rect_outline(canvas, *bbox, (112, 116, 112), 2)
    elif change_type == "water":
        bbox = (332 + x_shift, 106 + y_shift, 432 + x_shift, 194 + y_shift)
        _ellipse(canvas, *bbox, (54, 122, 170))
    elif change_type == "vegetation":
        boxes = []
        for _ in range(7):
            x = rng.randrange(326, 438)
            y = rng.randrange(92, 196)
            boxes.append((x, y, x + 22, y + 18))
            _ellipse(canvas, x, y, x + 22, y + 18, (52, 142, 70))
        bbox = (
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[2] for box in boxes),
            max(box[3] for box in boxes),
        )
    elif change_type == "road":
        for offset in range(-5, 6):
            _line(canvas, 306, 226 + offset, 458, 130 + offset, (118, 112, 104))
        bbox = (306, 125, 458, 231)
    elif change_type == "fire":
        bbox = (350 + x_shift, 132 + y_shift, 416 + x_shift, 192 + y_shift)
        _ellipse(canvas, *bbox, (92, 78, 66))
        _ellipse(canvas, 362 + x_shift, 140 + y_shift, 402 + x_shift, 176 + y_shift, (214, 94, 42))
    elif change_type == "damage":
        bbox = (350 + x_shift, 132 + y_shift, 416 + x_shift, 186 + y_shift)
        _rect(canvas, *bbox, (126, 118, 106))
        for offset in range(0, 54, 8):
            _line(canvas, 350 + x_shift, 132 + y_shift + offset, 416 + x_shift, 186 + y_shift - offset, (74, 70, 66))
    else:
        bbox = (286, 48, 472, 244)
    return bbox


if __name__ == "__main__":
    main()
