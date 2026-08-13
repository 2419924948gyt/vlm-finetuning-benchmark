from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = {"image", "question", "answer", "category"}
OPTIONAL_FIELDS = {
    "task_type",
    "change_type",
    "answer_polarity",
    "difficulty",
    "source",
    "split_group",
    "negative_of",
    "evidence_bbox",
    "decoy_change_type",
}
TASK_TYPES = {"change_presence", "change_type", "object_attribute", "scene_description", "other"}
CHANGE_TYPES = {"building", "water", "vegetation", "road", "fire", "damage", "none", "unknown", "multiple"}
ANSWER_POLARITIES = {"positive", "negative", "unknown"}
DIFFICULTIES = {"easy", "medium", "hard"}


@dataclass
class VLMSample:
    image: str
    question: str
    answer: str
    category: str
    task_type: str = "other"
    change_type: str = "unknown"
    answer_polarity: str = "unknown"
    difficulty: str = "medium"
    source: str = "manual"
    split_group: str = ""
    negative_of: str = ""
    evidence_bbox: str = ""
    decoy_change_type: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "image": self.image,
            "question": self.question,
            "answer": self.answer,
            "category": self.category,
            "task_type": self.task_type,
            "change_type": self.change_type,
            "answer_polarity": self.answer_polarity,
            "difficulty": self.difficulty,
            "source": self.source,
            "split_group": self.split_group,
            "negative_of": self.negative_of,
            "evidence_bbox": self.evidence_bbox,
            "decoy_change_type": self.decoy_change_type,
        }


def validate_sample(item: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    missing = REQUIRED_FIELDS - set(item)
    if missing:
        errors.append(f"missing_fields={sorted(missing)}")
    for field in REQUIRED_FIELDS & set(item):
        if not isinstance(item[field], str) or not item[field].strip():
            errors.append(f"invalid_{field}")
    for field in OPTIONAL_FIELDS & set(item):
        if item[field] is not None and not isinstance(item[field], str):
            errors.append(f"invalid_{field}")
    if item.get("task_type") and item["task_type"] not in TASK_TYPES:
        errors.append(f"unknown_task_type={item['task_type']}")
    if item.get("change_type") and item["change_type"] not in CHANGE_TYPES:
        errors.append(f"unknown_change_type={item['change_type']}")
    if item.get("answer_polarity") and item["answer_polarity"] not in ANSWER_POLARITIES:
        errors.append(f"unknown_answer_polarity={item['answer_polarity']}")
    if item.get("difficulty") and item["difficulty"] not in DIFFICULTIES:
        errors.append(f"unknown_difficulty={item['difficulty']}")
    return errors


def load_samples(path: str | Path) -> list[VLMSample]:
    samples: list[VLMSample] = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        errors = validate_sample(item)
        if errors:
            raise ValueError(f"Invalid sample at line {line_no}: {errors}")
        payload = {field: item[field] for field in REQUIRED_FIELDS}
        for field in OPTIONAL_FIELDS:
            if field in item and item[field] is not None:
                payload[field] = item[field]
        samples.append(VLMSample(**payload))
    return samples


def save_jsonl(items: list[dict[str, Any]], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + "\n",
        encoding="utf-8",
    )
