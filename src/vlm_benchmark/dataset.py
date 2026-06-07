from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = {"image", "question", "answer", "category"}


@dataclass
class VLMSample:
    image: str
    question: str
    answer: str
    category: str

    def to_dict(self) -> dict[str, str]:
        return {
            "image": self.image,
            "question": self.question,
            "answer": self.answer,
            "category": self.category,
        }


def validate_sample(item: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    missing = REQUIRED_FIELDS - set(item)
    if missing:
        errors.append(f"missing_fields={sorted(missing)}")
    for field in REQUIRED_FIELDS & set(item):
        if not isinstance(item[field], str) or not item[field].strip():
            errors.append(f"invalid_{field}")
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
        samples.append(VLMSample(**{field: item[field] for field in REQUIRED_FIELDS}))
    return samples


def save_jsonl(items: list[dict[str, Any]], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + "\n",
        encoding="utf-8",
    )

