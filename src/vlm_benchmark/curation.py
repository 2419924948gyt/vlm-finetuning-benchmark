from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .dataset import VLMSample, load_samples


def dataset_audit(path: str | Path) -> dict[str, Any]:
    samples = load_samples(path)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        if sample.split_group:
            groups[sample.split_group].append(index)

    return {
        "samples": len(samples),
        "category_counts": _count(samples, "category"),
        "task_type_counts": _count(samples, "task_type"),
        "change_type_counts": _count(samples, "change_type"),
        "polarity_counts": _count(samples, "answer_polarity"),
        "difficulty_counts": _count(samples, "difficulty"),
        "source_counts": _count(samples, "source"),
        "missing_images": [sample.image for sample in samples if not Path(sample.image).exists()],
        "split_groups": {group: len(indices) for group, indices in sorted(groups.items())},
        "hard_negative_pairs": sum(1 for sample in samples if sample.negative_of),
        "evidence_bbox_count": sum(1 for sample in samples if sample.evidence_bbox),
        "decoy_change_counts": _count_nonempty(samples, "decoy_change_type"),
    }


def audit_markdown(path: str | Path) -> str:
    audit = dataset_audit(path)
    lines = [
        "# VLM Dataset Audit",
        "",
        f"- Samples: {audit['samples']}",
        f"- Hard-negative samples: {audit['hard_negative_pairs']}",
        f"- Evidence bbox coverage: {audit['evidence_bbox_count'] / max(1, audit['samples']):.1%}",
        f"- Missing images: {len(audit['missing_images'])}",
        "",
        "## Distributions",
        "",
    ]
    for title, key in [
        ("Category", "category_counts"),
        ("Task Type", "task_type_counts"),
        ("Change Type", "change_type_counts"),
        ("Answer Polarity", "polarity_counts"),
        ("Difficulty", "difficulty_counts"),
        ("Source", "source_counts"),
    ]:
        lines.append(f"### {title}")
        lines.extend(_counter_lines(audit[key]))
        lines.append("")
    lines.extend(["## Split Groups", ""])
    lines.append(f"- total groups: {len(audit['split_groups'])}")
    lines.extend(_counter_lines(dict(list(audit["split_groups"].items())[:20]), total=sum(audit["split_groups"].values())))
    if len(audit["split_groups"]) > 20:
        lines.append(f"- ... {len(audit['split_groups']) - 20} more groups omitted")
    if audit["missing_images"]:
        lines.extend(["", "## Missing Images", ""])
        lines.extend(f"- {path}" for path in audit["missing_images"])
    lines.append("")
    return "\n".join(lines)


def _count(samples: list[VLMSample], field: str) -> dict[str, int]:
    return dict(sorted(Counter(getattr(sample, field) for sample in samples).items()))


def _count_nonempty(samples: list[VLMSample], field: str) -> dict[str, int]:
    return dict(sorted(Counter(getattr(sample, field) for sample in samples if getattr(sample, field)).items()))


def _counter_lines(counter: dict[str, int], total: int | None = None) -> list[str]:
    if not counter:
        return ["- none"]
    denominator = total if total is not None else sum(counter.values())
    return [f"- {key}: {value} ({value / denominator:.1%})" for key, value in counter.items()]
