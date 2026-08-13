from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .dataset import load_samples
from .metrics import evaluate_answer
from .model_paths import model_source_status


def dataset_preview(path: str | Path = "data/sample.jsonl") -> list[list[str]]:
    rows = []
    for sample in load_samples(path):
        rows.append([sample.image, sample.question, sample.answer, sample.category])
    return rows


def dataset_stats(path: str | Path = "data/sample.jsonl") -> dict[str, Any]:
    samples = load_samples(path)
    categories: dict[str, int] = {}
    for sample in samples:
        categories[sample.category] = categories.get(sample.category, 0) + 1
    return {
        "samples": len(samples),
        "categories": categories,
        "has_images": sum(1 for sample in samples if Path(sample.image).exists()),
    }


def prediction_metric_rows(path: str | Path = "outputs/predictions_mock.jsonl") -> list[list[str | float]]:
    prediction_path = Path(path)
    if not prediction_path.exists():
        return []
    rows = []
    for line in prediction_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        score = evaluate_answer(item["prediction"], item["reference"], item.get("question", "")).to_dict()
        rows.append(
            [
                item.get("question", ""),
                item.get("category", "unknown"),
                score["exact_match"],
                score["char_f1"],
                score["bleu1"],
                score["bleu4"],
                score["rouge_l"],
                score["polarity_correct"],
                score["change_type_correct"],
                score["hallucination_rate"],
            ]
        )
    return rows


def training_command(path: str | Path = "outputs/training/train_llamafactory.ps1") -> str:
    command_path = Path(path)
    if not command_path.exists():
        return "Run `python train_lora.py --config configs/lora_qwen_vl.yaml` to generate the training command."
    return command_path.read_text(encoding="utf-8").strip()


def project_status_markdown() -> str:
    stats = dataset_stats()
    model_status = model_source_status()
    image_state = "ready" if stats["has_images"] == stats["samples"] else "missing images"
    return "\n".join(
        [
            "## Demo Status",
            "",
            f"- Dataset samples: {stats['samples']}",
            f"- Categories: {json.dumps(stats['categories'], ensure_ascii=False)}",
            f"- Sample images: {image_state}",
            "- Offline demo: ready through `mock` backend",
            "- Real VLM path: use `transformers` backend in WSL with CUDA",
            "- LoRA path: generated through LLaMA-Factory command scaffold",
            "- Docker path: mount the same `MODELSCOPE_CACHE_DIR` to reuse downloaded Qwen weights",
            f"- Resolved model: `{model_status['resolved_model']}`",
            f"- Model source: {model_status['source']}",
            "",
            "## WSL GPU Checklist",
            "",
            "```bash",
            "nvidia-smi",
            "python -c \"import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))\"",
            "python infer_vlm.py --backend transformers --model Qwen/Qwen2.5-VL-3B-Instruct --load-in-4bit",
            "```",
        ]
    )
