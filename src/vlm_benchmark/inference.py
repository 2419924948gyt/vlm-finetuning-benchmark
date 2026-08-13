from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .dataset import VLMSample


@dataclass
class Prediction:
    question: str
    prediction: str
    reference: str
    category: str
    image: str
    model: str
    backend: str
    task_type: str = "other"
    change_type: str = "unknown"
    answer_polarity: str = "unknown"
    difficulty: str = "medium"
    source: str = "manual"
    split_group: str = ""
    negative_of: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "question": self.question,
            "prediction": self.prediction,
            "reference": self.reference,
            "category": self.category,
            "image": self.image,
            "model": self.model,
            "backend": self.backend,
            "task_type": self.task_type,
            "change_type": self.change_type,
            "answer_polarity": self.answer_polarity,
            "difficulty": self.difficulty,
            "source": self.source,
            "split_group": self.split_group,
            "negative_of": self.negative_of,
        }


class MockVLM:
    """Deterministic local baseline for demos without model weights."""

    def __init__(self, model_name: str = "mock-vlm-baseline") -> None:
        self.model_name = model_name

    def predict(self, samples: Iterable[VLMSample], image_root: str | Path = ".") -> list[Prediction]:
        predictions = []
        for sample in samples:
            predictions.append(
                Prediction(
                    question=sample.question,
                    prediction=_heuristic_answer(sample),
                    reference=sample.answer,
                    category=sample.category,
                    image=str(Path(image_root) / sample.image),
                    model=self.model_name,
                    backend="mock",
                    task_type=sample.task_type,
                    change_type=sample.change_type,
                    answer_polarity=sample.answer_polarity,
                    difficulty=sample.difficulty,
                    source=sample.source,
                    split_group=sample.split_group,
                    negative_of=sample.negative_of,
                )
            )
        return predictions


class TransformersQwenVL:
    """Qwen-VL inference backend used for real WSL/GPU demos."""

    def __init__(
        self,
        model_name_or_path: str,
        adapter_path: str | None = None,
        device_map: str = "auto",
        load_in_4bit: bool = False,
        max_new_tokens: int = 96,
        local_files_only: bool = True,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.adapter_path = adapter_path
        self.max_new_tokens = max_new_tokens
        self.local_files_only = local_files_only

        try:
            from qwen_vl_utils import process_vision_info
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError(
                "Install training dependencies first: pip install -r requirements-training.txt"
            ) from exc

        self._process_vision_info = process_vision_info
        self.processor = AutoProcessor.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        model_kwargs = {
            "device_map": device_map,
            "trust_remote_code": True,
            "torch_dtype": "auto",
            "local_files_only": local_files_only,
        }
        if load_in_4bit:
            model_kwargs["load_in_4bit"] = True
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name_or_path, **model_kwargs)

        if adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError("Install peft to load a LoRA adapter.") from exc
            self.model = PeftModel.from_pretrained(self.model, adapter_path)

    def predict(self, samples: Iterable[VLMSample], image_root: str | Path = ".") -> list[Prediction]:
        predictions = []
        for sample in samples:
            image_path = Path(image_root) / sample.image
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(image_path)},
                        {"type": "text", "text": sample.question},
                    ],
                }
            ]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = self._process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(self.model.device)
            generated_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
            generated_ids_trimmed = [
                output_ids[len(input_ids) :]
                for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            predictions.append(
                Prediction(
                    question=sample.question,
                    prediction=output_text.strip(),
                    reference=sample.answer,
                    category=sample.category,
                    image=str(image_path),
                    model=self.model_name_or_path if not self.adapter_path else f"{self.model_name_or_path}+{self.adapter_path}",
                    backend="transformers",
                    task_type=sample.task_type,
                    change_type=sample.change_type,
                    answer_polarity=sample.answer_polarity,
                    difficulty=sample.difficulty,
                    source=sample.source,
                    split_group=sample.split_group,
                    negative_of=sample.negative_of,
                )
            )
        return predictions


def _heuristic_answer(sample: VLMSample) -> str:
    question = sample.question.lower()
    if "water" in question:
        return "No visible expansion is observed."
    if "changed" in question or "change" in question:
        return "A new structure appears in the post-event image."
    return "The image shows a visible region related to the question."
