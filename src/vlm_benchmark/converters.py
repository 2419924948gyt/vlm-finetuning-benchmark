from __future__ import annotations

from .dataset import VLMSample


def to_qwen_vl_messages(sample: VLMSample) -> dict:
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": sample.image},
                    {"type": "text", "text": sample.question},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": sample.answer}],
            },
        ],
        "category": sample.category,
        "task_type": sample.task_type,
        "change_type": sample.change_type,
        "answer_polarity": sample.answer_polarity,
        "difficulty": sample.difficulty,
        "source": sample.source,
        "split_group": sample.split_group,
        "negative_of": sample.negative_of,
    }


def to_llava_record(sample: VLMSample) -> dict:
    return {
        "image": sample.image,
        "conversations": [
            {"from": "human", "value": f"<image>\n{sample.question}"},
            {"from": "gpt", "value": sample.answer},
        ],
        "category": sample.category,
        "task_type": sample.task_type,
        "change_type": sample.change_type,
        "answer_polarity": sample.answer_polarity,
        "difficulty": sample.difficulty,
        "source": sample.source,
        "split_group": sample.split_group,
        "negative_of": sample.negative_of,
    }
