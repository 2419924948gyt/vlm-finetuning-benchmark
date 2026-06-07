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
    }


def to_llava_record(sample: VLMSample) -> dict:
    return {
        "image": sample.image,
        "conversations": [
            {"from": "human", "value": f"<image>\n{sample.question}"},
            {"from": "gpt", "value": sample.answer},
        ],
        "category": sample.category,
    }

