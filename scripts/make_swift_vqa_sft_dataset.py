from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.dataset import load_samples


PROMPT_TEMPLATE = (
    "<image>\n"
    "You are a vision-language model for remote-sensing image understanding.\n"
    "Question: {question}\n"
    "Answer concisely based on the image."
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create ms-swift compatible Qwen-VL VQA SFT JSONL.")
    parser.add_argument("--input", default="data/sample.jsonl")
    parser.add_argument("--output", default="data/qwen_vqa_sft.jsonl")
    args = parser.parse_args()

    rows = []
    for sample in load_samples(args.input):
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": PROMPT_TEMPLATE.format(question=sample.question)},
                    {"role": "assistant", "content": sample.answer},
                ],
                "images": [sample.image],
                "category": sample.category,
                "task_type": sample.task_type,
                "change_type": sample.change_type,
                "answer_polarity": sample.answer_polarity,
                "difficulty": sample.difficulty,
                "source": sample.source,
                "split_group": sample.split_group,
                "negative_of": sample.negative_of,
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {len(rows)} ms-swift SFT rows to {output}")


if __name__ == "__main__":
    main()
