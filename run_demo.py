from __future__ import annotations

import subprocess
import sys


COMMANDS = [
    ["python", "scripts/generate_sample_assets.py"],
    ["python", "prepare_dataset.py", "--input", "data/sample.jsonl", "--format", "qwen", "--output-dir", "outputs/dataset"],
    ["python", "infer_vlm.py", "--backend", "mock", "--input", "data/sample.jsonl", "--output", "outputs/predictions_mock.jsonl"],
    ["python", "evaluate_file.py", "--predictions", "outputs/predictions_mock.jsonl", "--output", "outputs/eval_mock.md"],
    [
        "python",
        "compare_runs.py",
        "--base",
        "data/predictions_base_sample.jsonl",
        "--adapted",
        "data/predictions_lora_sample.jsonl",
        "--output",
        "outputs/comparison_report.md",
    ],
    ["python", "train_lora.py", "--config", "configs/lora_qwen_vl.yaml", "--output-dir", "outputs/training"],
]


def main() -> None:
    for command in COMMANDS:
        print(f"\n$ {' '.join(command)}")
        subprocess.run(command, check=True)
    print("\nDemo pipeline complete. Open outputs/comparison_report.md or run: python app.py")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
