from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.model_paths import model_source_status, resolve_default_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real Qwen-VL base/LoRA inference and reports.")
    parser.add_argument("--model", default=resolve_default_model())
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--input", default="data/sample.jsonl")
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()

    print("Model source:")
    print(model_source_status())

    base_output = "outputs/predictions_qwen_base.jsonl"
    _run_infer(args, adapter_path="", output=base_output)
    subprocess.run(
        ["python", "evaluate_file.py", "--predictions", base_output, "--output", "outputs/eval_qwen_base.md"],
        check=True,
    )

    if args.adapter_path:
        lora_output = "outputs/predictions_qwen_lora.jsonl"
        _run_infer(args, adapter_path=args.adapter_path, output=lora_output)
        subprocess.run(
            [
                "python",
                "compare_runs.py",
                "--base",
                base_output,
                "--adapted",
                lora_output,
                "--output",
                "outputs/comparison_qwen_lora.md",
            ],
            check=True,
        )


def _run_infer(args: argparse.Namespace, adapter_path: str, output: str) -> None:
    command = [
        "python",
        "infer_vlm.py",
        "--backend",
        "transformers",
        "--model",
        args.model,
        "--input",
        args.input,
        "--image-root",
        args.image_root,
        "--output",
        output,
    ]
    if adapter_path:
        command.extend(["--adapter-path", adapter_path])
    if args.load_in_4bit:
        command.append("--load-in-4bit")
    if args.allow_download:
        command.append("--allow-download")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
