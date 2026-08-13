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
    parser = argparse.ArgumentParser(description="Run Qwen-VL benchmark inference, scoring, summary, and manifest.")
    parser.add_argument("--run-id", default="qwen_base_synthetic")
    parser.add_argument("--input", default="outputs/dataset/synthetic_change_vqa.jsonl")
    parser.add_argument("--output-dir", default="outputs/qwen_benchmark")
    parser.add_argument("--model", default=resolve_default_model())
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = output_dir / f"{args.run_id}_predictions.jsonl"
    report = output_dir / f"{args.run_id}_eval.md"
    summary = output_dir / f"{args.run_id}_summary.md"
    manifest = output_dir / f"{args.run_id}_manifest.json"

    print("Model source:")
    print(model_source_status())

    infer_command = [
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
        str(predictions),
        "--max-new-tokens",
        str(args.max_new_tokens),
    ]
    if args.limit > 0:
        infer_command.extend(["--limit", str(args.limit)])
    if args.adapter_path:
        infer_command.extend(["--adapter-path", args.adapter_path])
    if args.load_in_4bit:
        infer_command.append("--load-in-4bit")
    if args.allow_download:
        infer_command.append("--allow-download")

    _run(infer_command)
    _run(["python", "evaluate_file.py", "--predictions", str(predictions), "--output", str(report)])
    _run(["python", "scripts/summarize_predictions.py", "--predictions", str(predictions), "--output-md", str(summary)])
    _run(
        [
            "python",
            "scripts/write_experiment_manifest.py",
            "--run-id",
            args.run_id,
            "--output",
            str(manifest),
            "--input",
            args.input,
            "--artifact",
            str(predictions),
            "--artifact",
            str(report),
            "--artifact",
            str(summary),
            "--metadata-json",
            _metadata_json(args),
            "--command",
            " ".join(infer_command),
        ]
    )


def _metadata_json(args: argparse.Namespace) -> str:
    import json

    return json.dumps(
        {
            "model": args.model,
            "adapter_path": args.adapter_path,
            "input": args.input,
            "load_in_4bit": args.load_in_4bit,
            "allow_download": args.allow_download,
            "max_new_tokens": args.max_new_tokens,
            "limit": args.limit,
        },
        ensure_ascii=False,
    )


def _run(command: list[str]) -> None:
    print(f"\n$ {' '.join(command)}")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
