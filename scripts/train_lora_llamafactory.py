from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train_lora import _build_llamafactory_command
from src.vlm_benchmark.model_paths import model_source_status, resolve_default_model

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and optionally launch Qwen2.5-VL LoRA training.")
    parser.add_argument("--config", default="configs/lora_qwen_vl.yaml")
    parser.add_argument("--output-dir", default="outputs/training")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without launching training.")
    parser.add_argument("--prepare-data", action="store_true", help="Regenerate Qwen-format train/val JSONL first.")
    args = parser.parse_args()

    if args.prepare_data:
        subprocess.run(
            [
                "python",
                "prepare_dataset.py",
                "--input",
                "data/sample.jsonl",
                "--format",
                "qwen",
                "--output-dir",
                "outputs/dataset",
            ],
            check=True,
        )

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    config.setdefault("model", {})["name_or_path"] = resolve_default_model()
    command = _build_llamafactory_command(config)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_llamafactory_resolved.sh").write_text(command + "\n", encoding="utf-8")

    print("Model source:")
    print(model_source_status())
    print("\nTraining command:")
    print(command)

    if args.dry_run:
        print("\nDry run complete. Install LLaMA-Factory and rerun without --dry-run to train.")
        return

    if shutil.which("llamafactory-cli") is None:
        raise SystemExit(
            "llamafactory-cli was not found. Install it in this Docker/venv first: pip install llamafactory"
        )
    subprocess.run(command, shell=True, check=True)


if __name__ == "__main__":
    main()
