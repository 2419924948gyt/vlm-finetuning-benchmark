from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.vlm_benchmark.model_paths import resolve_default_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LoRA training launch files.")
    parser.add_argument("--config", default="configs/lora_qwen_vl.yaml")
    parser.add_argument("--output-dir", default="outputs/training")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    launch = {
        "note": "This project is model-ready. Install torch/transformers/LLaMA-Factory before launching real training.",
        "llamafactory_command": _build_llamafactory_command(config),
        "config": config,
    }
    (output_dir / "launch_plan.json").write_text(
        json.dumps(launch, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "train_llamafactory.ps1").write_text(
        launch["llamafactory_command"] + "\n",
        encoding="utf-8",
    )
    print(f"Wrote training launch files to {output_dir}")


def _build_llamafactory_command(config: dict) -> str:
    model = config["model"].get("name_or_path") or resolve_default_model()
    if model == "auto":
        model = resolve_default_model()
    train_file = config["data"]["train_file"]
    val_file = config["data"]["validation_file"]
    training = config["training"]
    lora = config["lora"]
    target_modules = ",".join(lora["target_modules"])
    return (
        "llamafactory-cli train "
        f"--model_name_or_path {model} "
        "--stage sft --do_train true --finetuning_type lora "
        f"--dataset_dir . --dataset {train_file} --eval_dataset {val_file} "
        f"--learning_rate {training['learning_rate']} "
        f"--num_train_epochs {training['num_train_epochs']} "
        f"--per_device_train_batch_size {training['per_device_train_batch_size']} "
        f"--gradient_accumulation_steps {training['gradient_accumulation_steps']} "
        f"--lora_rank {lora['rank']} --lora_alpha {lora['alpha']} "
        f"--lora_dropout {lora['dropout']} --lora_target {target_modules} "
        "--fp16 "
        "--output_dir outputs/qwen_vl_lora"
    )


if __name__ == "__main__":
    main()
