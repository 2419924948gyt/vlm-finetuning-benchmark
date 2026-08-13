from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.model_paths import resolve_default_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a single-variable QLoRA ablation command matrix.")
    parser.add_argument("--config", default="configs/ablation_qwen_vl.yaml")
    parser.add_argument("--output-dir", default="outputs/ablations")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    plan = build_ablation_plan(config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ablation_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "run_ablations.ps1").write_text(_powershell_script(plan), encoding="utf-8")
    (output_dir / "evaluate_ablations.ps1").write_text(_evaluation_script(plan), encoding="utf-8")
    (output_dir / "run_ablations.sh").write_text(_bash_script(plan), encoding="utf-8")
    (output_dir / "evaluate_ablations.sh").write_text(_bash_evaluation_script(plan), encoding="utf-8")
    (output_dir / "ablation_matrix.md").write_text(_matrix_markdown(plan), encoding="utf-8")
    print(_matrix_markdown(plan))


def build_ablation_plan(config: dict[str, Any]) -> dict[str, Any]:
    base = config["base"]
    runs = []
    for run in config["runs"]:
        merged = {**base, **run}
        model = merged["model"]
        if model == "auto":
            model = resolve_default_model()
        output_dir = f"{merged['output_root']}/{merged['run_id']}"
        command = [
            "python",
            "scripts/swift_sft_qwen_compat.py",
            "--model",
            str(model),
            "--dataset",
            str(merged["train_file"]),
            "--train_type",
            "lora",
            "--quant_method",
            "bnb",
            "--quant_bits",
            str(merged["quant_bits"]),
            "--torch_dtype",
            str(merged["torch_dtype"]),
            "--num_train_epochs",
            str(merged["epochs"]),
            "--per_device_train_batch_size",
            str(merged["batch_size"]),
            "--gradient_accumulation_steps",
            str(merged["gradient_accumulation_steps"]),
            "--learning_rate",
            str(merged["learning_rate"]),
            "--max_length",
            str(merged["max_length"]),
            "--seed",
            str(merged["seed"]),
            "--lora_rank",
            str(merged["lora_rank"]),
            "--output_dir",
            output_dir,
        ]
        runs.append(
            {
                "run_id": merged["run_id"],
                "factor": merged["factor"],
                "value": str(merged["value"]),
                "fixed_config": {
                    "model": str(model),
                    "epochs": merged["epochs"],
                    "batch_size": merged["batch_size"],
                    "gradient_accumulation_steps": merged["gradient_accumulation_steps"],
                    "quant_bits": merged["quant_bits"],
                    "torch_dtype": merged["torch_dtype"],
                    "seed": merged["seed"],
                },
                "train_file": merged["train_file"],
                "output_dir": output_dir,
                "expected_outcome": merged["expected_outcome"],
                "command": command,
                "evaluation": {
                    "input": str(merged.get("eval_file", "data/sample.jsonl")),
                    "predictions": f"{output_dir}/predictions.jsonl",
                    "report": f"{output_dir}/eval_report.md",
                    "summary": f"{output_dir}/prediction_summary.md",
                    "manifest": f"{output_dir}/manifest.json",
                    "adapter_path": f"{output_dir}/<checkpoint-path>",
                },
            }
        )
    return {
        "method": "single-variable ablation",
        "primary_metrics": ["semantic_score", "polarity_accuracy", "change_type_accuracy", "unsupported_visual_term_rate"],
        "secondary_metrics": ["char_f1", "rouge_l", "bleu1"],
        "runs": runs,
        "resource_estimate": {
            "gpu": "1 CUDA GPU",
            "runs": len(runs),
            "note": "Run time depends on dataset size; commands are generated but not launched.",
        },
    }


def _powershell_script(plan: dict[str, Any]) -> str:
    lines = [
        "$ErrorActionPreference = 'Stop'",
        "# Generated ablation commands. Run inside the prepared GPU/Docker environment.",
        "",
    ]
    for run in plan["runs"]:
        lines.append(f"# {run['run_id']} | {run['factor']}={run['value']}")
        lines.append(" ".join(_quote(arg) for arg in run["command"]))
        lines.append("")
    return "\n".join(lines)


def _evaluation_script(plan: dict[str, Any]) -> str:
    lines = [
        "$ErrorActionPreference = 'Stop'",
        "# Replace <checkpoint-path> with the actual adapter checkpoint directory for each run.",
        "",
    ]
    for run in plan["runs"]:
        evaluation = run["evaluation"]
        model = run["fixed_config"]["model"]
        lines.append(f"# {run['run_id']} adapter evaluation")
        lines.append(
            " ".join(
                _quote(arg)
                for arg in [
                    "python",
                    "infer_vlm.py",
                    "--backend",
                    "transformers",
                    "--model",
                    model,
                    "--adapter-path",
                    evaluation["adapter_path"],
                    "--input",
                    evaluation["input"],
                    "--output",
                    evaluation["predictions"],
                    "--load-in-4bit",
                ]
            )
        )
        lines.append(
            " ".join(
                _quote(arg)
                for arg in [
                    "python",
                    "evaluate_file.py",
                    "--predictions",
                    evaluation["predictions"],
                    "--output",
                    evaluation["report"],
                ]
            )
        )
        lines.append(
            " ".join(
                _quote(arg)
                for arg in [
                    "python",
                    "scripts/summarize_predictions.py",
                    "--predictions",
                    evaluation["predictions"],
                    "--output-md",
                    evaluation["summary"],
                ]
            )
        )
        lines.append(
            " ".join(
                _quote(arg)
                for arg in [
                    "python",
                    "scripts/write_experiment_manifest.py",
                    "--run-id",
                    run["run_id"],
                    "--output",
                    evaluation["manifest"],
                    "--input",
                    evaluation["input"],
                    "--artifact",
                    evaluation["predictions"],
                    "--artifact",
                    evaluation["report"],
                    "--metadata-json",
                    json.dumps(
                        {
                            "factor": run["factor"],
                            "value": run["value"],
                            "train_file": run["train_file"],
                            "eval_file": evaluation["input"],
                            "adapter_path": evaluation["adapter_path"],
                        },
                        ensure_ascii=False,
                    ),
                    "--command",
                    f"python infer_vlm.py --backend transformers --adapter-path {evaluation['adapter_path']}",
                ]
            )
        )
        lines.append("")
    lines.append("python scripts/aggregate_ablation_results.py --plan outputs/ablations/ablation_plan.json")
    lines.append("")
    return "\n".join(lines)


def _bash_script(plan: dict[str, Any]) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "# Generated ablation commands. Run inside the prepared GPU/Docker environment.",
        "",
    ]
    for run in plan["runs"]:
        lines.append(f"# {run['run_id']} | {run['factor']}={run['value']}")
        lines.append(" ".join(_bash_quote(arg) for arg in run["command"]))
        lines.append("")
    return "\n".join(lines)


def _bash_evaluation_script(plan: dict[str, Any]) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "# Replace <checkpoint-path> with the actual adapter checkpoint directory for each run.",
        "",
    ]
    for run in plan["runs"]:
        evaluation = run["evaluation"]
        model = run["fixed_config"]["model"]
        lines.append(f"# {run['run_id']} adapter evaluation")
        lines.append(
            " ".join(
                _bash_quote(arg)
                for arg in [
                    "python",
                    "infer_vlm.py",
                    "--backend",
                    "transformers",
                    "--model",
                    model,
                    "--adapter-path",
                    evaluation["adapter_path"],
                    "--input",
                    evaluation["input"],
                    "--output",
                    evaluation["predictions"],
                    "--load-in-4bit",
                ]
            )
        )
        lines.append(
            " ".join(
                _bash_quote(arg)
                for arg in [
                    "python",
                    "evaluate_file.py",
                    "--predictions",
                    evaluation["predictions"],
                    "--output",
                    evaluation["report"],
                ]
            )
        )
        lines.append(
            " ".join(
                _bash_quote(arg)
                for arg in [
                    "python",
                    "scripts/summarize_predictions.py",
                    "--predictions",
                    evaluation["predictions"],
                    "--output-md",
                    evaluation["summary"],
                ]
            )
        )
        lines.append(
            " ".join(
                _bash_quote(arg)
                for arg in [
                    "python",
                    "scripts/write_experiment_manifest.py",
                    "--run-id",
                    run["run_id"],
                    "--output",
                    evaluation["manifest"],
                    "--input",
                    evaluation["input"],
                    "--artifact",
                    evaluation["predictions"],
                    "--artifact",
                    evaluation["report"],
                    "--metadata-json",
                    json.dumps(
                        {
                            "factor": run["factor"],
                            "value": run["value"],
                            "train_file": run["train_file"],
                            "eval_file": evaluation["input"],
                            "adapter_path": evaluation["adapter_path"],
                        },
                        ensure_ascii=False,
                    ),
                    "--command",
                    f"python infer_vlm.py --backend transformers --adapter-path {evaluation['adapter_path']}",
                ]
            )
        )
        lines.append("")
    lines.append("python scripts/aggregate_ablation_results.py --plan outputs/ablations/ablation_plan.json")
    lines.append("")
    return "\n".join(lines)


def _matrix_markdown(plan: dict[str, Any]) -> str:
    lines = [
        "# Qwen-VL QLoRA Ablation Matrix",
        "",
        f"- Method: {plan['method']}",
        f"- Runs: {plan['resource_estimate']['runs']}",
        f"- Primary metrics: {', '.join(plan['primary_metrics'])}",
        "",
        "| Run ID | Factor | Value | Train File | Expected Outcome |",
        "| --- | --- | --- | --- | --- |",
    ]
    for run in plan["runs"]:
        lines.append(
            f"| {run['run_id']} | {run['factor']} | {run['value']} | "
            f"{run['train_file']} | {run['expected_outcome']} |"
        )
    lines.append("")
    return "\n".join(lines)


def _quote(value: str) -> str:
    if not value or any(char.isspace() for char in value) or '"' in value:
        escaped = value.replace("`", "``").replace('"', '`"')
        return f'"{escaped}"'
    return value


def _bash_quote(value: str) -> str:
    if not value or any(char.isspace() for char in value) or "'" in value or '"' in value:
        return "'" + value.replace("'", "'\"'\"'") + "'"
    return value


if __name__ == "__main__":
    main()
