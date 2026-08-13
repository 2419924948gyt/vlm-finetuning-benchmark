from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence


COMMANDS = [
    ["python", "-m", "unittest", "discover", "-s", "tests"],
    ["python", "run_demo.py"],
    [
        "python",
        "scripts/make_hard_negatives.py",
        "--input",
        "data/sample.jsonl",
        "--output",
        "outputs/dataset/hard_negatives.jsonl",
        "--include-original",
    ],
    [
        "python",
        "scripts/make_instruction_variants.py",
        "--input",
        "data/sample.jsonl",
        "--output",
        "outputs/dataset/instruction_variants.jsonl",
        "--include-original",
    ],
    [
        "python",
        "scripts/make_swift_vqa_sft_dataset.py",
        "--input",
        "outputs/dataset/hard_negatives.jsonl",
        "--output",
        "outputs/dataset/hard_negatives_qwen_sft.jsonl",
    ],
    [
        "python",
        "scripts/make_swift_vqa_sft_dataset.py",
        "--input",
        "outputs/dataset/instruction_variants.jsonl",
        "--output",
        "outputs/dataset/instruction_variants_qwen_sft.jsonl",
    ],
    [
        "python",
        "scripts/generate_synthetic_change_dataset.py",
        "--output",
        "outputs/dataset/synthetic_change_vqa.jsonl",
        "--image-dir",
        "images/synthetic_change",
        "--per-change-type",
        "60",
        "--seed",
        "42",
    ],
    [
        "python",
        "scripts/make_swift_vqa_sft_dataset.py",
        "--input",
        "outputs/dataset/synthetic_change_vqa.jsonl",
        "--output",
        "outputs/dataset/synthetic_change_qwen_sft.jsonl",
    ],
    [
        "python",
        "scripts/split_dataset.py",
        "--input",
        "outputs/dataset/synthetic_change_vqa.jsonl",
        "--train-output",
        "outputs/dataset/synthetic_change_train.jsonl",
        "--val-output",
        "outputs/dataset/synthetic_change_val.jsonl",
        "--val-ratio",
        "0.2",
        "--seed",
        "42",
        "--grouped-split",
    ],
    [
        "python",
        "scripts/make_swift_vqa_sft_dataset.py",
        "--input",
        "outputs/dataset/synthetic_change_train.jsonl",
        "--output",
        "outputs/dataset/synthetic_change_train_qwen_sft.jsonl",
    ],
    [
        "python",
        "scripts/make_swift_vqa_sft_dataset.py",
        "--input",
        "outputs/dataset/synthetic_change_val.jsonl",
        "--output",
        "outputs/dataset/synthetic_change_val_qwen_sft.jsonl",
    ],
    [
        "python",
        "scripts/filter_dataset.py",
        "--input",
        "outputs/dataset/synthetic_change_train.jsonl",
        "--output",
        "outputs/dataset/synthetic_change_train_positive_only.jsonl",
        "--where",
        "answer_polarity=positive",
    ],
    [
        "python",
        "scripts/make_swift_vqa_sft_dataset.py",
        "--input",
        "outputs/dataset/synthetic_change_train_positive_only.jsonl",
        "--output",
        "outputs/dataset/synthetic_change_train_positive_only_qwen_sft.jsonl",
    ],
    [
        "python",
        "scripts/make_targeted_failure_mix.py",
        "--input",
        "outputs/dataset/synthetic_change_train.jsonl",
        "--output",
        "outputs/dataset/synthetic_change_train_targeted_failure_mix.jsonl",
        "--image-dir",
        "images/synthetic_change_targeted",
        "--target-change-types",
        "damage",
        "building",
        "fire",
        "road",
        "--per-change-type",
        "24",
        "--seed",
        "314",
    ],
    [
        "python",
        "scripts/make_swift_vqa_sft_dataset.py",
        "--input",
        "outputs/dataset/synthetic_change_train_targeted_failure_mix.jsonl",
        "--output",
        "outputs/dataset/synthetic_change_train_targeted_failure_mix_qwen_sft.jsonl",
    ],
    [
        "python",
        "scripts/make_balanced_eval_subset.py",
        "--input",
        "outputs/dataset/synthetic_change_vqa.jsonl",
        "--output",
        "outputs/dataset/synthetic_change_eval_24.jsonl",
        "--per-cell",
        "2",
        "--seed",
        "42",
    ],
    ["python", "scripts/audit_dataset.py", "--input", "data/sample.jsonl", "--output", "outputs/dataset_audit.md"],
    [
        "python",
        "scripts/audit_dataset.py",
        "--input",
        "outputs/dataset/hard_negatives.jsonl",
        "--output",
        "outputs/hard_negative_dataset_audit.md",
    ],
    [
        "python",
        "scripts/check_benchmark_readiness.py",
        "--input",
        "outputs/dataset/instruction_variants.jsonl",
        "--output",
        "outputs/instruction_variant_readiness.md",
    ],
    [
        "python",
        "scripts/audit_dataset.py",
        "--input",
        "outputs/dataset/synthetic_change_vqa.jsonl",
        "--output",
        "outputs/synthetic_change_dataset_audit.md",
    ],
    [
        "python",
        "scripts/check_benchmark_readiness.py",
        "--input",
        "outputs/dataset/synthetic_change_vqa.jsonl",
        "--output",
        "outputs/synthetic_change_readiness.md",
    ],
    [
        "python",
        "scripts/plan_dataset_expansion.py",
        "--input",
        "outputs/dataset/instruction_variants.jsonl",
        "--target-per-change-type",
        "60",
        "--target-positive-ratio",
        "0.5",
        "--output-md",
        "outputs/dataset_expansion_plan.md",
        "--output-csv",
        "outputs/dataset_expansion_plan.csv",
    ],
    [
        "python",
        "infer_vlm.py",
        "--backend",
        "mock",
        "--input",
        "outputs/dataset/hard_negatives.jsonl",
        "--output",
        "outputs/predictions_hardneg_mock.jsonl",
    ],
    [
        "python",
        "infer_vlm.py",
        "--backend",
        "mock",
        "--input",
        "outputs/dataset/instruction_variants.jsonl",
        "--output",
        "outputs/predictions_instruction_variants_mock.jsonl",
    ],
    [
        "python",
        "infer_vlm.py",
        "--backend",
        "mock",
        "--input",
        "outputs/dataset/synthetic_change_vqa.jsonl",
        "--output",
        "outputs/predictions_synthetic_change_mock.jsonl",
    ],
    [
        "python",
        "evaluate_file.py",
        "--predictions",
        "outputs/predictions_hardneg_mock.jsonl",
        "--output",
        "outputs/eval_hardneg_mock.md",
    ],
    [
        "python",
        "evaluate_file.py",
        "--predictions",
        "outputs/predictions_instruction_variants_mock.jsonl",
        "--output",
        "outputs/eval_instruction_variants_mock.md",
    ],
    [
        "python",
        "evaluate_file.py",
        "--predictions",
        "outputs/predictions_synthetic_change_mock.jsonl",
        "--output",
        "outputs/eval_synthetic_change_mock.md",
    ],
    [
        "python",
        "scripts/build_ablation_plan.py",
        "--config",
        "configs/ablation_qwen_vl.yaml",
        "--output-dir",
        "outputs/ablations",
    ],
    [
        "python",
        "scripts/find_qwen_assets.py",
        "--output",
        "outputs/qwen_assets.json",
    ],
    [
        "python",
        "scripts/aggregate_ablation_results.py",
        "--plan",
        "outputs/ablations/ablation_plan.json",
        "--output-md",
        "outputs/ablations/ablation_results.md",
        "--output-csv",
        "outputs/ablations/ablation_results.csv",
    ],
    [
        "python",
        "scripts/build_ablation_insights.py",
        "--input-csv",
        "outputs/ablations/ablation_results.csv",
        "--output",
        "outputs/ablations/ablation_insights.md",
    ],
    [
        "python",
        "scripts/build_benchmark_card.py",
        "--predictions",
        "outputs/predictions_synthetic_change_mock.jsonl",
        "--output-md",
        "outputs/synthetic_change_benchmark_card.md",
        "--output-json",
        "outputs/synthetic_change_benchmark_card.json",
    ],
    [
        "python",
        "scripts/build_benchmark_evidence_report.py",
        "--dataset-audit",
        "outputs/synthetic_change_dataset_audit.md",
        "--readiness",
        "outputs/synthetic_change_readiness.md",
        "--mock-predictions",
        "outputs/predictions_synthetic_change_mock.jsonl",
        "--qwen-predictions",
        "outputs/qwen_benchmark/qwen_base_eval24_predictions.jsonl",
        "--qwen-adapter-predictions",
        "outputs/ablations/targeted_failure_mix/predictions.jsonl",
        "--qwen-adapter-label",
        "Qwen Targeted Failure-Mix QLoRA",
        "--qwen-eval-comparison",
        "outputs/ablations/targeted_failure_mix/baseline_vs_targeted_failure_mix_eval24.md",
        "--qwen-assets",
        "outputs/qwen_assets_wsl.json",
        "--ablation-results",
        "outputs/ablations/ablation_results.md",
        "--output",
        "outputs/benchmark_evidence_report.md",
    ],
]


def _format_command(command: Sequence[str]) -> str:
    return " ".join(command)


def _run_step(index: int, command: Sequence[str], *, verbose: bool) -> None:
    label = _format_command(command)
    print(f"[{index:02d}/{len(COMMANDS):02d}] {label}")
    result = subprocess.run(
        command,
        check=False,
        text=True,
        capture_output=not verbose,
    )
    if result.returncode == 0:
        print(f"  ok: {label}")
        return

    print(f"  failed: {label}")
    if not verbose:
        if result.stdout:
            print("\n--- stdout ---")
            print(result.stdout.rstrip())
        if result.stderr:
            print("\n--- stderr ---")
            print(result.stderr.rstrip())
    raise subprocess.CalledProcessError(result.returncode, command)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the offline benchmark quality gate with concise logs.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="stream full output from every quality-gate step",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for index, command in enumerate(COMMANDS, start=1):
        _run_step(index, command, verbose=args.verbose)
    print("\nOffline quality gate complete.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
