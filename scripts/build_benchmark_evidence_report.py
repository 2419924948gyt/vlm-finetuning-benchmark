from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from collections.abc import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.analysis import summarize_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a concise evidence report for the VLM benchmark project.")
    parser.add_argument("--dataset-audit", default="outputs/synthetic_change_dataset_audit.md")
    parser.add_argument("--readiness", default="outputs/synthetic_change_readiness.md")
    parser.add_argument("--mock-predictions", default="outputs/predictions_synthetic_change_mock.jsonl")
    parser.add_argument("--qwen-predictions", default="outputs/qwen_benchmark/qwen_base_eval24_predictions.jsonl")
    parser.add_argument("--qwen-adapter-predictions", default="outputs/qwen_benchmark/qwen_adapter_existing_eval24_predictions.jsonl")
    parser.add_argument("--qwen-adapter-label", default="Qwen Adapter")
    parser.add_argument("--qwen-eval-comparison", default="outputs/qwen_benchmark/qwen_base_vs_existing_adapter_eval24.md")
    parser.add_argument("--qwen-base-smoke", default="outputs/qwen_benchmark/qwen_base_sample_smoke_predictions.jsonl")
    parser.add_argument("--qwen-adapter-smoke", default="outputs/qwen_benchmark/qwen_adapter_existing_sample_smoke_predictions.jsonl")
    parser.add_argument("--qwen-smoke-comparison", default="outputs/qwen_benchmark/qwen_base_vs_existing_adapter_sample_smoke.md")
    parser.add_argument("--qwen-assets", default="")
    parser.add_argument("--ablation-results", default="outputs/ablations/ablation_results.md")
    parser.add_argument("--ablation-insights", default="outputs/ablations/ablation_insights.md")
    parser.add_argument(
        "--validation-comparison",
        action="append",
        default=None,
        help="Held-out validation comparison report. Can be passed multiple times.",
    )
    parser.add_argument("--benchmark-card", default="outputs/synthetic_change_benchmark_card.md")
    parser.add_argument("--output", default="outputs/benchmark_evidence_report.md")
    args = parser.parse_args()

    report = build_report(
        dataset_audit=args.dataset_audit,
        readiness=args.readiness,
        mock_predictions=args.mock_predictions,
        qwen_predictions=args.qwen_predictions,
        qwen_adapter_predictions=args.qwen_adapter_predictions,
        qwen_adapter_label=args.qwen_adapter_label,
        qwen_eval_comparison=args.qwen_eval_comparison,
        qwen_base_smoke=args.qwen_base_smoke,
        qwen_adapter_smoke=args.qwen_adapter_smoke,
        qwen_smoke_comparison=args.qwen_smoke_comparison,
        qwen_assets=args.qwen_assets or _default_qwen_assets(),
        ablation_results=args.ablation_results,
        ablation_insights=args.ablation_insights,
        validation_comparison=args.validation_comparison,
        benchmark_card=args.benchmark_card,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report)


def build_report(
    dataset_audit: str | Path,
    readiness: str | Path,
    mock_predictions: str | Path,
    qwen_predictions: str | Path,
    qwen_adapter_predictions: str | Path,
    qwen_eval_comparison: str | Path,
    qwen_base_smoke: str | Path,
    qwen_adapter_smoke: str | Path,
    qwen_smoke_comparison: str | Path,
    qwen_assets: str | Path,
    ablation_results: str | Path,
    ablation_insights: str | Path = "outputs/ablations/ablation_insights.md",
    validation_comparison: str | Path | Sequence[str | Path] | None = None,
    qwen_adapter_label: str = "Qwen Adapter",
    benchmark_card: str | Path = "outputs/synthetic_change_benchmark_card.md",
) -> str:
    mock_summary = summarize_predictions(mock_predictions) if Path(mock_predictions).exists() else None
    qwen_summary = summarize_predictions(qwen_predictions) if Path(qwen_predictions).exists() else None
    qwen_adapter_summary = summarize_predictions(qwen_adapter_predictions) if Path(qwen_adapter_predictions).exists() else None
    qwen_base_smoke_summary = summarize_predictions(qwen_base_smoke) if Path(qwen_base_smoke).exists() else None
    qwen_adapter_smoke_summary = summarize_predictions(qwen_adapter_smoke) if Path(qwen_adapter_smoke).exists() else None
    lines = [
        "# VLM Benchmark Evidence Report",
        "",
        "## Scope",
        "",
        "- Controlled synthetic benchmark results are valid for pipeline and diagnostic validation.",
        "- They are not evidence of real-world remote-sensing model quality until replaced or supplemented by real annotated imagery.",
        "- Real Qwen/base/adapter metrics should be added as prediction files and aggregated through the same report path.",
        "",
        "## Dataset Readiness",
        "",
        _read_or_missing(readiness),
        "",
        "## Dataset Audit",
        "",
        _first_lines(dataset_audit, max_lines=40),
        "",
        "## Mock Baseline",
        "",
    ]
    lines.extend(_baseline_lines(mock_summary, mock_predictions, "mock"))
    lines.extend(["", "## Benchmark Card", "", _first_lines(benchmark_card, max_lines=80)])
    lines.extend(["", "## Qwen Assets", ""])
    lines.extend(_asset_lines(qwen_assets))
    lines.extend(["", "## Qwen Base Baseline", ""])
    lines.extend(_baseline_lines(qwen_summary, qwen_predictions, "qwen_base"))
    lines.extend(["", f"## {qwen_adapter_label}", ""])
    lines.extend(_baseline_lines(qwen_adapter_summary, qwen_adapter_predictions, qwen_adapter_label.lower().replace(" ", "_")))
    lines.extend(["", "## Qwen Eval24 Base vs Adapter", ""])
    if Path(qwen_eval_comparison).exists():
        lines.append("- Scope: 24 balanced synthetic samples; preliminary signal, not full benchmark evidence.")
        lines.extend(["", _first_lines(qwen_eval_comparison, max_lines=80)])
    else:
        lines.append(f"- missing eval24 comparison: {qwen_eval_comparison}")
    lines.extend(["", "## Real Qwen Smoke Test", ""])
    lines.append("- Scope: 2-sample execution proof only; not a benchmark-quality model result.")
    lines.extend(["", "### Qwen Base Smoke"])
    lines.extend(_baseline_lines(qwen_base_smoke_summary, qwen_base_smoke, "qwen_base_sample_smoke"))
    lines.extend(["", "### Qwen Existing Adapter Smoke"])
    lines.extend(_baseline_lines(qwen_adapter_smoke_summary, qwen_adapter_smoke, "qwen_adapter_existing_sample_smoke"))
    if Path(qwen_smoke_comparison).exists():
        lines.extend(["", "### Smoke Base vs Adapter", "", _first_lines(qwen_smoke_comparison, max_lines=60)])
    else:
        lines.extend(["", "### Smoke Base vs Adapter", "", f"- missing smoke comparison: {qwen_smoke_comparison}"])
    lines.extend(
        [
            "",
            "## Real Evaluation Commands",
            "",
            "- WSL/Docker preflight: `bash scripts/wsl_docker_qwen_preflight.sh`",
            "- WSL/Docker base + existing-adapter evaluation: `bash scripts/wsl_docker_run_qwen_eval.sh`",
            "- WSL/Docker fresh-ablation training: `RUN_ID=baseline_rank8_lr1e-4 bash scripts/wsl_docker_run_ablations.sh`",
            "- WSL/Docker fresh-ablation evaluation: `RUN_ID=baseline_rank8_lr1e-4 bash scripts/wsl_docker_eval_ablation.sh`",
        ]
    )
    lines.extend(["", "## Ablation Status", "", _read_or_missing(ablation_results)])
    lines.extend(["", "## Ablation Insights", "", _read_or_missing(ablation_insights), ""])
    validation_paths = _validation_paths(validation_comparison)
    existing_validation = [path for path in validation_paths if Path(path).exists()]
    if existing_validation:
        lines.extend(
            [
                "",
                "## Validation Stress Check",
                "",
                "- Scope: 72 held-out grouped validation samples; used to check whether the 24-sample ablation conclusions persist.",
            ]
        )
        for comparison_path in existing_validation:
            lines.extend(["", f"### {Path(comparison_path).stem}", "", _first_lines(comparison_path, max_lines=70), ""])
    return "\n".join(lines)


def _baseline_lines(summary: dict | None, path: str | Path, label: str) -> list[str]:
    if not summary:
        return [f"- missing {label} predictions: {path}"]
    overall = summary["overall"]
    return [
        f"- Prediction file: {path}",
        f"- Samples: {overall['n']}",
        f"- Semantic score: {overall['semantic_score']:.4f}",
        f"- Polarity accuracy: {overall['polarity_accuracy']:.4f}",
        f"- Change-type accuracy: {overall['change_type_accuracy']:.4f}",
        f"- Unsupported visual-term rate: {overall['unsupported_visual_term_rate']:.4f}",
        f"- Error rate: {overall['error_rate']:.4f}",
        f"- Error taxonomy: {json.dumps(summary['error_taxonomy'], ensure_ascii=False)}",
    ]


def _asset_lines(path: str | Path) -> list[str]:
    file_path = Path(path)
    if not file_path.exists():
        return [f"- missing qwen asset report: {file_path}"]
    assets = json.loads(file_path.read_text(encoding="utf-8"))
    lines = [f"- Asset report: {file_path}"]
    current = assets.get("current_process_model", {})
    lines.append(f"- Current process model: {current.get('resolved_model', 'unknown')} ({current.get('source', 'unknown')})")
    wsl = assets.get("wsl_model", {})
    if wsl.get("available"):
        lines.append(f"- WSL ModelScope Qwen: available at {wsl.get('path')}")
    else:
        lines.append(f"- WSL ModelScope Qwen: {wsl.get('status', 'unavailable')} at {wsl.get('expected_path', 'unknown')}")
    adapters = assets.get("adapters", [])
    if not adapters:
        lines.append("- LoRA adapters: none found")
    else:
        lines.append(f"- LoRA adapters found: {len(adapters)}")
        for adapter in adapters[:3]:
            lines.append(
                f"  - {adapter['path']} "
                f"(adapter_model={'yes' if adapter.get('has_adapter_model') else 'no'}, "
                f"bytes={adapter.get('adapter_model_bytes', 0)})"
            )
    return lines


def _default_qwen_assets() -> str:
    if Path("outputs/qwen_assets_wsl.json").exists():
        return "outputs/qwen_assets_wsl.json"
    return "outputs/qwen_assets.json"


def _validation_paths(validation_comparison: str | Path | Sequence[str | Path] | None) -> list[str | Path]:
    if validation_comparison is None:
        return [
            "outputs/ablations/positive_only/baseline_vs_positive_only_val72.md",
            "outputs/ablations/targeted_failure_mix/baseline_vs_targeted_failure_mix_val72.md",
        ]
    if isinstance(validation_comparison, (str, Path)):
        return [validation_comparison]
    return list(validation_comparison)


def _read_or_missing(path: str | Path) -> str:
    file_path = Path(path)
    if not file_path.exists():
        return f"- missing: {file_path}"
    return file_path.read_text(encoding="utf-8").strip()


def _first_lines(path: str | Path, max_lines: int) -> str:
    file_path = Path(path)
    if not file_path.exists():
        return f"- missing: {file_path}"
    lines = file_path.read_text(encoding="utf-8").splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    return "\n".join(lines[:max_lines] + [f"- ... {len(lines) - max_lines} more lines omitted"])


if __name__ == "__main__":
    main()
