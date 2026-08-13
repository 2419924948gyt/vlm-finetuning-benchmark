#!/usr/bin/env bash
set -euo pipefail

export MODELSCOPE_CACHE_DIR="${MODELSCOPE_CACHE_DIR:-/home/gyt/.cache/modelscope}"
export HF_CACHE_DIR="${HF_CACHE_DIR:-$PWD/.cache/huggingface}"

INPUT="${INPUT:-outputs/dataset/synthetic_change_eval_24.jsonl}"
ADAPTER_PATH="${ADAPTER_PATH:-/workspace/embodied_vla_simulator/outputs/qwen2_5_vl_3b_qlora/v2-20260606-145717/checkpoint-1}"

bash scripts/wsl_docker_qwen_preflight.sh

docker compose -f docker-compose.gpu.yml run --rm vlm-benchmark-shell \
  python scripts/run_qwen_benchmark_eval.py \
    --run-id qwen_base_eval24 \
    --input "$INPUT" \
    --load-in-4bit

docker compose -f docker-compose.gpu.yml run --rm vlm-benchmark-shell \
  python scripts/run_qwen_benchmark_eval.py \
    --run-id qwen_adapter_existing_eval24 \
    --input "$INPUT" \
    --adapter-path "$ADAPTER_PATH" \
    --load-in-4bit

python compare_runs.py \
  --base outputs/qwen_benchmark/qwen_base_eval24_predictions.jsonl \
  --adapted outputs/qwen_benchmark/qwen_adapter_existing_eval24_predictions.jsonl \
  --output outputs/qwen_benchmark/qwen_base_vs_existing_adapter_eval24.md

python scripts/build_benchmark_evidence_report.py \
  --dataset-audit outputs/synthetic_change_dataset_audit.md \
  --readiness outputs/synthetic_change_readiness.md \
  --mock-predictions outputs/predictions_synthetic_change_mock.jsonl \
  --qwen-predictions outputs/qwen_benchmark/qwen_base_eval24_predictions.jsonl \
  --qwen-adapter-predictions outputs/qwen_benchmark/qwen_adapter_existing_eval24_predictions.jsonl \
  --qwen-assets outputs/qwen_assets_wsl.json \
  --ablation-results outputs/ablations/ablation_results.md \
  --output outputs/benchmark_evidence_report.md
