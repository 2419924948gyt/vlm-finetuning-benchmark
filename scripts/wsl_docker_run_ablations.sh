#!/usr/bin/env bash
set -euo pipefail

export MODELSCOPE_CACHE_DIR="${MODELSCOPE_CACHE_DIR:-/home/gyt/.cache/modelscope}"
export HF_CACHE_DIR="${HF_CACHE_DIR:-$PWD/.cache/huggingface}"

RUN_ID="${RUN_ID:-}"

bash scripts/wsl_docker_qwen_preflight.sh

docker compose -f docker-compose.gpu.yml run --rm vlm-benchmark-shell \
  python scripts/build_ablation_plan.py \
    --config configs/ablation_qwen_vl.yaml \
    --output-dir outputs/ablations

if [[ -n "$RUN_ID" ]]; then
  docker compose -f docker-compose.gpu.yml run --rm vlm-benchmark-shell \
    python scripts/run_ablation_training.py \
      --plan outputs/ablations/ablation_plan.json \
      --run-id "$RUN_ID"
else
  docker compose -f docker-compose.gpu.yml run --rm vlm-benchmark-shell \
    bash outputs/ablations/run_ablations.sh
fi
