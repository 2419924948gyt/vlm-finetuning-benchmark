#!/usr/bin/env bash
set -euo pipefail

export MODELSCOPE_CACHE_DIR="${MODELSCOPE_CACHE_DIR:-/home/gyt/.cache/modelscope}"
export HF_CACHE_DIR="${HF_CACHE_DIR:-$PWD/.cache/huggingface}"

docker compose -f docker-compose.gpu.yml run --rm vlm-benchmark-shell \
  python scripts/check_wsl_gpu.py --require-cuda

docker compose -f docker-compose.gpu.yml run --rm vlm-benchmark-shell \
  python - <<'PY'
from pathlib import Path

model = Path("/models/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct")
required = ["config.json", "model.safetensors.index.json"]
missing = [name for name in required if not (model / name).exists()]
if missing:
    raise SystemExit(f"Qwen model is not visible in Docker: missing {missing} under {model}")
print(f"Qwen model visible in Docker: {model}")
PY

bash scripts/write_qwen_assets_wsl.sh

docker compose -f docker-compose.gpu.yml run --rm vlm-benchmark-shell \
  python scripts/run_quality_gate.py
