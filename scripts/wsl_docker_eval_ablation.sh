#!/usr/bin/env bash
set -euo pipefail

export MODELSCOPE_CACHE_DIR="${MODELSCOPE_CACHE_DIR:-/home/gyt/.cache/modelscope}"
export HF_CACHE_DIR="${HF_CACHE_DIR:-$PWD/.cache/huggingface}"

RUN_ID="${RUN_ID:-baseline_rank8_lr1e-4}"
INPUT="${INPUT:-${EVAL_INPUT:-outputs/dataset/synthetic_change_eval_24.jsonl}}"
RUN_DIR="outputs/ablations/${RUN_ID}"
ADAPTER_DIR="${ADAPTER_DIR:-}"
PREDICTION_NAME="${PREDICTION_NAME:-predictions.jsonl}"
PREDICTION_STEM="${PREDICTION_NAME%.jsonl}"
PREDICTIONS="$RUN_DIR/$PREDICTION_NAME"
if [[ "$PREDICTION_NAME" == "predictions.jsonl" ]]; then
  REPORT="$RUN_DIR/eval_report.md"
  SUMMARY="$RUN_DIR/prediction_summary.md"
  MANIFEST="$RUN_DIR/manifest.json"
else
  REPORT="$RUN_DIR/${PREDICTION_STEM}_eval_report.md"
  SUMMARY="$RUN_DIR/${PREDICTION_STEM}_prediction_summary.md"
  MANIFEST="$RUN_DIR/${PREDICTION_STEM}_manifest.json"
fi

if [[ -z "$ADAPTER_DIR" ]]; then
  ADAPTER_FILE="$(find "$RUN_DIR" -type f -name adapter_model.safetensors | sort | tail -1)"
  if [[ -z "$ADAPTER_FILE" ]]; then
    echo "No adapter_model.safetensors found under $RUN_DIR" >&2
    exit 1
  fi
  ADAPTER_DIR="$(dirname "$ADAPTER_FILE")"
fi

CONTAINER_ADAPTER_DIR="/workspace/vlm_finetune_benchmark/${ADAPTER_DIR}"
echo "Evaluating $RUN_ID with adapter $CONTAINER_ADAPTER_DIR"

docker compose -f docker-compose.gpu.yml run --rm vlm-benchmark-shell bash -lc "
set -euo pipefail
python infer_vlm.py \
  --backend transformers \
  --model /models/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct \
  --adapter-path '$CONTAINER_ADAPTER_DIR' \
  --input '$INPUT' \
  --output '$PREDICTIONS' \
  --load-in-4bit \
  --max-new-tokens 96
python evaluate_file.py \
  --predictions '$PREDICTIONS' \
  --output '$REPORT'
python scripts/summarize_predictions.py \
  --predictions '$PREDICTIONS' \
  --output-md '$SUMMARY'
python scripts/write_experiment_manifest.py \
  --run-id '$RUN_ID' \
  --output '$MANIFEST' \
  --input '$INPUT' \
  --artifact '$PREDICTIONS' \
  --artifact '$REPORT' \
  --artifact '$SUMMARY' \
  --metadata-file <(printf '{\"adapter_path\":\"%s\",\"input\":\"%s\",\"load_in_4bit\":true}' '$CONTAINER_ADAPTER_DIR' '$INPUT') \
  --command 'python infer_vlm.py --backend transformers --adapter-path $CONTAINER_ADAPTER_DIR'
"

if [[ "$PREDICTION_NAME" == "predictions.jsonl" ]]; then
  "${PYTHON:-python3}" scripts/aggregate_ablation_results.py \
    --plan outputs/ablations/ablation_plan.json \
    --output-md outputs/ablations/ablation_results.md \
    --output-csv outputs/ablations/ablation_results.csv
fi
