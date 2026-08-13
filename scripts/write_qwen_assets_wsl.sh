#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

"$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path

model = Path("/home/gyt/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct")
adapter = Path("/mnt/f/ai_algorithm_portfolio/embodied_vla_simulator/outputs/qwen2_5_vl_3b_qlora/v2-20260606-145717/checkpoint-1")
report = {
    "current_process_model": {
        "resolved_model": str(model),
        "is_local": model.exists(),
        "source": "WSL ModelScope cache",
    },
    "wsl_model": {
        "available": (model / "config.json").exists() and (model / "model.safetensors.index.json").exists(),
        "path": str(model),
        "has_config": (model / "config.json").exists(),
        "has_index": (model / "model.safetensors.index.json").exists(),
    },
    "docker_compose_model_mount": {
        "container_model_path": "/models/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct",
        "host_modelscope_cache": "/home/gyt/.cache/modelscope",
        "note": "Run Docker Compose from WSL with MODELSCOPE_CACHE_DIR=/home/gyt/.cache/modelscope.",
    },
    "adapters": [
        {
            "path": "/workspace/embodied_vla_simulator/outputs/qwen2_5_vl_3b_qlora/v2-20260606-145717/checkpoint-1",
            "host_path": str(adapter),
            "has_adapter_model": (adapter / "adapter_model.safetensors").exists(),
            "adapter_model_bytes": (adapter / "adapter_model.safetensors").stat().st_size if (adapter / "adapter_model.safetensors").exists() else 0,
        }
    ],
}
output = Path("outputs/qwen_assets_wsl.json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Wrote {output}")
PY
