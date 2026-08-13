from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.model_paths import model_source_status


KNOWN_ADAPTER_ROOTS = [
    Path("outputs"),
    Path("../embodied_vla_simulator/outputs/qwen2_5_vl_3b_qlora"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Locate local Qwen-VL base weights and LoRA adapters.")
    parser.add_argument("--output", default="", help="optional JSON report path")
    args = parser.parse_args()

    report = find_assets()
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")


def find_assets() -> dict[str, Any]:
    return {
        "current_process_model": model_source_status(),
        "wsl_model": _wsl_model_status(),
        "docker_compose_model_mount": {
            "container_model_path": "/models/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct",
            "host_modelscope_cache": os.environ.get("MODELSCOPE_CACHE_DIR", "./.cache/modelscope"),
            "note": "Docker Compose sees the host path mounted to /models/modelscope, not WSL home unless that path is mounted explicitly.",
        },
        "adapters": _find_adapters(),
    }


def _wsl_model_status() -> dict[str, Any]:
    expected_path = "/home/gyt/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct"
    command = [
        "wsl",
        "-e",
        "bash",
        "-lc",
        "python3 - <<'PY'\n"
        "from pathlib import Path\n"
        f"p=Path('{expected_path}')\n"
        "print(str(p))\n"
        "print(p.exists())\n"
        "print((p/'config.json').exists())\n"
        "print((p/'model.safetensors.index.json').exists())\n"
        "PY",
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        message = str(exc)
        if isinstance(exc, subprocess.CalledProcessError):
            message = (exc.stderr or exc.stdout or str(exc)).strip()
        return {
            "available": False,
            "status": "access_denied_or_unavailable",
            "expected_path": expected_path,
            "verify_command": (
                "wsl -e bash -lc \"ls -lah "
                "/home/gyt/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct | head\""
            ),
            "message": message,
        }
    lines = result.stdout.splitlines()
    if len(lines) < 4:
        return {"available": False, "message": result.stdout.strip()}
    return {
        "path": lines[0],
        "exists": lines[1] == "True",
        "has_config": lines[2] == "True",
        "has_index": lines[3] == "True",
        "available": lines[1:4] == ["True", "True", "True"],
    }


def _find_adapters() -> list[dict[str, Any]]:
    adapters = []
    for root in KNOWN_ADAPTER_ROOTS:
        expanded = (ROOT / root).resolve()
        if not expanded.exists():
            continue
        for config in expanded.rglob("adapter_config.json"):
            adapter_dir = config.parent
            model_file = adapter_dir / "adapter_model.safetensors"
            adapters.append(
                {
                    "path": str(adapter_dir),
                    "has_adapter_model": model_file.exists(),
                    "adapter_model_bytes": model_file.stat().st_size if model_file.exists() else 0,
                }
            )
    return adapters


if __name__ == "__main__":
    main()
