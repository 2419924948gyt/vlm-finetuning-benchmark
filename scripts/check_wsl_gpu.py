from __future__ import annotations

import json
import platform
import shutil
import subprocess


def main() -> None:
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "nvidia_smi": _nvidia_smi(),
        "torch": _torch_status(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def _nvidia_smi() -> dict[str, str | bool]:
    if shutil.which("nvidia-smi") is None:
        return {"available": False, "message": "nvidia-smi not found"}
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        return {"available": False, "message": exc.stderr.strip() or str(exc)}
    return {"available": True, "gpu": result.stdout.strip()}


def _torch_status() -> dict[str, str | bool]:
    try:
        import torch
    except ImportError:
        return {"installed": False, "message": "Install CUDA PyTorch before real VLM inference."}
    cuda_available = torch.cuda.is_available()
    return {
        "installed": True,
        "version": torch.__version__,
        "cuda_available": cuda_available,
        "device": torch.cuda.get_device_name(0) if cuda_available else "",
    }


if __name__ == "__main__":
    main()
