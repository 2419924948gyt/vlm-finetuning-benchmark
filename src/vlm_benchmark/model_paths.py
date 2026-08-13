from __future__ import annotations

import os
from pathlib import Path


HF_QWEN_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MODELSCOPE_QWEN_DIR = "hub/models/Qwen/Qwen2___5-VL-3B-Instruct"


def candidate_model_paths() -> list[Path]:
    roots = []
    for env_name in ("QWEN_MODEL_PATH", "MODELSCOPE_CACHE_DIR", "MODELSCOPE_CACHE"):
        value = os.environ.get(env_name)
        if value:
            roots.append(Path(value).expanduser())
    roots.extend(
        [
            Path("/root/.cache/modelscope"),
            Path.home() / ".cache" / "modelscope",
            Path("/models/modelscope"),
        ]
    )

    candidates: list[Path] = []
    for root in roots:
        if root.name == "Qwen2___5-VL-3B-Instruct":
            candidates.append(root)
        candidates.append(root / MODELSCOPE_QWEN_DIR)
    return candidates


def resolve_default_model() -> str:
    explicit = os.environ.get("QWEN_MODEL_PATH")
    if explicit and Path(explicit).expanduser().exists():
        return str(Path(explicit).expanduser())
    for candidate in candidate_model_paths():
        if _looks_like_model_dir(candidate):
            return str(candidate)
    return HF_QWEN_ID


def model_source_status() -> dict[str, str | bool]:
    resolved = resolve_default_model()
    is_local = Path(resolved).expanduser().exists()
    return {
        "resolved_model": resolved,
        "is_local": is_local,
        "source": "local ModelScope/Qwen path" if is_local else "Hugging Face model id fallback",
    }


def _looks_like_model_dir(path: Path) -> bool:
    expanded = path.expanduser()
    try:
        if not expanded.exists() or not expanded.is_dir():
            return False
    except OSError:
        return False
    return any((expanded / name).exists() for name in ("config.json", "model.safetensors.index.json"))
