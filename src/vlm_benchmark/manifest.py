from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def build_manifest(
    run_id: str,
    command: list[str],
    inputs: list[str],
    outputs: list[str],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info(),
        "system": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "command": command,
        "inputs": [_file_record(path) for path in inputs],
        "outputs": [_file_record(path) for path in outputs],
        "metadata": metadata or {},
    }


def write_manifest(
    path: str | Path,
    run_id: str,
    command: list[str],
    inputs: list[str],
    outputs: list[str],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = build_manifest(run_id, command, inputs, outputs, metadata)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def git_info() -> dict[str, str]:
    return {
        "commit": _git(["rev-parse", "HEAD"]),
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": _git(["status", "--short"]),
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        return {"path": str(file_path), "exists": False}
    return {
        "path": str(file_path),
        "exists": True,
        "bytes": file_path.stat().st_size,
        "sha256": sha256_file(file_path) if file_path.is_file() else "",
    }


def _git(args: list[str]) -> str:
    try:
        result = subprocess.run(["git", *args], check=True, capture_output=True, text=True)
    except Exception:
        return ""
    return result.stdout.strip()
