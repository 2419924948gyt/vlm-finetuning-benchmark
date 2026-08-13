from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.manifest import write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a reproducibility manifest for a VLM experiment run.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--input", action="append", default=[])
    parser.add_argument("--artifact", action="append", default=[])
    parser.add_argument("--metadata-json", default="{}")
    parser.add_argument("--metadata-file", default="")
    args = parser.parse_args()

    metadata_text = Path(args.metadata_file).read_text(encoding="utf-8") if args.metadata_file else args.metadata_json
    manifest = write_manifest(
        args.output,
        run_id=args.run_id,
        command=shlex.split(args.command),
        inputs=args.input,
        outputs=args.artifact,
        metadata=json.loads(metadata_text),
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
