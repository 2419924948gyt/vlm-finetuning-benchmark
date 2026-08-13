from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.curation import audit_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit VLM dataset distributions and leakage guards.")
    parser.add_argument("--input", default="data/sample.jsonl")
    parser.add_argument("--output", default="outputs/dataset_audit.md")
    args = parser.parse_args()

    report = audit_markdown(args.input)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
