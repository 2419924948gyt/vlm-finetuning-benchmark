from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vlm_benchmark.analysis import summarize_predictions, summary_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize VLM predictions by dataset metadata slices.")
    parser.add_argument("--predictions", default="outputs/predictions_mock.jsonl")
    parser.add_argument("--output-md", default="outputs/prediction_summary.md")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    summary = summarize_predictions(args.predictions)
    output_md = Path(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(summary_markdown(summary), encoding="utf-8")
    if args.output_json:
        output_json = Path(args.output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary_markdown(summary))


if __name__ == "__main__":
    main()
