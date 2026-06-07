from __future__ import annotations

import argparse
import json

from src.vlm_benchmark import evaluate_answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a VLM answer.")
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--reference", required=True)
    args = parser.parse_args()

    result = evaluate_answer(args.prediction, args.reference)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

