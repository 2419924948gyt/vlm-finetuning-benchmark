from __future__ import annotations

import argparse

from src.vlm_benchmark.dataset import load_samples, save_jsonl
from src.vlm_benchmark.inference import MockVLM, TransformersQwenVL
from src.vlm_benchmark.model_paths import resolve_default_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VLM inference on JSONL samples.")
    parser.add_argument("--input", default="data/sample.jsonl")
    parser.add_argument("--output", default="outputs/predictions_mock.jsonl")
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--backend", choices=["mock", "transformers"], default="mock")
    parser.add_argument("--model", default=resolve_default_model())
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--allow-download", action="store_true", help="Allow Transformers to download the model if it is not cached locally.")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first N samples when greater than zero")
    args = parser.parse_args()

    samples = load_samples(args.input)
    if args.limit > 0:
        samples = samples[: args.limit]
    if args.backend == "mock":
        runner = MockVLM()
    else:
        runner = TransformersQwenVL(
            model_name_or_path=args.model,
            adapter_path=args.adapter_path,
            device_map=args.device_map,
            load_in_4bit=args.load_in_4bit,
            max_new_tokens=args.max_new_tokens,
            local_files_only=not args.allow_download,
        )
    predictions = runner.predict(samples, image_root=args.image_root)
    save_jsonl([prediction.to_dict() for prediction in predictions], args.output)
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
