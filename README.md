# VLM Fine-tuning Benchmark

A lightweight benchmark and demo project for vision-language model (VLM)
fine-tuning workflows. The project covers multimodal VQA data preparation,
Qwen-VL/LLaVA instruction-format conversion, Qwen2.5-VL inference, LoRA/QLoRA
training, evaluation, and before/after comparison reports.

The repository is designed to run in two modes:

- **Offline demo mode**: uses a deterministic mock backend and runs on CPU.
- **Real VLM mode**: loads a local Qwen2.5-VL model with CUDA and evaluates a
  LoRA/QLoRA adapter.

## Preview

The Gradio UI supports built-in examples, image-question answering, per-sample
metrics, and before/after comparison reports.

![Web UI](docs/assets/web-ui.png)

Current-answer metrics:

![Current answer metrics](docs/assets/current-answer-metrics.png)

Base-vs-adapter comparison report:

![Before-after comparison report](docs/assets/comparison-report.png)

## Features

- JSONL schema for image-question-answer samples.
- Dataset validation and reproducible train/validation split.
- Conversion to Qwen-VL `messages` format and LLaVA `conversations` format.
- Gradio UI with two built-in image-question examples.
- Optional Transformers backend for Qwen2.5-VL inference.
- Local ModelScope Qwen cache auto-detection to avoid repeated downloads.
- LoRA/QLoRA training workflow with ms-swift or generated LLaMA-Factory command.
- Evaluation metrics: exact match, token overlap, character F1, BLEU-1,
  BLEU-4, and ROUGE-L.
- Markdown reports for base-model evaluation and base-vs-adapter comparison.

## Project Structure

```text
.
|-- app.py                              # Gradio UI
|-- infer_vlm.py                        # Mock/Transformers inference CLI
|-- prepare_dataset.py                  # Validate, split, and convert data
|-- evaluate_file.py                    # Prediction evaluation report
|-- compare_runs.py                     # Base vs adapter comparison
|-- train_lora.py                       # LLaMA-Factory launch-file generator
|-- configs/
|   `-- lora_qwen_vl.yaml               # LoRA configuration
|-- data/
|   |-- sample.jsonl                    # Built-in VQA samples
|   |-- predictions_base_sample.jsonl   # Lightweight example predictions
|   `-- predictions_lora_sample.jsonl
|-- images/
|   |-- sample_001.png
|   `-- sample_002.png
|-- scripts/
|   |-- generate_sample_assets.py
|   |-- make_swift_vqa_sft_dataset.py
|   |-- run_real_qwen_eval.py
|   |-- swift_sft_qwen_compat.py
|   `-- train_lora_llamafactory.py
|-- src/vlm_benchmark/
|   |-- converters.py
|   |-- dataset.py
|   |-- experiment.py
|   |-- inference.py
|   |-- metrics.py
|   `-- model_paths.py
|-- tests/
`-- outputs/                            # Lightweight reports; large checkpoints ignored
```

## Installation

### CPU / offline demo

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### GPU / real Qwen inference

Use a CUDA-enabled environment with PyTorch, Transformers, PEFT,
bitsandbytes, qwen-vl-utils, and ms-swift.

```bash
pip install -r requirements.txt -r requirements-training.txt
pip install ms-swift
```

Recommended tested combination:

```text
torch 2.4.x
transformers 4.51.3
Qwen2.5-VL-3B-Instruct
```

## Quick Start

Run the full offline pipeline:

```bash
python run_demo.py
```

Start the web UI:

```bash
python app.py
```

Open:

```text
http://127.0.0.1:7862
```

In the UI:

1. Click `Example 1` or `Example 2`.
2. Keep `Backend` as `mock` for a fast CPU demo.
3. Click `Run Inference`.
4. Inspect the generated answer, metrics, and reports.

## Dataset Format

Input samples use JSONL:

```json
{"image":"images/sample_001.png","question":"What changed in the highlighted region?","answer":"A new building-like structure appears in the post-event image.","category":"remote_sensing_change"}
```

Required fields:

- `image`: image path
- `question`: user question
- `answer`: reference answer
- `category`: task/category label

Prepare Qwen-format data:

```bash
python prepare_dataset.py \
  --input data/sample.jsonl \
  --format qwen \
  --output-dir outputs/dataset
```

Prepare ms-swift SFT data:

```bash
python scripts/make_swift_vqa_sft_dataset.py \
  --input data/sample.jsonl \
  --output data/qwen_vqa_sft.jsonl
```

## Evaluation

Evaluate a prediction file:

```bash
python evaluate_file.py \
  --predictions data/predictions_sample.jsonl \
  --output outputs/eval_report.md
```

Compare base and adapted predictions:

```bash
python compare_runs.py \
  --base data/predictions_base_sample.jsonl \
  --adapted data/predictions_lora_sample.jsonl \
  --output outputs/comparison_report.md
```

## Real Qwen2.5-VL Inference

The project can reuse a local ModelScope cache. If the model exists locally,
pass the local path instead of a remote model id:

```bash
python scripts/run_real_qwen_eval.py \
  --model ~/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct \
  --load-in-4bit
```

Generated files:

```text
outputs/predictions_qwen_base.jsonl
outputs/eval_qwen_base.md
```

By default, `infer_vlm.py` uses local files only. Add `--allow-download` only
when you explicitly want Transformers to download missing model files.

## QLoRA Smoke Training

Create SFT data first:

```bash
python scripts/make_swift_vqa_sft_dataset.py \
  --input data/sample.jsonl \
  --output data/qwen_vqa_sft.jsonl
```

Run a small QLoRA smoke test:

```bash
python scripts/swift_sft_qwen_compat.py \
  --model ~/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct \
  --dataset data/qwen_vqa_sft.jsonl \
  --train_type lora \
  --quant_method bnb \
  --quant_bits 4 \
  --torch_dtype bfloat16 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --max_length 1024 \
  --output_dir outputs/qwen2_5_vl_3b_qlora
```

Find the adapter checkpoint:

```bash
find outputs/qwen2_5_vl_3b_qlora -type d -name "checkpoint-*"
```

Evaluate the adapter:

```bash
python scripts/run_real_qwen_eval.py \
  --model ~/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct \
  --load-in-4bit \
  --adapter-path outputs/qwen2_5_vl_3b_qlora/<run-id>/checkpoint-1
```

Generated files:

```text
outputs/predictions_qwen_lora.jsonl
outputs/comparison_qwen_lora.md
```

## Docker Workflow

Create a reusable GPU container from an existing CUDA PyTorch image:

```bash
docker run --gpus all --ipc=host --network=host -it \
  --name vlm_qwen_env \
  -v "$PWD":/workspace/vlm_finetune_benchmark \
  -v "$HOME/.cache/modelscope":/root/.cache/modelscope \
  -v "$HOME/.cache/huggingface":/root/.cache/huggingface \
  pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel \
  bash
```

Inside the container:

```bash
cd /workspace/vlm_finetune_benchmark
pip install -r requirements.txt -r requirements-training.txt
pip install ms-swift
```

For later sessions:

```bash
docker start -ai vlm_qwen_env
```

The repository also includes `docker-compose.gpu.yml` for users who prefer a
Compose-based GPU service.

## Reports Included

Lightweight reports are kept under `outputs/`:

- `outputs/eval_mock.md`
- `outputs/comparison_report.md`
- `outputs/eval_qwen_base.md`
- `outputs/comparison_qwen_lora.md`
- `outputs/qwen_real_run_summary.md`

Large checkpoints, raw training logs, and model weights are ignored by
`.gitignore` and should not be committed.

## Security and Privacy

- No API keys are required for the offline demo.
- Do not commit `.env`, local model caches, or private checkpoints.
- Local paths in examples use generic placeholders.
- Model weights should be obtained according to the license terms of the
  upstream model provider.

## Limitations

- The built-in dataset is intentionally tiny and is only suitable for workflow
  validation.
- The included QLoRA command is a smoke test, not a quality-focused training
  run.
- Meaningful model improvement requires a larger and more diverse dataset.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for
details.
