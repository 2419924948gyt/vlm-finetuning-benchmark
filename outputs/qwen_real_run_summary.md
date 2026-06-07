# Real Qwen Run Summary

Date: 2026-06-07

## Environment

- Container: CUDA-enabled PyTorch container
- GPU: NVIDIA GeForce RTX 3060, 12 GB
- Base model: `/root/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct`
- Model source: local ModelScope cache
- Quantization: 4-bit BitsAndBytes

## Base Inference

Command:

```bash
python scripts/run_real_qwen_eval.py \
  --model /root/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct \
  --load-in-4bit
```

Outputs:

- `outputs/predictions_qwen_base.jsonl`
- `outputs/eval_qwen_base.md`

Result:

- Samples: 2
- Exact match: 0.0000
- Token overlap: 0.4166
- Character F1: 0.3428
- BLEU-1: 0.0721
- BLEU-4: 0.0000
- ROUGE-L: 0.0818

## QLoRA Smoke Training

Dataset:

- `data/qwen_vqa_sft.jsonl`
- 2 VQA samples

Command:

```bash
swift sft \
  --model /root/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct \
  --dataset data/qwen_vqa_sft.jsonl \
  --tuner_type lora \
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

Output checkpoint:

- `outputs/qwen2_5_vl_3b_qlora/<run-id>/checkpoint-1`

Training result:

- Train steps: 1
- Train loss: 2.20586205
- Token accuracy: 0.58333333
- Peak logged memory: 4.13 GiB
- Runtime: about 4 seconds after model load

## LoRA Evaluation

Command:

```bash
python scripts/run_real_qwen_eval.py \
  --model /root/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct \
  --load-in-4bit \
  --adapter-path outputs/qwen2_5_vl_3b_qlora/<run-id>/checkpoint-1
```

Outputs:

- `outputs/predictions_qwen_lora.jsonl`
- `outputs/comparison_qwen_lora.md`

Result:

- The full base -> QLoRA training -> adapter inference -> before-after report loop succeeded.
- Metrics did not improve on this 2-sample, 1-step smoke run, which is expected for a tiny toy dataset.

## Interpretation

This run validates the engineering pipeline, not model quality. For a stronger portfolio result, expand the dataset to 100-300 examples, keep the same cache/Docker setup, then rerun QLoRA and compare before-after metrics again.
