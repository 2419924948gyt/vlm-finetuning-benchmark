# VLM Fine-tuning Benchmark 项目说明

## 项目简介

本项目是一个面向视觉语言模型微调流程的轻量级基准与演示工程。它覆盖图像问答数据构建、Qwen-VL/LLaVA 指令格式转换、Qwen2.5-VL 推理、LoRA/QLoRA 微调、评估指标计算和前后对比报告生成。

项目支持两种运行模式：

- `mock` 模式：不依赖 GPU，用于快速验证流程。
- `transformers` 模式：加载本地 Qwen2.5-VL 模型，在 CUDA 环境中执行真实推理和 adapter 评估。

## 功能模块

1. 数据处理  
   读取 JSONL 样本，校验 `image`、`question`、`answer`、`category` 字段，并生成训练集与验证集。

2. 格式转换  
   支持 Qwen-VL `messages` 格式和 LLaVA `conversations` 格式。

3. 推理  
   支持 mock backend 和 Transformers Qwen2.5-VL backend。

4. 微调  
   提供 QLoRA smoke training 流程，默认适配 Qwen2.5-VL-3B-Instruct。

5. 评估  
   计算 Exact Match、Token Overlap、Character F1、BLEU-1、BLEU-4 和 ROUGE-L。

6. 可视化  
   提供 Gradio 页面，可加载内置样例、运行推理、查看指标和报告。

## 技术流程

```text
JSONL image-question-answer samples
  -> validation and split
  -> Qwen-VL / LLaVA conversion
  -> base VLM inference
  -> QLoRA adapter training
  -> adapter inference
  -> before-after evaluation report
```

## 本地快速运行

```bash
pip install -r requirements.txt
python run_demo.py
python app.py
```

打开：

```text
http://127.0.0.1:7862
```

## 真实 Qwen 推理

```bash
python scripts/run_real_qwen_eval.py \
  --model ~/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct \
  --load-in-4bit
```

## QLoRA smoke training

```bash
python scripts/make_swift_vqa_sft_dataset.py \
  --input data/sample.jsonl \
  --output data/qwen_vqa_sft.jsonl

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

## 注意事项

- 内置数据集很小，只适合验证流程。
- 大模型权重、缓存、checkpoint 和私有 `.env` 不应提交到公开仓库。
- 如果要观察稳定的效果提升，需要扩充数据集并重新训练。
