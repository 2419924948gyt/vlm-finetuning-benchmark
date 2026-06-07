# Docker + Qwen + LoRA 操作手册

## 目标

本项目支持复用本机已经下载的 Qwen2.5-VL，避免重复下载模型，并在 WSL Ubuntu + Docker + NVIDIA GPU 环境上完成：

1. 离线 mock 演示。
2. 真实 Qwen2.5-VL base 推理。
3. LoRA 训练命令生成。
4. LoRA adapter 推理。
5. base vs LoRA 对比报告。

## 1. 准备本地 Qwen 缓存

如果 Qwen2.5-VL 已经下载在某个 Docker 容器里，可以先把它复制到 WSL 宿主机，避免容器删除后缓存丢失。ModelScope 默认路径通常类似：

```text
/root/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct
```

复制命令示例：

```bash
cd /path/to/vlm_finetune_benchmark
bash scripts/prepare_shared_modelscope_cache.sh <container_name> ~/.cache/modelscope
```

复制完成后检查：

```bash
du -sh ~/.cache/modelscope
ls ~/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct
```

## 2. 配置共享缓存

在项目根目录创建 `.env`：

```bash
cd /path/to/vlm_finetune_benchmark
cp .env.example .env
```

把 `.env` 改成：

```text
HF_CACHE_DIR=/home/<user>/.cache/huggingface
MODELSCOPE_CACHE_DIR=/home/<user>/.cache/modelscope
CUDA_VISIBLE_DEVICES=0
```

说明：

- `HF_CACHE_DIR` 用于 Hugging Face 缓存。
- `MODELSCOPE_CACHE_DIR` 用于本机已有的 ModelScope/Qwen 缓存。
- 项目会优先使用本地 ModelScope Qwen 路径。

## 3. 检查 Docker GPU

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

如果第二条失败，需要先修 NVIDIA Container Toolkit。

## 4. 启动 Web 页面

```bash
docker compose -f docker-compose.gpu.yml up --build vlm-benchmark-gpu
```

打开：

```text
http://127.0.0.1:7862
```

页面中：

```text
Backend: transformers
Model: /models/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct
4-bit loading: checked
Allow model download: unchecked
```

`Allow model download` 默认关闭，目的是避免不小心从 Hugging Face 再下载一份 Qwen。

## 5. 进入 GPU 容器

```bash
docker compose -f docker-compose.gpu.yml run --rm vlm-benchmark-shell
```

容器里检查 GPU 和缓存：

```bash
python scripts/check_wsl_gpu.py
python - <<'PY'
from src.vlm_benchmark.model_paths import model_source_status
print(model_source_status())
PY
```

如果输出里 `is_local` 是 `True`，说明项目已经找到本地 Qwen，不会重新下载。

## 6. 跑离线完整流程

```bash
python run_demo.py
```

这个流程不需要 GPU，用于检查数据、评估、报告和页面素材是否正常。

## 7. 跑真实 Qwen base 推理

默认不允许下载：

```bash
python scripts/run_real_qwen_eval.py --load-in-4bit
```

生成：

```text
outputs/predictions_qwen_base.jsonl
outputs/eval_qwen_base.md
```

如果你明确允许从 Hugging Face 下载，才加：

```bash
python scripts/run_real_qwen_eval.py --load-in-4bit --allow-download
```

## 8. 准备 LoRA 训练

先生成数据和训练命令：

```bash
python scripts/train_lora_llamafactory.py --prepare-data --dry-run
```

如果容器里没有 LLaMA-Factory，安装：

```bash
pip install llamafactory
```

正式启动小样本 smoke training：

```bash
python scripts/train_lora_llamafactory.py --prepare-data
```

训练完成后，adapter 默认输出到：

```text
outputs/qwen_vl_lora
```

## 9. 评估 LoRA adapter

```bash
python scripts/run_real_qwen_eval.py \
  --load-in-4bit \
  --adapter-path outputs/qwen_vl_lora
```

生成：

```text
outputs/predictions_qwen_base.jsonl
outputs/predictions_qwen_lora.jsonl
outputs/eval_qwen_base.md
outputs/comparison_qwen_lora.md
```

## 10. 与 VLA 类项目的区别

VLA / embodied planning 类项目：

```text
VLA / embodied planning
语言指令 + 场景图 -> 目标对象/目标区域 JSON -> 动作序列
```

本项目：

```text
VLM fine-tuning benchmark
图片 + 问题 -> 图像问答答案 -> 指标和 before-after 报告
```

可以共享：

```text
Qwen base 模型缓存
Docker GPU 环境
LoRA/QLoRA 训练经验
```

不建议直接混用：

```text
LoRA adapter
```

因为两类任务的输出格式不同。VLA adapter 通常更偏结构化动作或规划 JSON，本项目的 adapter 更偏图像问答文本。
