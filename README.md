# Remote Sensing Change VQA QLoRA Benchmark

一个面向遥感变化问答的视觉语言模型微调与评测基准项目。项目以 Qwen2.5-VL 为基座，覆盖多模态 VQA 数据构造、QLoRA 微调、语义评估、消融实验、失败切片分析和自动化证据报告。

> 当前实验基于 controlled synthetic remote-sensing change VQA 数据，适合验证微调流程、评测方法和消融结论；在接入真实标注遥感影像前，不应将结果表述为真实遥感场景泛化能力。

## 核心特性

- 遥感变化问答 JSONL 数据 schema。
- 6 类变化类型：building、water、vegetation、road、fire、damage。
- 正负样本平衡与 hard negative / decoy change 设计。
- Grouped train/validation split，降低数据泄漏风险。
- Qwen-VL messages 与 ms-swift SFT 数据转换。
- Qwen2.5-VL-3B-Instruct 真实 Transformers 推理。
- Docker + WSL + CUDA 环境下的 QLoRA 训练。
- 多组 ablation：rank16、lr5e-5、positive_only、targeted_failure_mix。
- 语义指标、文本指标、unsupported visual-term 检测、bootstrap CI 和 paired sign-test。
- 自动生成 benchmark evidence report 和 ablation insight。

## 技术框架

```mermaid
flowchart LR
    A["Synthetic Change VQA"] --> B["Dataset Audit"]
    B --> C["Grouped Split"]
    C --> D["Qwen SFT Format"]
    D --> E["Qwen2.5-VL QLoRA"]
    E --> F["Adapter Inference"]
    F --> G["Semantic Evaluation"]
    G --> H["Slice Diagnostics"]
    H --> I["Targeted Failure-Mix"]
    I --> D
    G --> J["Ablation + Evidence Report"]
```

## 项目结构

```text
.
|-- app.py                              # Gradio demo UI
|-- infer_vlm.py                        # mock / transformers 推理入口
|-- evaluate_file.py                    # 预测文件评估
|-- compare_runs.py                     # baseline vs adapter 对比
|-- prepare_dataset.py                  # 数据切分与格式转换
|-- configs/
|   `-- ablation_qwen_vl.yaml           # QLoRA 消融配置
|-- scripts/
|   |-- generate_synthetic_change_dataset.py
|   |-- split_dataset.py
|   |-- make_swift_vqa_sft_dataset.py
|   |-- make_targeted_failure_mix.py
|   |-- wsl_docker_run_ablations.sh
|   |-- wsl_docker_eval_ablation.sh
|   |-- build_ablation_insights.py
|   `-- build_benchmark_evidence_report.py
|-- src/vlm_benchmark/
|-- tests/
|-- docs/
`-- outputs/
```

## 数据集

当前 controlled synthetic 数据集包含 360 条样本。

| 变化类型 | 样本数 | 正样本 | 负样本 |
| --- | ---: | ---: | ---: |
| building | 60 | 30 | 30 |
| water | 60 | 30 | 30 |
| vegetation | 60 | 30 | 30 |
| road | 60 | 30 | 30 |
| fire | 60 | 30 | 30 |
| damage | 60 | 30 | 30 |

每条样本包含：

| 字段 | 说明 |
| --- | --- |
| `image` | 图像路径 |
| `question` | 变化判断问题 |
| `answer` | 参考答案 |
| `change_type` | 目标变化类型 |
| `answer_polarity` | positive / negative |
| `difficulty` | medium / hard |
| `split_group` | 分组切分键 |
| `evidence_bbox` | 证据区域 |
| `decoy_change_type` | hard negative 中的干扰变化类型 |

## 快速开始

安装依赖：

```bash
pip install -r requirements.txt
```

运行离线 demo：

```bash
python run_demo.py
```

启动 Gradio UI：

```bash
python app.py
```

默认访问：

```text
http://127.0.0.1:7862
```

## 质量门

项目提供完整离线质量门：

```bash
python scripts/run_quality_gate.py
```

当前验证状态：

| 项目 | 状态 |
| --- | --- |
| 单元测试 | 48 tests passed |
| 离线质量门 | 34/34 passed |
| 真实 Qwen QLoRA 训练 | 已完成 |
| eval24 与 val72 评估 | 已完成 |

## Qwen2.5-VL QLoRA 训练

推荐使用 WSL + Docker + CUDA 环境。

预检：

```bash
bash scripts/wsl_docker_qwen_preflight.sh
```

训练 targeted failure-mix：

```bash
RUN_ID=targeted_failure_mix bash scripts/wsl_docker_run_ablations.sh
```

评估 eval24：

```bash
RUN_ID=targeted_failure_mix bash scripts/wsl_docker_eval_ablation.sh
```

评估 72 条 grouped validation：

```bash
RUN_ID=targeted_failure_mix \
INPUT=outputs/dataset/synthetic_change_val.jsonl \
PREDICTION_NAME=val72_predictions.jsonl \
bash scripts/wsl_docker_eval_ablation.sh
```

## 实验结果

eval24 平衡子集：

| Run ID | Semantic | Polarity | Change Type | Unsupported Terms | Char F1 | ROUGE-L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_rank8_lr1e-4 | 0.5972 | 0.5417 | 0.5417 | 0.2917 | 0.6917 | 0.5859 |
| rank16 | 0.5972 | 0.5417 | 0.5417 | 0.2917 | 0.6758 | 0.5713 |
| lr5e-5 | 0.5972 | 0.7083 | 0.4583 | 0.3750 | 0.4901 | 0.2980 |
| positive_only | 0.4583 | 0.5000 | 0.4167 | 0.5417 | 0.5100 | 0.3859 |
| targeted_failure_mix | 0.7361 | 0.6250 | 0.7083 | 0.1250 | 0.8301 | 0.7188 |

72 条 grouped validation 上，targeted failure-mix 相比 baseline：

| 指标 | Baseline | Targeted Failure-Mix | Delta |
| --- | ---: | ---: | ---: |
| Semantic score | 0.6296 | 0.7546 | +0.1250 |
| Polarity accuracy | 0.5833 | 0.6250 | +0.0417 |
| Change-type accuracy | 0.5833 | 0.7500 | +0.1667 |
| Unsupported visual-term rate | 0.2778 | 0.1111 | -0.1667 |
| Char F1 | 0.7162 | 0.8598 | +0.1436 |
| ROUGE-L | 0.6078 | 0.7621 | +0.1543 |

统计检验：

| Metric | Mean Delta | 95% CI | Sign-test p |
| --- | ---: | ---: | ---: |
| semantic_score | +0.1250 | [+0.0556, +0.1991] | 0.0118 |
| char_f1 | +0.1436 | [+0.0801, +0.2039] | 0.0066 |
| rouge_l | +0.1543 | [+0.0887, +0.2211] | 0.0000 |

## 主要结论

- 单纯增大 LoRA rank 到 16 没有带来语义指标提升，说明当前瓶颈不是 adapter 容量。
- positive-only 训练显著恶化，说明 hard negatives 对抑制 yes-bias 很关键。
- targeted failure-mix 在 eval24 和 val72 上均优于 baseline，支持失败切片驱动的数据干预。
- fire 和 building 仍是较弱切片，后续需要更真实或更困难的视觉样本。
