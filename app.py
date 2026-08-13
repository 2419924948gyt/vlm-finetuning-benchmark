from __future__ import annotations

import json
import argparse
from functools import lru_cache
from pathlib import Path

import gradio as gr

from src.vlm_benchmark.dataset import VLMSample, load_samples
from src.vlm_benchmark.experiment import (
    dataset_preview,
    prediction_metric_rows,
    project_status_markdown,
    training_command,
)
from src.vlm_benchmark.inference import MockVLM, TransformersQwenVL
from src.vlm_benchmark.metrics import evaluate_answer
from src.vlm_benchmark.model_paths import model_source_status, resolve_default_model


DEFAULT_MODEL = resolve_default_model()
SAMPLE_PATH = Path("data/sample.jsonl")
REPORT_PATH = Path("outputs/comparison_report.md")
REAL_QWEN_REPORT_PATH = Path("outputs/comparison_qwen_lora.md")
REAL_QWEN_SUMMARY_PATH = Path("outputs/qwen_real_run_summary.md")


@lru_cache(maxsize=2)
def _load_transformers_backend(model: str, adapter_path: str, load_in_4bit: bool, allow_download: bool) -> TransformersQwenVL:
    adapter = adapter_path.strip() or None
    return TransformersQwenVL(
        model_name_or_path=model.strip() or DEFAULT_MODEL,
        adapter_path=adapter,
        load_in_4bit=load_in_4bit,
        local_files_only=not allow_download,
    )


def answer_image(
    image_path: str | None,
    question: str,
    backend: str,
    model: str,
    adapter_path: str,
    load_in_4bit: bool,
    allow_download: bool,
    reference: str,
) -> tuple[str, str, str, list[list[str | float | bool]]]:
    if not image_path:
        return "Please upload or select an image.", "{}", _read_report(), []
    if not question.strip():
        return "Please enter a question.", "{}", _read_report(), []

    sample = VLMSample(
        image=str(image_path),
        question=question.strip(),
        answer=reference.strip() or "",
        category="interactive_demo",
    )
    runner = (
        MockVLM()
        if backend == "mock"
        else _load_transformers_backend(model, adapter_path, load_in_4bit, allow_download)
    )
    prediction = runner.predict([sample], image_root=".")[0]

    metrics = {}
    if reference.strip():
        metrics = evaluate_answer(prediction.prediction, reference.strip(), question.strip()).to_dict()

    payload = {
        "backend": prediction.backend,
        "model": prediction.model,
        "model_source": model_source_status(),
        "allow_download": allow_download,
        "question": prediction.question,
        "reference_provided": bool(reference.strip()),
        "metrics": metrics,
    }
    metric_rows = []
    if metrics:
        metric_rows = [
            ["exact_match", metrics["exact_match"]],
            ["token_overlap", metrics["token_overlap"]],
            ["char_f1", metrics["char_f1"]],
            ["bleu1", metrics["bleu1"]],
            ["bleu4", metrics["bleu4"]],
            ["rouge_l", metrics["rouge_l"]],
            ["polarity_correct", metrics["polarity_correct"]],
            ["change_type_correct", metrics["change_type_correct"]],
            ["unsupported_visual_term_rate", metrics["hallucination_rate"]],
        ]
    return prediction.prediction, json.dumps(payload, ensure_ascii=False, indent=2), _read_report(), metric_rows


def load_example(index: int) -> tuple[str | None, str, str]:
    samples = load_samples(SAMPLE_PATH)
    if not samples:
        return None, "", ""
    sample = samples[index % len(samples)]
    image_path = Path(sample.image)
    if not image_path.exists():
        image_path = Path(".") / image_path
    return str(image_path), sample.question, sample.answer


def example_gallery() -> list[tuple[str, str]]:
    samples = load_samples(SAMPLE_PATH)
    gallery = []
    for index, sample in enumerate(samples[:2], start=1):
        image_path = Path(sample.image)
        if not image_path.exists():
            image_path = Path(".") / image_path
        gallery.append((str(image_path), f"Example {index}: {sample.category}"))
    return gallery


def _read_report() -> str:
    if REPORT_PATH.exists():
        return REPORT_PATH.read_text(encoding="utf-8")
    return "Run `python compare_runs.py` to generate the before-after comparison report."


def _read_real_qwen_report() -> str:
    parts = []
    if REAL_QWEN_SUMMARY_PATH.exists():
        parts.append(REAL_QWEN_SUMMARY_PATH.read_text(encoding="utf-8"))
    else:
        parts.append("Run real Qwen inference and QLoRA training to generate `outputs/qwen_real_run_summary.md`.")
    if REAL_QWEN_REPORT_PATH.exists():
        parts.append("\n---\n")
        parts.append(REAL_QWEN_REPORT_PATH.read_text(encoding="utf-8"))
    return "\n".join(parts)


def refresh_dashboard() -> tuple[list[list[str]], list[list[str | float]], str, str]:
    return dataset_preview(), prediction_metric_rows(), training_command(), project_status_markdown()


def build_app() -> gr.Blocks:
    with gr.Blocks(title="VLM Fine-tuning Benchmark") as demo:
        gr.Markdown(
            "# VLM Fine-tuning Benchmark\n"
            "Interactive Qwen-VL style image-question answering, LoRA adapter evaluation, and before-after reporting."
        )
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="filepath", label="Image", height=320)
                question = gr.Textbox(
                    label="Question",
                    value="What changed in the highlighted region?",
                    lines=2,
                )
                reference = gr.Textbox(label="Reference answer", lines=2)
                with gr.Row():
                    example_0 = gr.Button("Example 1")
                    example_1 = gr.Button("Example 2")
                gr.Gallery(
                    value=example_gallery(),
                    label="Built-in examples",
                    columns=2,
                    rows=1,
                    height=180,
                    show_label=True,
                )
                backend = gr.Radio(["mock", "transformers"], value="mock", label="Backend")
                model = gr.Textbox(
                    label="Model",
                    value=DEFAULT_MODEL,
                    info="Auto-detects local ModelScope Qwen before falling back to Hugging Face.",
                )
                adapter_path = gr.Textbox(label="LoRA adapter path", placeholder="outputs/qwen_vl_lora")
                load_in_4bit = gr.Checkbox(value=True, label="4-bit loading")
                allow_download = gr.Checkbox(
                    value=False,
                    label="Allow model download",
                    info="Keep off to avoid downloading another Qwen copy.",
                )
                run_button = gr.Button("Run Inference", variant="primary")
            with gr.Column(scale=1):
                answer = gr.Textbox(label="Model answer", lines=5)
                metadata = gr.Code(label="Run metadata and metrics", language="json", lines=16)
                metric_table = gr.Dataframe(
                    headers=["Metric", "Value"],
                    value=[],
                    label="Current-answer metrics",
                    interactive=False,
                )
        with gr.Tabs():
            with gr.Tab("Experiment Dashboard"):
                refresh_button = gr.Button("Refresh Dashboard")
                status = gr.Markdown(value=project_status_markdown())
                sample_table = gr.Dataframe(
                    headers=["Image", "Question", "Answer", "Category"],
                    value=dataset_preview(),
                    label="Dataset preview",
                    interactive=False,
                )
                prediction_table = gr.Dataframe(
                    headers=[
                        "Question",
                        "Category",
                        "Exact",
                        "Char F1",
                        "BLEU-1",
                        "BLEU-4",
                        "ROUGE-L",
                        "Polarity",
                        "Change Type",
                        "Unsupported Terms",
                    ],
                    value=prediction_metric_rows(),
                    label="Latest prediction metrics",
                    interactive=False,
                )
                train_cmd = gr.Code(
                    value=training_command(),
                    label="Generated LoRA training command",
                    language="shell",
                    lines=8,
                )
            with gr.Tab("Comparison Report"):
                report = gr.Markdown(value=_read_report())
            with gr.Tab("Real Qwen Run"):
                gr.Markdown(value=_read_real_qwen_report())
            with gr.Tab("Technical Route"):
                gr.Markdown(
                    "```text\n"
                    "image + question JSONL\n"
                    "  -> schema validation and train/val split\n"
                    "  -> Qwen-VL/LLaVA instruction conversion\n"
                    "  -> Qwen2.5-VL base inference\n"
                    "  -> LoRA/SFT adapter training\n"
                    "  -> adapted-model inference\n"
                    "  -> Exact/F1/BLEU/ROUGE-L evaluation and error analysis\n"
                    "```"
                )

        run_button.click(
            answer_image,
            inputs=[image, question, backend, model, adapter_path, load_in_4bit, allow_download, reference],
            outputs=[answer, metadata, report, metric_table],
        )
        example_0.click(lambda: load_example(0), outputs=[image, question, reference])
        example_1.click(lambda: load_example(1), outputs=[image, question, reference])
        refresh_button.click(refresh_dashboard, outputs=[sample_table, prediction_table, train_cmd, status])
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the VLM fine-tuning benchmark demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7862)
    args = parser.parse_args()
    build_app().launch(server_name=args.host, server_port=args.port)
