"""Gradio application for training and generation."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure

from storyforge.config import DataConfig, ModelConfig, StoryForgeConfig, TrainConfig
from storyforge.data import build_corpus_bundle, load_corpus
from storyforge.generation import SamplingConfig, generate, load_generation_components
from storyforge.model import TinyGPT
from storyforge.quality_generation import generate_quality_story, quality_model_is_ready
from storyforge.runtime import resolve_device, seed_everything
from storyforge.trainer import (
    StepMetrics,
    Trainer,
    create_dataloader,
    format_metrics,
    perplexity,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TINYSTORIES_CHECKPOINT = PROJECT_ROOT / "outputs" / "tinystories_gpu" / "best.pt"
SHAKESPEARE_CHECKPOINT = (
    PROJECT_ROOT / "outputs" / "tiny_shakespeare_cpu" / "best.pt"
)
QUALITY_CHECKPOINT = PROJECT_ROOT / "outputs" / "cpu_quality" / "latest.pt"
SMOKE_CHECKPOINT = PROJECT_ROOT / "outputs" / "cpu_smoke" / "latest.pt"
DEFAULT_CHECKPOINT = (
    TINYSTORIES_CHECKPOINT
    if TINYSTORIES_CHECKPOINT.is_file()
    else SHAKESPEARE_CHECKPOINT
    if SHAKESPEARE_CHECKPOINT.is_file()
    else QUALITY_CHECKPOINT
    if QUALITY_CHECKPOINT.is_file()
    else SMOKE_CHECKPOINT
)
QUALITY_BACKEND = "高质量 TinyStories 28M"
CUSTOM_BACKEND = "自训练 TinyGPT"

APP_CSS = """
html,
body,
gradio-app {
    background: #121416 !important;
}
.gradio-container {
    --body-background-fill: #121416;
    --background-fill-primary: #171a1f;
    --background-fill-secondary: #1a1e24;
    --block-background-fill: #1a1e24;
    --block-border-color: rgba(255, 255, 255, 0.06);
    --block-label-background-fill: transparent;
    --body-text-color: #f7f7f8;
    --body-text-color-subdued: #9ca3af;
    --border-color-primary: rgba(255, 255, 255, 0.08);
    --input-background-fill: #1d222a;
    --button-secondary-background-fill: #20252d;
    --button-secondary-border-color: rgba(255, 255, 255, 0.07);
    --button-secondary-text-color: #d4d4d8;
    background: #121416 !important;
    color: #f7f7f8 !important;
    max-width: 1180px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: clamp(16px, 3vw, 28px) clamp(12px, 3vw, 24px) 56px !important;
}
.gradio-container .main {
    padding: 0 !important;
    background: transparent !important;
}
.gradio-container main {
    width: 100% !important;
    max-width: none !important;
}
.gradio-container button,
.gradio-container input,
.gradio-container textarea,
.gradio-container label,
.gradio-container summary {
    transition:
        background-color 0.2s ease,
        border-color 0.2s ease,
        color 0.2s ease,
        box-shadow 0.2s ease,
        transform 0.2s ease !important;
}
#app-header {
    display: flex;
    align-items: end;
    justify-content: space-between;
    gap: 18px;
    margin: 8px 0 22px;
    padding: 0 2px;
}
#app-header h1 {
    font-size: 34px;
    line-height: 1.1;
    margin: 0;
    letter-spacing: 0;
    font-weight: 760;
    color: #fafafa;
}
#app-header .brand-mark {
    display: flex;
    align-items: center;
    gap: 12px;
}
#app-header .brand-symbol {
    display: grid;
    place-items: center;
    width: 38px;
    height: 38px;
    border: 1px solid rgba(249, 115, 22, 0.28);
    border-radius: 8px;
    background: #251b16;
    color: #fb923c;
    font: 700 19px/1 "IBM Plex Mono", Consolas, monospace;
}
[role="tablist"] {
    display: inline-flex !important;
    width: fit-content !important;
    gap: 4px !important;
    margin-bottom: 22px !important;
    padding: 4px !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 8px !important;
    background: #171a1f !important;
}
[role="tab"] {
    min-height: 36px !important;
    padding: 7px 15px !important;
    border: 0 !important;
    border-radius: 6px !important;
    color: rgba(255, 255, 255, 0.56) !important;
    background: transparent !important;
    box-shadow: none !important;
    font-weight: 600 !important;
}
[role="tab"]:hover {
    color: rgba(255, 255, 255, 0.86) !important;
    background: rgba(255, 255, 255, 0.035) !important;
}
[role="tab"][aria-selected="true"] {
    color: #ffffff !important;
    background: #252a32 !important;
    box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.055) !important;
}
#generate-layout {
    gap: 26px;
    align-items: stretch;
}
#generate-layout > div {
    min-width: 0 !important;
}
#prompt-box textarea {
    min-height: clamp(120px, 24vh, 250px);
    font-size: 17px;
    line-height: 1.65;
    color: #f4f4f5 !important;
    background: #1d222a !important;
    font-family: "IBM Plex Mono", Consolas, monospace !important;
    letter-spacing: 0 !important;
    resize: vertical;
}
#prompt-box {
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.07) !important;
    border-radius: 8px !important;
    background: #1d222a !important;
    box-shadow: none !important;
}
#prompt-box:focus-within {
    border-color: rgba(249, 115, 22, 0.78) !important;
    box-shadow: 0 0 0 3px rgba(249, 115, 22, 0.12) !important;
}
#prompt-box label {
    color: #d4d4d8 !important;
}
#story-output textarea {
    min-height: clamp(280px, 44vh, 430px);
    font-size: 17px;
    line-height: 1.75;
    color: #edf0f6 !important;
    background: #252f42 !important;
    font-family: "IBM Plex Mono", Consolas, monospace !important;
    letter-spacing: 0 !important;
    opacity: 1 !important;
}
#story-output textarea::placeholder {
    color: #8e98aa !important;
    font-style: italic;
}
#story-output {
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.07) !important;
    border-radius: 8px !important;
    background: #252f42 !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.025) !important;
}
#story-output label {
    color: #cbd2df !important;
    background: #252f42 !important;
}
#primary-action {
    min-height: 48px;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 8px !important;
    background: linear-gradient(135deg, #f97316 0%, #fb923c 100%) !important;
    color: #ffffff !important;
    font-weight: 700;
    box-shadow: 0 8px 24px rgba(249, 115, 22, 0.16) !important;
}
#primary-action:hover {
    filter: brightness(1.06);
    box-shadow: 0 10px 28px rgba(249, 115, 22, 0.22) !important;
    transform: translateY(-1px);
}
#primary-action:active {
    transform: scale(0.98);
    box-shadow: 0 4px 14px rgba(249, 115, 22, 0.16) !important;
}
#clear-action {
    min-height: 48px;
    border: 1px solid rgba(255, 255, 255, 0.07) !important;
    border-radius: 8px !important;
    background: #20242b !important;
    color: #aeb4be !important;
}
#clear-action:hover {
    border-color: rgba(255, 255, 255, 0.12) !important;
    background: #292e37 !important;
    color: #ffffff !important;
}
.section-title h2 {
    font-size: 19px;
    margin: 0 0 10px;
    letter-spacing: 0;
    color: #fafafa;
    font-weight: 700;
}
.model-ready {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    width: fit-content;
    padding: 7px 11px;
    border: 1px solid rgba(74, 222, 128, 0.14);
    border-radius: 999px;
    color: #86efac;
    background: rgba(34, 197, 94, 0.09);
    font-size: 13px;
    font-weight: 600;
}
.model-ready::before {
    content: "";
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #4ade80;
    box-shadow: 0 0 9px rgba(74, 222, 128, 0.75);
}
.model-ready.model-warning {
    border-color: rgba(251, 191, 36, 0.2);
    color: #fcd34d;
    background: rgba(245, 158, 11, 0.1);
}
.model-ready.model-warning::before {
    background: #fbbf24;
    box-shadow: 0 0 9px rgba(251, 191, 36, 0.55);
}
.compact-actions {
    align-items: end;
    gap: 10px !important;
}
#length-selector {
    padding: 10px !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 8px !important;
    background: #171a1f !important;
}
#length-selector > div:last-child {
    display: grid !important;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 4px !important;
}
#length-selector label {
    justify-content: center !important;
    min-height: 36px;
    margin: 0 !important;
    padding: 7px 10px !important;
    border: 1px solid transparent !important;
    border-radius: 6px !important;
    background: #20242b !important;
    color: #a1a1aa !important;
}
#length-selector label:hover {
    color: #f4f4f5 !important;
    background: #292e37 !important;
}
#length-selector label:has(input:checked) {
    color: #ffffff !important;
    border-color: rgba(255, 255, 255, 0.1) !important;
    background: #f97316 !important;
}
#length-selector input {
    position: absolute !important;
    opacity: 0 !important;
    pointer-events: none !important;
}
#story-examples {
    margin-top: 8px;
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}
#story-examples button {
    width: fit-content !important;
    max-width: 100%;
    margin: 3px 4px 3px 0 !important;
    padding: 7px 11px !important;
    border: 1px solid rgba(255, 255, 255, 0.07) !important;
    border-radius: 999px !important;
    background: #1a1e24 !important;
    color: #aab0ba !important;
    white-space: normal !important;
}
#story-examples button:hover {
    border-color: rgba(249, 115, 22, 0.26) !important;
    background: #252a32 !important;
    color: #ffffff !important;
    transform: translateY(-1px);
}
.advanced-settings {
    margin-top: 18px;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 8px !important;
    background: #171a1f !important;
    box-shadow: none !important;
}
.advanced-settings > button,
.advanced-settings > summary {
    min-height: 44px !important;
    padding: 9px 14px !important;
    color: #aeb4be !important;
    background: #171a1f !important;
}
.advanced-settings > button::before,
.advanced-settings > summary::before {
    content: "⚙";
    margin-right: 9px;
    color: #fb923c;
}
.advanced-settings > button:hover,
.advanced-settings > summary:hover {
    color: #ffffff !important;
    background: #1d2128 !important;
}
#story-loading {
    min-height: clamp(280px, 44vh, 430px);
    padding: 26px !important;
    border: 1px solid rgba(255, 255, 255, 0.07) !important;
    border-radius: 8px !important;
    background: #252f42 !important;
}
.loading-kicker {
    margin-bottom: 24px;
    color: #b9c2d2;
    font-size: 14px;
    font-weight: 600;
}
.skeleton-line {
    height: 12px;
    margin: 13px 0;
    border-radius: 4px;
    background: linear-gradient(
        90deg,
        rgba(255, 255, 255, 0.045) 20%,
        rgba(249, 115, 22, 0.14) 50%,
        rgba(255, 255, 255, 0.045) 80%
    );
    background-size: 240% 100%;
    animation: story-shimmer 1.45s ease-in-out infinite;
}
.skeleton-line:nth-child(2) { width: 92%; }
.skeleton-line:nth-child(3) { width: 78%; }
.skeleton-line:nth-child(4) { width: 86%; }
.skeleton-line:nth-child(5) { width: 62%; }
@keyframes story-shimmer {
    from { background-position: 100% 0; }
    to { background-position: -100% 0; }
}
* {
    scrollbar-width: thin;
    scrollbar-color: #454b55 #171a1f;
}
*::-webkit-scrollbar {
    width: 7px;
    height: 7px;
}
*::-webkit-scrollbar-track {
    background: #171a1f;
}
*::-webkit-scrollbar-thumb {
    border: 2px solid #171a1f;
    border-radius: 999px;
    background: #454b55;
}
*::-webkit-scrollbar-thumb:hover {
    background: #5d6470;
}
@media (max-width: 700px) {
    #app-header {
        align-items: flex-start;
        flex-direction: column;
        gap: 10px;
    }
    #app-header h1 {
        font-size: 29px;
    }
    [role="tablist"] {
        display: grid !important;
        grid-template-columns: repeat(3, 1fr);
        width: 100% !important;
    }
    [role="tab"] {
        padding-inline: 8px !important;
    }
    #generate-layout {
        flex-direction: column !important;
    }
    #generate-layout > div {
        flex: 1 1 100% !important;
        width: 100% !important;
        max-width: none !important;
    }
    #story-examples button {
        width: 100% !important;
    }
}
"""


def _safe_run_name(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip()).strip("_")
    return normalized or "ui_run"


def _create_ui_run_dir(
    run_name: str,
    *,
    root: Path | None = None,
    timestamp: str | None = None,
) -> Path:
    """Reserve a unique output directory so repeated UI runs never mix artifacts."""

    parent = root or PROJECT_ROOT / "outputs" / "ui_runs"
    suffix = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{_safe_run_name(run_name)}_{suffix}"
    candidate = parent / base_name
    counter = 2
    while True:
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            candidate = parent / f"{base_name}_{counter}"
            counter += 1


def app_theme() -> gr.Theme:
    """Return the StoryForge Gradio theme."""

    return gr.themes.Base(
        primary_hue=gr.themes.colors.orange,
        secondary_hue=gr.themes.colors.teal,
        neutral_hue=gr.themes.colors.zinc,
        radius_size=gr.themes.sizes.radius_sm,
        font=[gr.themes.GoogleFont("Inter"), "Arial", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "Consolas", "monospace"],
    )


def training_figure(history: list[StepMetrics]) -> Figure:
    """Plot training and validation loss for a completed UI run."""

    figure, axis = plt.subplots(figsize=(8, 3.6))
    figure.patch.set_facecolor("#171a1f")
    axis.set_facecolor("#171a1f")
    steps = [metrics.step for metrics in history]
    axis.plot(
        steps,
        [metrics.train_loss for metrics in history],
        color="#f97316",
        linewidth=1.8,
        label="Training loss",
    )
    validation = [
        (metrics.step, metrics.validation_loss)
        for metrics in history
        if metrics.validation_loss is not None
    ]
    if validation:
        validation_steps, validation_values = zip(*validation, strict=True)
        axis.plot(
            validation_steps,
            validation_values,
            color="#2dd4bf",
            marker="o",
            markersize=3,
            linewidth=1.8,
            label="Validation loss",
        )
    axis.set_xlabel("Optimizer step", color="#d4d4d8")
    axis.set_ylabel("Cross-entropy loss", color="#d4d4d8")
    axis.tick_params(colors="#a1a1aa")
    axis.grid(alpha=0.16, color="#ffffff")
    for spine in axis.spines.values():
        spine.set_color("#3f3f46")
    legend = axis.legend()
    legend.get_frame().set_facecolor("#20242b")
    legend.get_frame().set_edgecolor("#3f3f46")
    for text in legend.get_texts():
        text.set_color("#f4f4f5")
    figure.tight_layout()
    return figure


def train_from_ui(
    corpus_path: str | None,
    run_name: str,
    seq_len: int,
    hidden_size: int,
    num_layers: int,
    num_heads: int,
    dropout: float,
    batch_size: int,
    learning_rate: float,
    max_steps: int,
    seed: int,
    device_name: str,
) -> tuple[str, str, Figure, dict[str, float | int | None]]:
    """Train a model from an uploaded corpus and return logs and checkpoint path."""

    if not corpus_path:
        raise gr.Error("请先选择一个 UTF-8 编码的文本语料库。")
    corpus_file = Path(corpus_path).resolve()
    output_dir = _create_ui_run_dir(run_name)
    config = StoryForgeConfig(
        data=DataConfig(
            path=corpus_file,
            seq_len=int(seq_len),
            validation_fraction=0.1,
        ),
        model=ModelConfig(
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            num_heads=int(num_heads),
            dropout=float(dropout),
        ),
        train=TrainConfig(
            batch_size=int(batch_size),
            learning_rate=float(learning_rate),
            max_steps=int(max_steps),
            eval_interval=max(1, int(max_steps) // 5),
            eval_batches=4,
            checkpoint_interval=max(1, int(max_steps) // 2),
            grad_accum_steps=1,
            max_grad_norm=1.0,
            seed=int(seed),
            device=device_name.lower(),
            output_dir=output_dir,
        ),
        source_path=PROJECT_ROOT / "configs" / "ui_generated.yaml",
        project_root=PROJECT_ROOT,
    )
    config.validate()
    seed_everything(config.train.seed)
    device = resolve_device(config.train.device)
    bundle = build_corpus_bundle(
        load_corpus(config.data.path),
        seq_len=config.data.seq_len,
        validation_fraction=config.data.validation_fraction,
    )
    model = TinyGPT(
        vocab_size=bundle.tokenizer.vocab_size,
        max_seq_len=config.data.seq_len,
        hidden_size=config.model.hidden_size,
        num_layers=config.model.num_layers,
        num_heads=config.model.num_heads,
        dropout=config.model.dropout,
        pad_id=bundle.tokenizer.pad_id,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.train.learning_rate)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_loader=create_dataloader(
            bundle.train_dataset,
            batch_size=config.train.batch_size,
            shuffle=True,
            seed=config.train.seed,
        ),
        validation_loader=create_dataloader(
            bundle.validation_dataset,
            batch_size=config.train.batch_size,
            shuffle=False,
            seed=config.train.seed,
        ),
        config=config,
        tokenizer=bundle.tokenizer,
        device=device,
    )
    log_lines = [
        (
            f"正在使用 {device.type} 训练，模型参数量为 {model.num_parameters():,}，"
            f"词表大小为 {bundle.tokenizer.vocab_size}。"
        )
    ]
    bundle.tokenizer.save(output_dir / "tokenizer.json")
    history = trainer.train(
        progress_callback=lambda metrics: log_lines.append(
            format_metrics(metrics)
            .replace("step=", "训练步数=")
            .replace("train_loss=", "训练损失=")
            .replace("grad_norm=", "梯度范数=")
            .replace("tokens_per_second=", "每秒词元数=")
            .replace("validation_loss=", "验证损失=")
        )
    )
    checkpoint_path = output_dir / "latest.pt"
    best_checkpoint_path = output_dir / "best.pt"
    if best_checkpoint_path.is_file():
        log_lines.append(f"最佳验证检查点：{best_checkpoint_path}")
    log_lines.append(f"训练完成：{checkpoint_path}")
    final_metrics = history[-1]
    metrics_summary: dict[str, float | int | None] = {
        "训练步数": final_metrics.step,
        "参数量": model.num_parameters(),
        "训练损失": round(final_metrics.train_loss, 6),
        "训练困惑度": round(perplexity(final_metrics.train_loss), 4),
        "验证损失": (
            round(final_metrics.validation_loss, 6)
            if final_metrics.validation_loss is not None
            else None
        ),
        "验证困惑度": (
            round(perplexity(final_metrics.validation_loss), 4)
            if final_metrics.validation_loss is not None
            else None
        ),
        "梯度范数": round(final_metrics.gradient_norm, 6),
        "每秒词元数": round(final_metrics.tokens_per_second, 1),
    }
    return (
        "\n".join(log_lines),
        str(checkpoint_path),
        training_figure(history),
        metrics_summary,
    )


def generate_from_ui(
    backend_name: str,
    checkpoint_path: str,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    greedy: bool,
    seed: int,
    device_name: str,
) -> Iterator[tuple[object, list[dict[str, str | int | float]], object]]:
    """Generate text and stream token observations to Gradio."""

    device = resolve_device(device_name.lower())
    if backend_name == QUALITY_BACKEND:
        if not quality_model_is_ready():
            raise gr.Error(
                "高质量 TinyStories 28M 模型尚未下载完整。请在项目目录运行："
                r".\.venv\Scripts\python.exe scripts\download_resources.py model"
            )
        story = generate_quality_story(
            prompt,
            target_chars=int(max_new_tokens),
            temperature=float(temperature),
            top_k=max(1, int(top_k)),
            top_p=float(top_p),
            repetition_penalty=float(repetition_penalty),
            greedy=bool(greedy),
            seed=int(seed),
            device_name=str(device),
        )
        chunk_size = 24
        for end in range(max(len(prompt), 1) + chunk_size, len(story), chunk_size):
            yield (
                gr.update(value=story[:end], visible=True),
                [],
                gr.update(visible=False),
            )
        yield gr.update(value=story, visible=True), [], gr.update(visible=False)
        return

    if not checkpoint_path:
        raise gr.Error("请先选择一个模型检查点。")
    model, tokenizer, _ = load_generation_components(checkpoint_path, device=device)
    sampling = SamplingConfig(
        max_new_tokens=int(max_new_tokens),
        temperature=float(temperature),
        top_k=int(top_k) if int(top_k) > 0 else None,
        top_p=float(top_p) if float(top_p) < 1.0 else None,
        repetition_penalty=float(repetition_penalty),
        greedy=bool(greedy),
        seed=int(seed),
        candidate_count=5,
    )
    result = generate(model, tokenizer, prompt, config=sampling, device=device)
    prompt_length = len(tokenizer.encode(prompt, add_bos=True))
    if not result.steps:
        yield (
            gr.update(value=result.text, visible=True),
            [],
            gr.update(visible=False),
        )
        return

    for index, step in enumerate(result.steps, start=1):
        partial_ids = result.token_ids[: prompt_length + index]
        partial_text = tokenizer.decode(partial_ids)
        display_text = partial_text.split("<|endoftext|>", maxsplit=1)[0].rstrip()
        candidate_rows = [
            {
                "token": candidate.token.replace("\n", "\\n"),
                "token_id": candidate.token_id,
                "probability": round(candidate.probability, 6),
            }
            for candidate in step.candidates
        ]
        yield (
            gr.update(value=display_text, visible=True),
            candidate_rows,
            gr.update(visible=False),
        )
        if "<|endoftext|>" in partial_text:
            break


def show_generation_loading() -> tuple[object, list[object], object]:
    """Switch the result surface to its loading state."""

    return gr.update(value="", visible=False), [], gr.update(visible=True)


def inspect_checkpoint(checkpoint_path: str, device_name: str) -> str:
    """Return compact checkpoint and model metadata as formatted JSON."""

    if not checkpoint_path:
        raise gr.Error("请先选择一个需要查看的模型检查点。")
    device = resolve_device(device_name.lower())
    model, tokenizer, payload = load_generation_components(checkpoint_path, device=device)
    summary = {
        "检查点": str(Path(checkpoint_path).resolve()),
        "训练步数": payload["step"],
        "参数量": model.num_parameters(),
        "词表大小": tokenizer.vocab_size,
        "训练指标": payload.get("metrics", {}),
        "运行环境": payload.get("environment", {}),
        "模型配置": payload.get("config", {}).get("model", {}),
        "数据配置": payload.get("config", {}).get("data", {}),
    }
    return json.dumps(summary, indent=2, ensure_ascii=False)


def build_demo(default_checkpoint: str | Path | None = None) -> gr.Blocks:
    """Build the StoryForge Gradio workspace."""

    checkpoint_value = str(Path(default_checkpoint or DEFAULT_CHECKPOINT).resolve())
    if not Path(checkpoint_value).is_file():
        checkpoint_value = ""
    quality_ready = quality_model_is_ready()
    default_backend = QUALITY_BACKEND if quality_ready else CUSTOM_BACKEND
    if quality_ready:
        model_status_class = "model-ready"
        model_status_text = "TinyStories 28M 高质量模型已就绪"
    elif checkpoint_value:
        model_status_class = "model-ready model-warning"
        model_status_text = (
            "自训练 TinyGPT 已就绪 · 高质量模型未下载："
            "python scripts/download_resources.py model"
        )
    else:
        model_status_class = "model-ready model-warning"
        model_status_text = (
            "模型资源尚未准备 · 请运行：python scripts/download_resources.py model"
        )

    with gr.Blocks(title="StoryForge") as demo:
        gr.HTML(
            f"""
            <header id="app-header">
                <div class="brand-mark">
                    <div class="brand-symbol">SF</div>
                    <h1>StoryForge</h1>
                </div>
                <div class="{model_status_class}">{model_status_text}</div>
            </header>
            """
        )
        with gr.Tabs():
            with gr.Tab("生成故事"):
                with gr.Row(elem_id="generate-layout"):
                    with gr.Column(scale=5, min_width=320):
                        gr.Markdown("## 开始创作", elem_classes=["section-title"])
                        prompt = gr.Textbox(
                            label="英文故事开头",
                            lines=8,
                            value="Once upon a time",
                            placeholder="输入人物、地点或第一句话……",
                            elem_id="prompt-box",
                        )
                        max_new_tokens = gr.Radio(
                            choices=[
                                ("短篇", "280"),
                                ("中篇", "520"),
                                ("长篇", "900"),
                            ],
                            value="280",
                            label="故事长度",
                            elem_id="length-selector",
                        )
                        with gr.Row(elem_classes=["compact-actions"]):
                            generate_button = gr.Button(
                                "生成故事",
                                variant="primary",
                                scale=4,
                                elem_id="primary-action",
                            )
                            clear_button = gr.Button(
                                "清空",
                                scale=1,
                                elem_id="clear-action",
                            )
                        gr.Examples(
                            examples=[
                                ["Once upon a time, a little girl found a silver key"],
                                ["On a rainy morning, Max heard a sound under his bed"],
                                ["Lily and her robot were preparing for a big adventure"],
                            ],
                            inputs=prompt,
                            label="英文故事开头示例",
                            elem_id="story-examples",
                        )

                    with gr.Column(scale=6, min_width=340):
                        gr.Markdown("## 生成结果", elem_classes=["section-title"])
                        loading_panel = gr.HTML(
                            """
                            <div class="loading-kicker">正在注入灵感...</div>
                            <div class="skeleton-line"></div>
                            <div class="skeleton-line"></div>
                            <div class="skeleton-line"></div>
                            <div class="skeleton-line"></div>
                            """,
                            visible=False,
                            elem_id="story-loading",
                        )
                        generated_text = gr.Textbox(
                            label="故事正文",
                            lines=16,
                            placeholder="✨ 等待灵感注入...",
                            interactive=False,
                            elem_id="story-output",
                        )

                with gr.Accordion(
                    "高级设置",
                    open=False,
                    elem_classes=["advanced-settings"],
                    elem_id="advanced-settings",
                ):
                    with gr.Row():
                        temperature = gr.Slider(
                            minimum=0.1,
                            maximum=2.0,
                            value=0.65,
                            step=0.05,
                            label="创意程度",
                        )
                        repetition_penalty = gr.Slider(
                            minimum=1.0,
                            maximum=2.0,
                            value=1.08,
                            step=0.05,
                            label="重复控制",
                        )
                        seed = gr.Number(value=7, precision=0, label="随机种子")
                    with gr.Row():
                        top_k = gr.Slider(
                            minimum=0,
                            maximum=100,
                            value=30,
                            step=1,
                            label="候选词数量（Top-k）",
                        )
                        top_p = gr.Slider(
                            minimum=0.1,
                            maximum=1.0,
                            value=0.9,
                            step=0.01,
                            label="累积概率（Top-p）",
                        )
                        greedy = gr.Checkbox(value=False, label="固定选择最高概率词")
                    gr.Markdown(
                        "高质量模型用于成品故事展示；自训练 TinyGPT 用于观察训练、"
                        "采样和词元概率。候选词元分析仅适用于自训练 TinyGPT。",
                        elem_classes=["backend-help"],
                    )
                    with gr.Row():
                        generation_backend = gr.Dropdown(
                            choices=[QUALITY_BACKEND, CUSTOM_BACKEND],
                            value=default_backend,
                            label="生成模型",
                            scale=2,
                        )
                        checkpoint = gr.Textbox(
                            value=checkpoint_value,
                            label="模型检查点",
                            scale=4,
                        )
                        device = gr.Dropdown(
                            choices=["auto", "cpu", "cuda"],
                            value="auto",
                            label="运行设备",
                            scale=1,
                        )
                    candidates = gr.JSON(label="当前词元候选（仅自训练 TinyGPT）")

            with gr.Tab("训练模型"):
                gr.Markdown("## 训练自定义模型", elem_classes=["section-title"])
                corpus = gr.File(
                    label="文本语料库",
                    file_types=[".txt"],
                    type="filepath",
                )
                with gr.Row():
                    run_name = gr.Textbox(value="my_story_model", label="训练任务名称")
                    max_steps = gr.Slider(1, 500, value=100, step=1, label="训练步数")
                    train_device = gr.Dropdown(
                        choices=["auto", "cpu", "cuda"],
                        value="auto",
                        label="运行设备",
                    )
                with gr.Accordion("模型设置", open=False):
                    with gr.Row():
                        train_seq_len = gr.Slider(
                            16, 256, value=64, step=8, label="序列长度"
                        )
                        hidden_size = gr.Dropdown(
                            choices=[32, 64, 128, 256],
                            value=64,
                            label="隐藏层维度",
                        )
                        num_layers = gr.Slider(1, 6, value=2, step=1, label="网络层数")
                        num_heads = gr.Dropdown(
                            choices=[1, 2, 4, 8],
                            value=4,
                            label="注意力头数",
                        )
                    with gr.Row():
                        dropout = gr.Slider(
                            0.0, 0.5, value=0.0, step=0.05, label="随机失活率"
                        )
                        batch_size = gr.Dropdown(
                            choices=[1, 2, 4, 8, 16, 32],
                            value=8,
                            label="批次大小",
                        )
                        learning_rate = gr.Number(value=0.001, label="学习率")
                        train_seed = gr.Number(value=42, precision=0, label="随机种子")
                train_button = gr.Button("开始训练", variant="primary")
                training_log = gr.Textbox(label="训练日志", lines=14)
                trained_checkpoint = gr.Textbox(label="最新模型检查点")
                with gr.Row():
                    training_curve = gr.Plot(label="损失曲线")
                    training_metrics = gr.JSON(label="最终训练指标")

            with gr.Tab("模型信息"):
                gr.Markdown("## 模型详情", elem_classes=["section-title"])
                with gr.Row():
                    inspect_checkpoint_path = gr.Textbox(
                        value=checkpoint_value,
                        label="模型检查点",
                        scale=4,
                    )
                    inspect_device = gr.Dropdown(
                        choices=["auto", "cpu", "cuda"],
                        value="auto",
                        label="运行设备",
                        scale=1,
                    )
                    inspect_button = gr.Button("加载详情", variant="primary", scale=1)
                checkpoint_summary = gr.Code(label="检查点元数据", language="json")

        generate_event = generate_button.click(
            fn=show_generation_loading,
            inputs=[],
            outputs=[generated_text, candidates, loading_panel],
            api_name=False,
        )
        generate_event.then(
            fn=generate_from_ui,
            inputs=[
                generation_backend,
                checkpoint,
                prompt,
                max_new_tokens,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                greedy,
                seed,
                device,
            ],
            outputs=[generated_text, candidates, loading_panel],
            api_name="generate_from_ui",
        )
        clear_button.click(
            fn=lambda: (
                "",
                gr.update(value="", visible=True),
                [],
                gr.update(visible=False),
            ),
            inputs=[],
            outputs=[prompt, generated_text, candidates, loading_panel],
            api_name=False,
        )
        train_button.click(
            fn=train_from_ui,
            inputs=[
                corpus,
                run_name,
                train_seq_len,
                hidden_size,
                num_layers,
                num_heads,
                dropout,
                batch_size,
                learning_rate,
                max_steps,
                train_seed,
                train_device,
            ],
            outputs=[
                training_log,
                trained_checkpoint,
                training_curve,
                training_metrics,
            ],
            api_name="train_from_ui",
        ).then(
            fn=lambda value: (value, value),
            inputs=[trained_checkpoint],
            outputs=[checkpoint, inspect_checkpoint_path],
        )
        inspect_button.click(
            fn=inspect_checkpoint,
            inputs=[inspect_checkpoint_path, inspect_device],
            outputs=[checkpoint_summary],
            api_name="inspect_checkpoint",
        )
    return demo


def chinese_i18n() -> gr.I18n:
    """Use Chinese translations for framework-owned controls."""

    translations = {
        "common.built_with_gradio": "使用 Gradio 构建",
        "common.or": "或",
        "common.settings": "设置",
        "common.logo": "标志",
        "errors.use_via_api": "通过 API 使用",
        "errors.use_via_api_or_mcp": "通过 API 或 MCP 使用",
        "file.uploading": "正在上传……",
        "upload_text.click_to_upload": "点击上传",
        "upload_text.drop_file": "将文件拖放到这里",
    }
    return gr.I18n(en=translations, **{"zh-CN": translations, "zh-TW": translations})
