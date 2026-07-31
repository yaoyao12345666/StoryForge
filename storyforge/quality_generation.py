"""High-quality story generation with the official TinyStories model."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUALITY_MODEL_PATH = PROJECT_ROOT / "models" / "tinystories-28m"
MIN_WEIGHT_BYTES = 1024 * 1024
SENTENCE_ENDINGS = frozenset(".!?")
CLOSING_QUOTES = frozenset("\"'")


def quality_model_is_ready(model_path: str | Path | None = None) -> bool:
    """Return whether the local model has configuration, weights, and tokenizer files."""

    path = Path(model_path) if model_path is not None else QUALITY_MODEL_PATH
    config_path = path / "config.json"
    weight_paths = [
        *path.glob("*.safetensors"),
        *path.glob("pytorch_model*.bin"),
    ]
    has_weights = (
        sum(weight_path.stat().st_size for weight_path in weight_paths)
        >= MIN_WEIGHT_BYTES
    )
    has_tokenizer_files = (
        (path / "tokenizer.json").is_file()
        and (path / "tokenizer.json").stat().st_size > 0
    ) or (
        (path / "vocab.json").is_file()
        and (path / "vocab.json").stat().st_size > 0
        and (path / "merges.txt").is_file()
        and (path / "merges.txt").stat().st_size > 0
    )
    if (
        not config_path.is_file()
        or config_path.stat().st_size == 0
        or not has_weights
        or not has_tokenizer_files
    ):
        return False

    try:
        AutoConfig.from_pretrained(path, local_files_only=True)
        AutoTokenizer.from_pretrained(path, local_files_only=True)
    except (KeyError, OSError, TypeError, ValueError):
        return False
    return True


def verify_quality_model_loadable(model_path: str | Path | None = None) -> None:
    """Load a downloaded model on CPU once to validate its serialized weights."""

    path = Path(model_path) if model_path is not None else QUALITY_MODEL_PATH
    if not quality_model_is_ready(path):
        raise RuntimeError(f"Model metadata or weight files are incomplete: {path}")
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.float32,
    )
    del model


def trim_to_complete_sentence(text: str, prompt: str, target_chars: int) -> str:
    """Finish at the first sentence boundary after the requested target."""

    cleaned = text.replace("\ufffd", '"').strip()
    minimum_end = min(len(cleaned), len(prompt) + max(1, target_chars))
    for index in range(minimum_end, len(cleaned)):
        if cleaned[index] not in SENTENCE_ENDINGS:
            continue
        end = index + 1
        while end < len(cleaned) and cleaned[end] in CLOSING_QUOTES:
            end += 1
        return cleaned[:end].rstrip()

    for index in range(len(cleaned) - 1, len(prompt) - 1, -1):
        if cleaned[index] in SENTENCE_ENDINGS:
            return cleaned[: index + 1].rstrip()
    return cleaned


@lru_cache(maxsize=2)
def load_quality_components(device_name: str) -> tuple[Any, Any, torch.device]:
    """Load and cache the official TinyStories model on one device."""

    if not quality_model_is_ready():
        raise FileNotFoundError(
            "The high-quality model is incomplete. Run "
            f"`python scripts/download_resources.py model` from {PROJECT_ROOT}."
        )
    device = torch.device(device_name)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        QUALITY_MODEL_PATH,
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        QUALITY_MODEL_PATH,
        local_files_only=True,
        dtype=dtype,
    )
    model.to(device)
    model.eval()
    return model, tokenizer, device


@torch.no_grad()
def generate_quality_story(
    prompt: str,
    *,
    target_chars: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    greedy: bool,
    seed: int,
    device_name: str,
) -> str:
    """Generate a coherent story and stop on a complete sentence."""

    model, tokenizer, device = load_quality_components(device_name)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    token_budget = min(640, max(96, int(target_chars * 0.35) + 64))
    generation_options: dict[str, Any] = {
        **inputs,
        "max_new_tokens": token_budget,
        "do_sample": not greedy,
        "repetition_penalty": repetition_penalty,
        "no_repeat_ngram_size": 3,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if not greedy:
        generation_options.update(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

    output_ids = model.generate(**generation_options)
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return trim_to_complete_sentence(text, prompt, target_chars)
