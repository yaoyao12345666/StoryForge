"""Autoregressive text generation and sampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from storyforge.checkpoint import load_checkpoint, read_checkpoint, tokenizer_from_checkpoint
from storyforge.model import TinyGPT
from storyforge.tokenizer import CharacterTokenizer


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """Text generation controls."""

    max_new_tokens: int = 100
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None
    repetition_penalty: float = 1.0
    greedy: bool = False
    seed: int = 42
    candidate_count: int = 5

    def validate(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be greater than zero.")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be positive when provided.")
        if self.top_p is not None and not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in the range (0, 1].")
        if self.repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be at least 1.0.")
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        if self.candidate_count <= 0:
            raise ValueError("candidate_count must be positive.")


@dataclass(frozen=True, slots=True)
class TokenCandidate:
    """One possible next token and its probability."""

    token_id: int
    token: str
    probability: float


@dataclass(frozen=True, slots=True)
class GenerationStep:
    """One generated token plus the model's leading candidates."""

    token_id: int
    token: str
    probability: float
    candidates: tuple[TokenCandidate, ...]


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Complete generated text and per-token observations."""

    text: str
    token_ids: tuple[int, ...]
    steps: tuple[GenerationStep, ...]


def apply_repetition_penalty(
    logits: torch.Tensor,
    generated_ids: list[int],
    penalty: float,
) -> torch.Tensor:
    """Apply the standard sign-aware repetition penalty in place on a clone."""

    if penalty < 1.0:
        raise ValueError("penalty must be at least 1.0.")
    adjusted = logits.clone()
    if penalty == 1.0:
        return adjusted
    for token_id in set(generated_ids):
        value = adjusted[token_id]
        adjusted[token_id] = value * penalty if value < 0 else value / penalty
    return adjusted


def filter_logits(
    logits: torch.Tensor,
    *,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Mask logits outside top-k and nucleus sampling candidate sets."""

    if logits.ndim != 1:
        raise ValueError("logits must be one-dimensional.")
    filtered = logits.clone()

    if top_k is not None:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        top_k = min(top_k, filtered.numel())
        threshold = torch.topk(filtered, top_k).values[-1]
        filtered[filtered < threshold] = float("-inf")

    if top_p is not None:
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in the range (0, 1].")
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True)
        sorted_probabilities = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probabilities, dim=-1)
        remove = cumulative > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        filtered[sorted_indices[remove]] = float("-inf")

    return filtered


def sample_token(
    logits: torch.Tensor,
    *,
    config: SamplingConfig,
    generator: torch.Generator,
) -> tuple[int, torch.Tensor]:
    """Choose one token and return the probability distribution used."""

    config.validate()
    scaled = logits / config.temperature
    filtered = filter_logits(scaled, top_k=config.top_k, top_p=config.top_p)
    probabilities = torch.softmax(filtered, dim=-1)
    if config.greedy:
        token_id = int(torch.argmax(probabilities))
    else:
        token_id = int(torch.multinomial(probabilities, 1, generator=generator))
    return token_id, probabilities


@torch.no_grad()
def generate(
    model: TinyGPT,
    tokenizer: CharacterTokenizer,
    prompt: str,
    *,
    config: SamplingConfig,
    device: torch.device,
) -> GenerationResult:
    """Generate text autoregressively while recording token probabilities."""

    config.validate()
    model.eval()
    model.to(device)

    prompt_ids = tokenizer.encode(prompt, add_bos=True)
    generated_ids = list(prompt_ids)
    generator = torch.Generator(device=device.type)
    generator.manual_seed(config.seed)
    steps: list[GenerationStep] = []

    for _ in range(config.max_new_tokens):
        context = generated_ids[-model.max_seq_len :]
        input_ids = torch.tensor([context], dtype=torch.long, device=device)
        output = model(input_ids)
        logits = output.logits[0, -1]
        logits = apply_repetition_penalty(
            logits,
            generated_ids,
            config.repetition_penalty,
        )
        token_id, probabilities = sample_token(
            logits,
            config=config,
            generator=generator,
        )

        candidate_count = min(config.candidate_count, tokenizer.vocab_size)
        values, indices = torch.topk(probabilities, candidate_count)
        candidates = tuple(
            TokenCandidate(
                token_id=int(candidate_id),
                token=tokenizer.id_to_token(int(candidate_id)),
                probability=float(probability),
            )
            for probability, candidate_id in zip(values, indices, strict=True)
        )
        step = GenerationStep(
            token_id=token_id,
            token=tokenizer.id_to_token(token_id),
            probability=float(probabilities[token_id]),
            candidates=candidates,
        )
        steps.append(step)
        generated_ids.append(token_id)
        if token_id == tokenizer.eos_id:
            break

    return GenerationResult(
        text=tokenizer.decode(generated_ids),
        token_ids=tuple(generated_ids),
        steps=tuple(steps),
    )


def load_generation_components(
    checkpoint_path: str | Path,
    *,
    device: torch.device,
) -> tuple[TinyGPT, CharacterTokenizer, dict]:
    """Build a TinyGPT and tokenizer from a StoryForge checkpoint."""

    payload = read_checkpoint(checkpoint_path, map_location=device)
    tokenizer = tokenizer_from_checkpoint(payload)
    config = payload.get("config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint does not contain a valid configuration.")
    data_config = config.get("data")
    model_config = config.get("model")
    if not isinstance(data_config, dict) or not isinstance(model_config, dict):
        raise ValueError("Checkpoint configuration is incomplete.")

    model = TinyGPT(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=int(data_config["seq_len"]),
        hidden_size=int(model_config["hidden_size"]),
        num_layers=int(model_config["num_layers"]),
        num_heads=int(model_config["num_heads"]),
        dropout=float(model_config["dropout"]),
        pad_id=tokenizer.pad_id,
    )
    load_checkpoint(checkpoint_path, model=model, map_location=device)
    model.to(device)
    model.eval()
    return model, tokenizer, payload

