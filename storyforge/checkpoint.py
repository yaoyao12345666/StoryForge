"""Checkpoint persistence and resume support."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from storyforge.tokenizer import CharacterTokenizer


def capture_random_state() -> dict[str, Any]:
    """Capture Python and PyTorch random number generator states."""

    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_random_state(state: dict[str, Any]) -> None:
    """Restore Python and PyTorch random number generator states."""

    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([cuda_state.cpu() for cuda_state in state["cuda"]])


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    step: int,
    tokenizer: CharacterTokenizer,
    config: dict[str, Any],
    environment: dict[str, Any],
    metrics: dict[str, float] | None = None,
) -> Path:
    """Atomically save all state required to resume training."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    payload = {
        "format_version": 1,
        "step": int(step),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "tokenizer": tokenizer.to_dict(),
        "config": config,
        "environment": environment,
        "metrics": metrics or {},
        "random_state": capture_random_state(),
    }
    torch.save(payload, temporary)
    temporary.replace(destination)
    return destination


def read_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Read and minimally validate a StoryForge checkpoint."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {source}")
    payload = torch.load(source, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError("Unsupported or invalid StoryForge checkpoint.")
    return payload


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = False,
) -> dict[str, Any]:
    """Load model state and optional optimizer and random state."""

    payload = read_checkpoint(path, map_location=map_location)
    model.to(torch.device(map_location))
    model.load_state_dict(payload["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    if restore_rng:
        restore_random_state(payload["random_state"])
    return payload


def tokenizer_from_checkpoint(payload: dict[str, Any]) -> CharacterTokenizer:
    """Restore the tokenizer stored in a checkpoint payload."""

    tokenizer_values = payload.get("tokenizer")
    if not isinstance(tokenizer_values, dict):
        raise ValueError("Checkpoint does not contain a valid tokenizer.")
    return CharacterTokenizer.from_dict(tokenizer_values)
