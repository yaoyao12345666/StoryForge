"""Runtime helpers for deterministic experiments and device selection."""

from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python and PyTorch random number generators."""

    if seed < 0:
        raise ValueError("seed must be non-negative.")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(deterministic)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic


def resolve_device(requested: str) -> torch.device:
    """Resolve an explicit or automatic PyTorch device request."""

    normalized = requested.lower()
    if normalized == "auto":
        normalized = "cuda" if torch.cuda.is_available() else "cpu"
    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but PyTorch cannot access a CUDA device. "
            "Use train.device='cpu' or install a CUDA-enabled PyTorch build."
        )
    if normalized != "cpu" and normalized != "cuda":
        raise ValueError("requested device must be one of: auto, cpu, cuda.")
    return torch.device(normalized)


def collect_environment(project_root: str | Path | None = None) -> dict[str, Any]:
    """Collect compact environment metadata for checkpoints and run records."""

    metadata: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    }
    if torch.cuda.is_available():
        metadata["cuda_device_name"] = torch.cuda.get_device_name(0)
    if project_root is not None:
        metadata["git_commit"] = _git_commit(Path(project_root))
    return metadata


def _git_commit(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None
