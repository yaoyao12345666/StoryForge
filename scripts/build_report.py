"""Build auditable training summaries and curves from local run artifacts."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"
RUNS = {
    "TinyStories GPU": PROJECT_ROOT / "outputs" / "tinystories_gpu",
    "Tiny Shakespeare CPU": PROJECT_ROOT / "outputs" / "tiny_shakespeare_cpu",
}


def current_git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scalar_series(event_dir: Path, tag: str) -> list[tuple[int, float]]:
    accumulator = EventAccumulator(str(event_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    if tag not in accumulator.Tags().get("scalars", []):
        return []
    by_step = {event.step: float(event.value) for event in accumulator.Scalars(tag)}
    return sorted(by_step.items())


def portable_paths(value: Any) -> Any:
    """Replace project-local absolute paths with repository-relative paths."""

    if isinstance(value, dict):
        return {key: portable_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable_paths(item) for item in value]
    if isinstance(value, str):
        try:
            path = Path(value)
            if path.is_absolute():
                return path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            pass
    return value


def summarize_run(name: str, output_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    checkpoint_path = output_dir / "best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint for {name}: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    environment = dict(payload.get("environment", {}))
    checkpoint_git_commit = environment.pop("git_commit", None)
    series = {
        "train_loss": scalar_series(output_dir / "tensorboard", "train/loss"),
        "validation_loss": scalar_series(output_dir / "tensorboard", "validation/loss"),
    }
    summary = {
        "checkpoint": checkpoint_path.relative_to(PROJECT_ROOT).as_posix(),
        "checkpoint_sha256": sha256(checkpoint_path),
        "step": int(payload["step"]),
        "metrics": payload.get("metrics", {}),
        "environment": environment,
        "provenance": {
            "checkpoint_git_commit": checkpoint_git_commit,
            "checkpoint_predates_repository_history": checkpoint_git_commit is None,
        },
        "config": portable_paths(payload.get("config", {})),
        "recorded_points": {key: len(values) for key, values in series.items()},
    }
    return summary, series


def plot_curves(series_by_run: dict[str, dict[str, Any]]) -> None:
    figure, axes = plt.subplots(1, len(series_by_run), figsize=(12, 4.6), squeeze=False)
    for axis, (name, series) in zip(axes[0], series_by_run.items(), strict=True):
        for key, label, color in (
            ("train_loss", "Training loss", "#f97316"),
            ("validation_loss", "Validation loss", "#14b8a6"),
        ):
            points = series[key]
            if points:
                steps, values = zip(*points, strict=True)
                axis.plot(steps, values, label=label, color=color, linewidth=1.8)
        axis.set_title(name)
        axis.set_xlabel("Optimizer step")
        axis.set_ylabel("Cross-entropy loss")
        axis.grid(alpha=0.2)
        axis.legend()
    figure.suptitle("StoryForge verified training curves", fontsize=14, fontweight="bold")
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "training_curves.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, Any] = {}
    series_by_run: dict[str, dict[str, Any]] = {}
    for name, output_dir in RUNS.items():
        summaries[name], series_by_run[name] = summarize_run(name, output_dir)

    summary_path = REPORT_DIR / "run_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": "Local checkpoints and TensorBoard event files",
                "report_git_commit": current_git_commit(),
                "runs": summaries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    plot_curves(series_by_run)
    print(f"Wrote {summary_path}")
    print(f"Wrote {REPORT_DIR / 'training_curves.png'}")


if __name__ == "__main__":
    main()
