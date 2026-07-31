"""Run the complete StoryForge smoke workflow with one command."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = PROJECT_ROOT / "outputs" / "demo_smoke" / "latest.pt"


def run(command: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    print(f"\n> {' '.join(command)}")
    return subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
        text=True,
        capture_output=capture,
    )


def main() -> None:
    python = sys.executable
    run(
        [
            python,
            "scripts/train.py",
            "--config",
            "configs/demo_smoke.yaml",
            "--log-interval",
            "10",
        ]
    )
    generation = run(
        [
            python,
            "scripts/generate.py",
            "--checkpoint",
            str(CHECKPOINT),
            "--prompt",
            "At the",
            "--max-new-tokens",
            "40",
            "--top-k",
            "8",
            "--top-p",
            "0.9",
            "--seed",
            "42",
        ],
        capture=True,
    )
    print(generation.stdout.rstrip())

    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    summary = {
        "checkpoint": str(CHECKPOINT),
        "step": payload["step"],
        "metrics": payload.get("metrics", {}),
        "environment": payload.get("environment", {}),
    }
    print("\nCheckpoint summary:")
    print(json.dumps(summary, indent=2))
    print("\nStoryForge smoke workflow completed successfully.")


if __name__ == "__main__":
    main()
