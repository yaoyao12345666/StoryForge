"""Typed configuration loading and validation for StoryForge."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


def _require_keys(section: str, values: dict[str, Any], required: set[str]) -> None:
    missing = sorted(required - values.keys())
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"Missing required keys in '{section}': {joined}")


@dataclass(frozen=True, slots=True)
class DataConfig:
    """Corpus and sequence construction settings."""

    path: Path
    seq_len: int
    validation_fraction: float = 0.1

    def validate(self) -> None:
        if self.seq_len < 2:
            raise ValueError("data.seq_len must be at least 2.")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("data.validation_fraction must be between 0 and 1.")


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """TinyGPT architecture settings."""

    hidden_size: int
    num_layers: int
    num_heads: int
    dropout: float = 0.0

    def validate(self) -> None:
        if self.hidden_size <= 0:
            raise ValueError("model.hidden_size must be positive.")
        if self.num_layers <= 0:
            raise ValueError("model.num_layers must be positive.")
        if self.num_heads <= 0:
            raise ValueError("model.num_heads must be positive.")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("model.hidden_size must be divisible by model.num_heads.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("model.dropout must be in the range [0, 1).")


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Optimization, evaluation, checkpoint, and runtime settings."""

    batch_size: int
    learning_rate: float
    max_steps: int
    eval_interval: int
    eval_batches: int
    checkpoint_interval: int
    grad_accum_steps: int
    max_grad_norm: float
    seed: int
    device: str
    output_dir: Path

    def validate(self) -> None:
        positive_integers = {
            "batch_size": self.batch_size,
            "max_steps": self.max_steps,
            "eval_interval": self.eval_interval,
            "eval_batches": self.eval_batches,
            "checkpoint_interval": self.checkpoint_interval,
            "grad_accum_steps": self.grad_accum_steps,
        }
        for name, value in positive_integers.items():
            if value <= 0:
                raise ValueError(f"train.{name} must be positive.")
        if self.learning_rate <= 0.0:
            raise ValueError("train.learning_rate must be positive.")
        if self.max_grad_norm <= 0.0:
            raise ValueError("train.max_grad_norm must be positive.")
        if self.seed < 0:
            raise ValueError("train.seed must be non-negative.")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("train.device must be one of: auto, cpu, cuda.")


@dataclass(frozen=True, slots=True)
class StoryForgeConfig:
    """Complete StoryForge configuration."""

    data: DataConfig
    model: ModelConfig
    train: TrainConfig
    source_path: Path
    project_root: Path

    def validate(self) -> None:
        self.data.validate()
        self.model.validate()
        self.train.validate()

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        for section in ("data", "train"):
            for key, value in values[section].items():
                if isinstance(value, Path):
                    values[section][key] = str(value)
        values["source_path"] = str(self.source_path)
        values["project_root"] = str(self.project_root)
        return values


def _as_mapping(name: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section '{name}' must be a mapping.")
    return value


def load_config(path: str | Path) -> StoryForgeConfig:
    """Load, resolve, and validate a StoryForge YAML configuration."""

    source_path = Path(path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {source_path}")

    with source_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("The configuration root must be a mapping.")

    _require_keys("root", raw, {"data", "model", "train"})
    data_values = _as_mapping("data", raw["data"])
    model_values = _as_mapping("model", raw["model"])
    train_values = _as_mapping("train", raw["train"])

    _require_keys("data", data_values, {"path", "seq_len"})
    _require_keys(
        "model",
        model_values,
        {"hidden_size", "num_layers", "num_heads"},
    )
    _require_keys(
        "train",
        train_values,
        {
            "batch_size",
            "learning_rate",
            "max_steps",
            "eval_interval",
            "eval_batches",
            "checkpoint_interval",
            "grad_accum_steps",
            "max_grad_norm",
            "seed",
            "device",
            "output_dir",
        },
    )

    project_root = source_path.parent.parent
    data_path = Path(data_values["path"])
    output_dir = Path(train_values["output_dir"])
    if not data_path.is_absolute():
        data_path = project_root / data_path
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    config = StoryForgeConfig(
        data=DataConfig(
            path=data_path.resolve(),
            seq_len=int(data_values["seq_len"]),
            validation_fraction=float(data_values.get("validation_fraction", 0.1)),
        ),
        model=ModelConfig(
            hidden_size=int(model_values["hidden_size"]),
            num_layers=int(model_values["num_layers"]),
            num_heads=int(model_values["num_heads"]),
            dropout=float(model_values.get("dropout", 0.0)),
        ),
        train=TrainConfig(
            batch_size=int(train_values["batch_size"]),
            learning_rate=float(train_values["learning_rate"]),
            max_steps=int(train_values["max_steps"]),
            eval_interval=int(train_values["eval_interval"]),
            eval_batches=int(train_values["eval_batches"]),
            checkpoint_interval=int(train_values["checkpoint_interval"]),
            grad_accum_steps=int(train_values["grad_accum_steps"]),
            max_grad_norm=float(train_values["max_grad_norm"]),
            seed=int(train_values["seed"]),
            device=str(train_values["device"]).lower(),
            output_dir=output_dir.resolve(),
        ),
        source_path=source_path,
        project_root=project_root.resolve(),
    )
    config.validate()
    return config

