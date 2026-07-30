"""Training and validation loops."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from storyforge.checkpoint import read_checkpoint, save_checkpoint
from storyforge.config import StoryForgeConfig
from storyforge.data import IGNORE_INDEX
from storyforge.runtime import collect_environment
from storyforge.tokenizer import CharacterTokenizer


@dataclass(frozen=True, slots=True)
class StepMetrics:
    """Metrics produced by one optimizer step."""

    step: int
    train_loss: float
    gradient_norm: float
    tokens_per_second: float
    validation_loss: float | None = None


def create_dataloader(
    dataset: torch.utils.data.Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    """Create a deterministic single-process data loader."""

    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
        drop_last=False,
    )


class Trainer:
    """Own optimization, validation, metrics, and checkpoint persistence."""

    def __init__(
        self,
        *,
        model: nn.Module,
        optimizer: Optimizer,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        config: StoryForgeConfig,
        tokenizer: CharacterTokenizer,
        device: torch.device,
        enable_tensorboard: bool = True,
        enable_checkpointing: bool = True,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.config = config
        self.tokenizer = tokenizer
        self.device = device
        self.amp_enabled = device.type == "cuda"
        self.output_dir = config.train.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.environment = collect_environment(config.project_root)
        self.enable_checkpointing = enable_checkpointing
        self.best_validation_loss = self._load_best_validation_loss()
        self.writer = (
            SummaryWriter(self.output_dir / "tensorboard")
            if enable_tensorboard
            else None
        )

    def _load_best_validation_loss(self) -> float:
        if not self.enable_checkpointing:
            return float("inf")
        best_path = self.output_dir / "best.pt"
        if not best_path.is_file():
            return float("inf")
        try:
            payload = read_checkpoint(best_path)
            value = payload.get("metrics", {}).get("validation_loss")
            return float(value) if value is not None else float("inf")
        except (FileNotFoundError, TypeError, ValueError):
            return float("inf")

    def _infinite_batches(self) -> Iterator[dict[str, torch.Tensor]]:
        while True:
            yield from self.train_loader

    def _move_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            name: tensor.to(self.device, non_blocking=self.device.type == "cuda")
            for name, tensor in batch.items()
        }

    def train(
        self,
        *,
        start_step: int = 0,
        progress_callback: Callable[[StepMetrics], None] | None = None,
        save_final: bool = True,
    ) -> list[StepMetrics]:
        """Train until the configured absolute maximum step."""

        history: list[StepMetrics] = []
        batches = self._infinite_batches()
        try:
            for step in range(start_step + 1, self.config.train.max_steps + 1):
                metrics = self._optimization_step(step, batches)
                validation_loss = None
                if step % self.config.train.eval_interval == 0:
                    validation_loss = self.evaluate()
                metrics = StepMetrics(
                    step=metrics.step,
                    train_loss=metrics.train_loss,
                    gradient_norm=metrics.gradient_norm,
                    tokens_per_second=metrics.tokens_per_second,
                    validation_loss=validation_loss,
                )
                history.append(metrics)
                self._write_metrics(metrics)
                if progress_callback is not None:
                    progress_callback(metrics)

                if (
                    self.enable_checkpointing
                    and validation_loss is not None
                    and validation_loss < self.best_validation_loss
                ):
                    self.best_validation_loss = validation_loss
                    self._save(step, metrics, self.output_dir / "best.pt")

                if (
                    self.enable_checkpointing
                    and step % self.config.train.checkpoint_interval == 0
                ):
                    self._save(step, metrics, self.output_dir / f"step_{step:06d}.pt")

            if self.enable_checkpointing and save_final and history:
                self._save(history[-1].step, history[-1], self.output_dir / "latest.pt")
        finally:
            if self.writer is not None:
                self.writer.flush()
                self.writer.close()
        return history

    def _optimization_step(
        self,
        step: int,
        batches: Iterator[dict[str, torch.Tensor]],
    ) -> StepMetrics:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        started_at = time.perf_counter()
        accumulated_loss = 0.0
        valid_tokens = 0

        for _ in range(self.config.train.grad_accum_steps):
            batch = self._move_batch(next(batches))
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.amp_enabled,
            ):
                output = self.model(
                    batch["input_ids"],
                    labels=batch["labels"],
                    attention_mask=batch["attention_mask"],
                )
            if output.loss is None or not torch.isfinite(output.loss):
                raise FloatingPointError(f"Non-finite loss detected at step {step}.")
            scaled_loss = output.loss / self.config.train.grad_accum_steps
            scaled_loss.backward()
            accumulated_loss += float(output.loss.detach())
            valid_tokens += int(batch["labels"].ne(IGNORE_INDEX).sum())

        self._validate_gradients(step)
        gradient_norm = nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.train.max_grad_norm,
        )
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"Non-finite gradient norm detected at step {step}.")
        self.optimizer.step()

        elapsed = max(time.perf_counter() - started_at, 1e-12)
        return StepMetrics(
            step=step,
            train_loss=accumulated_loss / self.config.train.grad_accum_steps,
            gradient_norm=float(gradient_norm),
            tokens_per_second=valid_tokens / elapsed,
        )

    def _validate_gradients(self, step: int) -> None:
        found_gradient = False
        for parameter in self.model.parameters():
            if parameter.grad is None:
                continue
            found_gradient = True
            if not torch.isfinite(parameter.grad).all():
                raise FloatingPointError(f"Non-finite gradient detected at step {step}.")
        if not found_gradient:
            raise RuntimeError(f"No gradients were produced at step {step}.")

    @torch.no_grad()
    def evaluate(self) -> float:
        """Evaluate mean validation loss over a bounded number of batches."""

        self.model.eval()
        losses: list[float] = []
        for batch_index, batch in enumerate(self.validation_loader):
            if batch_index >= self.config.train.eval_batches:
                break
            moved = self._move_batch(batch)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.amp_enabled,
            ):
                output = self.model(
                    moved["input_ids"],
                    labels=moved["labels"],
                    attention_mask=moved["attention_mask"],
                )
            if output.loss is None or not torch.isfinite(output.loss):
                raise FloatingPointError("Non-finite validation loss detected.")
            losses.append(float(output.loss))
        if not losses:
            raise RuntimeError("The validation loader produced no batches.")
        return sum(losses) / len(losses)

    def _write_metrics(self, metrics: StepMetrics) -> None:
        if self.writer is None:
            return
        self.writer.add_scalar("train/loss", metrics.train_loss, metrics.step)
        self.writer.add_scalar("train/gradient_norm", metrics.gradient_norm, metrics.step)
        self.writer.add_scalar(
            "train/tokens_per_second",
            metrics.tokens_per_second,
            metrics.step,
        )
        if metrics.validation_loss is not None:
            self.writer.add_scalar(
                "validation/loss",
                metrics.validation_loss,
                metrics.step,
            )

    def _save(self, step: int, metrics: StepMetrics, path: Path) -> None:
        metric_values = {
            name: value
            for name, value in asdict(metrics).items()
            if value is not None and name != "step"
        }
        save_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            step=step,
            tokenizer=self.tokenizer,
            config=self.config.to_dict(),
            environment=self.environment,
            metrics=metric_values,
        )


def format_metrics(metrics: StepMetrics) -> str:
    """Format one progress line for the training CLI."""

    validation = (
        f" validation_loss={metrics.validation_loss:.4f}"
        if metrics.validation_loss is not None
        else ""
    )
    return (
        f"step={metrics.step} train_loss={metrics.train_loss:.4f} "
        f"grad_norm={metrics.gradient_norm:.4f} "
        f"tokens_per_second={metrics.tokens_per_second:.1f}{validation}"
    )


def perplexity(loss: float) -> float:
    """Convert cross entropy to perplexity without overflowing."""

    return math.exp(min(loss, 20.0))
