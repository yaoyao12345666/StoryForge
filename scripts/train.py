"""Command-line entry point for StoryForge training."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from storyforge.checkpoint import load_checkpoint, tokenizer_from_checkpoint
from storyforge.config import load_config
from storyforge.data import build_corpus_bundle, load_corpus
from storyforge.model import TinyGPT
from storyforge.runtime import resolve_device, seed_everything
from storyforge.trainer import Trainer, create_dataloader, format_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a StoryForge TinyGPT model.")
    parser.add_argument("--config", type=Path, required=True, help="Path to a YAML config.")
    parser.add_argument("--resume", type=Path, help="Checkpoint to resume from.")
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Print every N training steps; validation steps are always printed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.log_interval <= 0:
        raise ValueError("--log-interval must be positive.")
    config = load_config(args.config)
    seed_everything(config.train.seed)
    device = resolve_device(config.train.device)

    corpus = load_corpus(config.data.path)
    bundle = build_corpus_bundle(
        corpus,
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
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.learning_rate,
    )
    start_step = 0
    if args.resume is not None:
        payload = load_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            map_location=device,
            restore_rng=True,
        )
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = config.train.learning_rate
        restored_tokenizer = tokenizer_from_checkpoint(payload)
        if restored_tokenizer.tokens != bundle.tokenizer.tokens:
            raise ValueError("The checkpoint tokenizer does not match the configured corpus.")
        start_step = int(payload["step"])
        print(f"Resuming from step {start_step}: {args.resume}")

    train_loader = create_dataloader(
        bundle.train_dataset,
        batch_size=config.train.batch_size,
        shuffle=True,
        seed=config.train.seed,
    )
    validation_loader = create_dataloader(
        bundle.validation_dataset,
        batch_size=config.train.batch_size,
        shuffle=False,
        seed=config.train.seed,
    )
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        validation_loader=validation_loader,
        config=config,
        tokenizer=bundle.tokenizer,
        device=device,
    )

    config.train.output_dir.mkdir(parents=True, exist_ok=True)
    bundle.tokenizer.save(config.train.output_dir / "tokenizer.json")
    print(
        f"Training on {device.type} with {model.num_parameters():,} parameters "
        f"and vocabulary size {bundle.tokenizer.vocab_size}."
    )
    def report(metrics) -> None:
        if (
            metrics.step == 1
            or metrics.step % args.log_interval == 0
            or metrics.validation_loss is not None
        ):
            print(format_metrics(metrics))

    history = trainer.train(start_step=start_step, progress_callback=report)
    if not history:
        print(f"Checkpoint step {start_step} already reached max_steps.")
        return
    print(f"Training complete. Latest checkpoint: {config.train.output_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
