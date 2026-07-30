from dataclasses import replace
from pathlib import Path

import torch

from storyforge.config import load_config
from storyforge.data import build_corpus_bundle, load_corpus
from storyforge.model import TinyGPT
from storyforge.trainer import Trainer, create_dataloader

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_trainer_runs_one_finite_optimizer_step() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "cpu_smoke.yaml")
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
        device=torch.device("cpu"),
        enable_tensorboard=False,
        enable_checkpointing=False,
    )

    history = trainer.train(start_step=config.train.max_steps - 1, save_final=False)

    assert len(history) == 1
    assert torch.isfinite(torch.tensor(history[0].train_loss))
    assert history[0].tokens_per_second > 0.0


def test_trainer_saves_latest_and_best_checkpoints(tmp_path: Path) -> None:
    base_config = load_config(PROJECT_ROOT / "configs" / "cpu_smoke.yaml")
    config = replace(
        base_config,
        train=replace(
            base_config.train,
            max_steps=1,
            eval_interval=1,
            checkpoint_interval=10,
            output_dir=tmp_path,
        ),
    )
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
    trainer = Trainer(
        model=model,
        optimizer=torch.optim.AdamW(model.parameters(), lr=config.train.learning_rate),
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
        device=torch.device("cpu"),
        enable_tensorboard=False,
    )

    trainer.train()

    assert (tmp_path / "best.pt").is_file()
    assert (tmp_path / "latest.pt").is_file()
