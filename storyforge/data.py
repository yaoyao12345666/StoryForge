"""Corpus preparation and causal language-model datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from storyforge.tokenizer import CharacterTokenizer

IGNORE_INDEX = -100


def clean_text(text: str) -> str:
    """Normalize line endings and remove unsupported control characters."""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [line.rstrip() for line in normalized.split("\n")]
    cleaned = "\n".join(lines).strip()
    if not cleaned:
        raise ValueError("The corpus is empty after cleaning.")
    return cleaned


def load_corpus(path: str | Path) -> str:
    """Read and clean a UTF-8 text corpus."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Corpus file does not exist: {source}")
    return clean_text(source.read_text(encoding="utf-8"))


def split_text(text: str, validation_fraction: float) -> tuple[str, str]:
    """Split a corpus contiguously into training and validation text."""

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if len(text) < 4:
        raise ValueError("The corpus must contain at least four characters.")

    validation_size = max(1, round(len(text) * validation_fraction))
    validation_size = min(validation_size, len(text) - 2)
    split_index = len(text) - validation_size
    return text[:split_index], text[split_index:]


class CausalSequenceDataset(Dataset[dict[str, torch.Tensor]]):
    """Create fixed-length input and explicitly shifted label sequences."""

    def __init__(
        self,
        token_ids: list[int],
        *,
        seq_len: int,
        pad_id: int,
        stride: int | None = None,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2.")
        if len(token_ids) < 2:
            raise ValueError("At least two token IDs are required.")

        self.token_ids = tuple(int(token_id) for token_id in token_ids)
        self.seq_len = seq_len
        self.pad_id = pad_id
        self.stride = stride or seq_len
        self.ignore_index = ignore_index
        if self.stride <= 0:
            raise ValueError("stride must be positive.")

        self._starts = tuple(range(0, len(self.token_ids) - 1, self.stride))

    def __len__(self) -> int:
        return len(self._starts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = self._starts[index]
        window = list(self.token_ids[start : start + self.seq_len + 1])
        real_length = len(window)
        window.extend([self.pad_id] * (self.seq_len + 1 - real_length))

        input_ids = torch.tensor(window[:-1], dtype=torch.long)
        labels = torch.tensor(window[1:], dtype=torch.long)
        valid_targets = max(0, real_length - 1)
        if valid_targets < self.seq_len:
            labels[valid_targets:] = self.ignore_index
        attention_mask = input_ids.ne(self.pad_id)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }


@dataclass(frozen=True, slots=True)
class CorpusBundle:
    """Prepared tokenizer, text splits, and causal datasets."""

    tokenizer: CharacterTokenizer
    train_text: str
    validation_text: str
    train_dataset: CausalSequenceDataset
    validation_dataset: CausalSequenceDataset


def build_corpus_bundle(
    text: str,
    *,
    seq_len: int,
    validation_fraction: float,
) -> CorpusBundle:
    """Clean and split text, then create a shared tokenizer and datasets."""

    cleaned = clean_text(text)
    train_text, validation_text = split_text(cleaned, validation_fraction)
    tokenizer = CharacterTokenizer.build(cleaned)

    train_ids = tokenizer.encode(train_text, add_bos=True, add_eos=True)
    validation_ids = tokenizer.encode(validation_text, add_bos=True, add_eos=True)
    train_dataset = CausalSequenceDataset(
        train_ids,
        seq_len=seq_len,
        pad_id=tokenizer.pad_id,
    )
    validation_dataset = CausalSequenceDataset(
        validation_ids,
        seq_len=seq_len,
        pad_id=tokenizer.pad_id,
    )
    return CorpusBundle(
        tokenizer=tokenizer,
        train_text=train_text,
        validation_text=validation_text,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
    )
