"""Deterministic character-level tokenizer with JSON persistence."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any


class CharacterTokenizer:
    """Map individual characters to token IDs with stable special tokens."""

    PAD_TOKEN = "<pad>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    UNK_TOKEN = "<unk>"
    SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)

    def __init__(self, tokens: Sequence[str]) -> None:
        token_list = list(tokens)
        if token_list[: len(self.SPECIAL_TOKENS)] != list(self.SPECIAL_TOKENS):
            raise ValueError(
                "The vocabulary must begin with <pad>, <bos>, <eos>, and <unk>."
            )
        if len(token_list) != len(set(token_list)):
            raise ValueError("The vocabulary contains duplicate tokens.")

        self._id_to_token = tuple(token_list)
        self._token_to_id = {token: index for index, token in enumerate(token_list)}

    @classmethod
    def build(cls, text: str, *, min_frequency: int = 1) -> CharacterTokenizer:
        """Build a deterministic vocabulary from a text corpus."""

        if min_frequency <= 0:
            raise ValueError("min_frequency must be positive.")
        counts = Counter(text)
        characters = sorted(
            character
            for character, frequency in counts.items()
            if frequency >= min_frequency and character not in cls.SPECIAL_TOKENS
        )
        return cls([*cls.SPECIAL_TOKENS, *characters])

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_token)

    @property
    def pad_id(self) -> int:
        return self._token_to_id[self.PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self._token_to_id[self.BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self._token_to_id[self.EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self._token_to_id[self.UNK_TOKEN]

    @property
    def tokens(self) -> tuple[str, ...]:
        return self._id_to_token

    def token_to_id(self, token: str) -> int:
        return self._token_to_id.get(token, self.unk_id)

    def id_to_token(self, token_id: int) -> str:
        if not 0 <= token_id < self.vocab_size:
            raise ValueError(f"Token ID is outside the vocabulary: {token_id}")
        return self._id_to_token[token_id]

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode text, optionally adding sequence boundary tokens."""

        token_ids = [self.token_to_id(character) for character in text]
        if add_bos:
            token_ids.insert(0, self.bos_id)
        if add_eos:
            token_ids.append(self.eos_id)
        return token_ids

    def decode(
        self,
        token_ids: Iterable[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs into text."""

        pieces: list[str] = []
        for token_id in token_ids:
            token = self.id_to_token(int(token_id))
            if skip_special_tokens and token in self.SPECIAL_TOKENS:
                continue
            pieces.append(token)
        return "".join(pieces)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "character",
            "version": 1,
            "tokens": list(self.tokens),
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> CharacterTokenizer:
        if values.get("type") != "character":
            raise ValueError("Unsupported tokenizer type.")
        if values.get("version") != 1:
            raise ValueError("Unsupported tokenizer version.")
        tokens = values.get("tokens")
        if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
            raise ValueError("Tokenizer tokens must be a list of strings.")
        return cls(tokens)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> CharacterTokenizer:
        source = Path(path)
        values = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Tokenizer file must contain a JSON object.")
        return cls.from_dict(values)

