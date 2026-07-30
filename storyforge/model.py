"""TinyGPT model components."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import nn

from storyforge.attention import CausalSelfAttention
from storyforge.data import IGNORE_INDEX


@dataclass(slots=True)
class CausalLMOutput:
    """TinyGPT forward-pass outputs."""

    logits: torch.Tensor
    loss: torch.Tensor | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


def causal_language_model_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Compute next-token cross entropy for already shifted labels."""

    if logits.ndim != 3:
        raise ValueError("logits must have shape [batch, sequence, vocabulary].")
    if labels.shape != logits.shape[:2]:
        raise ValueError("labels must match the batch and sequence dimensions of logits.")
    return functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=ignore_index,
    )


class FeedForward(nn.Module):
    """Transformer feed-forward network."""

    def __init__(self, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size),
            nn.GELU(),
            nn.Linear(4 * hidden_size, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class TransformerBlock(nn.Module):
    """Pre-normalized Transformer block."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        max_seq_len: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(hidden_size)
        self.attention = CausalSelfAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )
        self.mlp_norm = nn.LayerNorm(hidden_size)
        self.mlp = FeedForward(hidden_size, dropout)

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attended, weights = self.attention(
            self.attention_norm(inputs),
            attention_mask=attention_mask,
            return_attention=return_attention,
        )
        hidden = inputs + attended
        hidden = hidden + self.mlp(self.mlp_norm(hidden))
        return hidden, weights


class TinyGPT(nn.Module):
    """A compact decoder-only Transformer language model."""

    def __init__(
        self,
        *,
        vocab_size: int,
        max_seq_len: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        pad_id: int,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive.")

        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.hidden_size = hidden_size
        self.pad_id = pad_id

        self.token_embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_id)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_size)
        self.embedding_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    max_seq_len=max_seq_len,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear | nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        return_attentions: bool = False,
    ) -> CausalLMOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence].")
        batch_size, sequence_length = input_ids.shape
        if sequence_length > self.max_seq_len:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds maximum {self.max_seq_len}."
            )
        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_id)

        positions = torch.arange(sequence_length, device=input_ids.device)
        positions = positions.unsqueeze(0).expand(batch_size, sequence_length)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        hidden = self.embedding_dropout(hidden)

        collected_attentions: list[torch.Tensor] = []
        for block in self.blocks:
            hidden, weights = block(
                hidden,
                attention_mask=attention_mask,
                return_attention=return_attentions,
            )
            if weights is not None:
                collected_attentions.append(weights)

        logits = self.lm_head(self.final_norm(hidden))
        loss = None
        if labels is not None:
            loss = causal_language_model_loss(logits, labels)

        attentions = tuple(collected_attentions) if return_attentions else None
        return CausalLMOutput(logits=logits, loss=loss, attentions=attentions)

    def num_parameters(self, *, trainable_only: bool = True) -> int:
        parameters = self.parameters()
        if trainable_only:
            return sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
        return sum(parameter.numel() for parameter in parameters)

