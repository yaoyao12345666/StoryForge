"""Causal self-attention layers."""

from __future__ import annotations

import math

import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with an explicit lower-triangular mask."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        max_seq_len: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads.")
        if max_seq_len < 1:
            raise ValueError("max_seq_len must be positive.")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        self.max_seq_len = max_seq_len

        self.qkv_projection = nn.Linear(hidden_size, 3 * hidden_size)
        self.output_projection = nn.Linear(hidden_size, hidden_size)
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer(
            "causal_mask",
            causal_mask.view(1, 1, max_seq_len, max_seq_len),
            persistent=False,
        )

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, sequence_length, hidden_size = inputs.shape
        if hidden_size != self.hidden_size:
            raise ValueError(
                f"Expected hidden size {self.hidden_size}, received {hidden_size}."
            )
        if sequence_length > self.max_seq_len:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds maximum {self.max_seq_len}."
            )

        qkv = self.qkv_projection(inputs)
        qkv = qkv.view(
            batch_size,
            sequence_length,
            3,
            self.num_heads,
            self.head_size,
        )
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        scores = query @ key.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_size)
        allowed = self.causal_mask[:, :, :sequence_length, :sequence_length]

        if attention_mask is not None:
            if attention_mask.shape != (batch_size, sequence_length):
                raise ValueError(
                    "attention_mask must have shape [batch_size, sequence_length]."
                )
            allowed = allowed & attention_mask[:, None, None, :].bool()

        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = self.attention_dropout(weights)

        attended = weights @ value
        attended = attended.transpose(1, 2).contiguous()
        attended = attended.view(batch_size, sequence_length, hidden_size)
        output = self.output_dropout(self.output_projection(attended))
        return output, weights if return_attention else None

