import torch

from storyforge.attention import CausalSelfAttention


def test_causal_attention_hides_future_positions() -> None:
    attention = CausalSelfAttention(
        hidden_size=8,
        num_heads=2,
        max_seq_len=4,
        dropout=0.0,
    )
    inputs = torch.randn(1, 4, 8)

    _, weights = attention(inputs, return_attention=True)

    assert weights is not None
    future_positions = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    assert torch.equal(weights[0, :, future_positions], torch.zeros(2, 6))


def test_future_input_does_not_change_past_output() -> None:
    torch.manual_seed(7)
    attention = CausalSelfAttention(
        hidden_size=8,
        num_heads=2,
        max_seq_len=4,
        dropout=0.0,
    )
    original = torch.randn(1, 4, 8)
    changed = original.clone()
    changed[:, 3, :] += 100.0

    original_output, _ = attention(original)
    changed_output, _ = attention(changed)

    assert torch.allclose(original_output[:, :3], changed_output[:, :3], atol=1e-6)

