import torch
import torch.nn.functional as functional

from storyforge.data import IGNORE_INDEX
from storyforge.model import TinyGPT, causal_language_model_loss


def build_model() -> TinyGPT:
    return TinyGPT(
        vocab_size=12,
        max_seq_len=6,
        hidden_size=16,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        pad_id=0,
    )


def test_model_output_shape_and_attention_shape() -> None:
    model = build_model()
    input_ids = torch.tensor([[1, 4, 5, 2, 0, 0], [1, 6, 7, 8, 9, 2]])

    output = model(input_ids, return_attentions=True)

    assert output.logits.shape == (2, 6, 12)
    assert output.attentions is not None
    assert len(output.attentions) == 2
    assert output.attentions[0].shape == (2, 4, 6, 6)


def test_loss_matches_manual_cross_entropy_and_ignores_padding() -> None:
    logits = torch.tensor(
        [
            [
                [2.0, 0.0, -1.0],
                [0.0, 3.0, -2.0],
                [4.0, -1.0, 0.0],
            ]
        ]
    )
    labels = torch.tensor([[0, 1, IGNORE_INDEX]])

    actual = causal_language_model_loss(logits, labels)
    expected = functional.cross_entropy(logits[0, :2], labels[0, :2])

    assert torch.allclose(actual, expected)


def test_loss_is_finite_and_gradients_are_present() -> None:
    model = build_model()
    input_ids = torch.tensor([[1, 4, 5, 2, 0, 0]])
    labels = torch.tensor([[4, 5, 2, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]])

    output = model(input_ids, labels=labels)

    assert output.loss is not None
    assert torch.isfinite(output.loss)
    output.loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    assert any(gradient is not None for gradient in gradients)
    assert all(
        torch.isfinite(gradient).all()
        for gradient in gradients
        if gradient is not None
    )


def test_optimizer_step_changes_parameters() -> None:
    model = build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    input_ids = torch.tensor([[1, 4, 5, 2, 0, 0]])
    labels = torch.tensor([[4, 5, 2, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]])
    before = model.token_embedding.weight.detach().clone()

    output = model(input_ids, labels=labels)
    assert output.loss is not None
    output.loss.backward()
    optimizer.step()

    assert not torch.equal(before, model.token_embedding.weight.detach())

