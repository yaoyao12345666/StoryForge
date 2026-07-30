from pathlib import Path

import torch

from storyforge.checkpoint import load_checkpoint, save_checkpoint, tokenizer_from_checkpoint
from storyforge.model import TinyGPT
from storyforge.tokenizer import CharacterTokenizer


def build_model() -> TinyGPT:
    return TinyGPT(
        vocab_size=10,
        max_seq_len=4,
        hidden_size=8,
        num_layers=1,
        num_heads=2,
        dropout=0.0,
        pad_id=0,
    )


def test_checkpoint_round_trip_preserves_outputs(tmp_path: Path) -> None:
    torch.manual_seed(11)
    model = build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    tokenizer = CharacterTokenizer.build("story")
    input_ids = torch.tensor([[1, 4, 5, 2]])
    model.eval()
    expected = model(input_ids).logits.detach().clone()
    path = tmp_path / "checkpoint.pt"

    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        step=7,
        tokenizer=tokenizer,
        config={"name": "test"},
        environment={"python_version": "test"},
        metrics={"train_loss": 1.5},
    )

    restored_model = build_model()
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=0.001)
    payload = load_checkpoint(
        path,
        model=restored_model,
        optimizer=restored_optimizer,
    )
    restored_model.eval()
    actual = restored_model(input_ids).logits

    assert payload["step"] == 7
    assert torch.equal(actual, expected)
    assert tokenizer_from_checkpoint(payload).tokens == tokenizer.tokens


def test_checkpoint_rng_state_can_be_restored_after_device_mapping(
    tmp_path: Path,
) -> None:
    model = build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    input_ids = torch.tensor([[1, 4, 5, 2]])
    loss = model(input_ids, labels=input_ids).loss
    assert loss is not None
    loss.backward()
    optimizer.step()
    path = tmp_path / "rng.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        step=1,
        tokenizer=CharacterTokenizer.build("story"),
        config={},
        environment={},
    )

    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    restored_model = build_model()
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=0.001)
    load_checkpoint(
        path,
        model=restored_model,
        optimizer=restored_optimizer,
        map_location=target_device,
        restore_rng=True,
    )

    model_device = next(restored_model.parameters()).device
    assert model_device.type == target_device.type
    state_tensors = [
        value
        for state in restored_optimizer.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    ]
    assert state_tensors
    assert all(
        value.device == model_device
        for value in state_tensors
        if value.numel() > 1
    )

    restored_optimizer.zero_grad(set_to_none=True)
    moved_input_ids = input_ids.to(target_device)
    resumed_loss = restored_model(moved_input_ids, labels=moved_input_ids).loss
    assert resumed_loss is not None
    resumed_loss.backward()
    restored_optimizer.step()
