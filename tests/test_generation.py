import pytest
import torch

from storyforge.generation import SamplingConfig, filter_logits, generate, sample_token
from storyforge.model import TinyGPT
from storyforge.tokenizer import CharacterTokenizer


def build_components() -> tuple[TinyGPT, CharacterTokenizer]:
    tokenizer = CharacterTokenizer.build("a short story")
    model = TinyGPT(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=8,
        hidden_size=16,
        num_layers=1,
        num_heads=4,
        dropout=0.0,
        pad_id=tokenizer.pad_id,
    )
    return model, tokenizer


def test_temperature_must_be_positive() -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        SamplingConfig(temperature=0.0).validate()


def test_top_k_masks_tokens_outside_candidate_set() -> None:
    logits = torch.tensor([0.0, 1.0, 2.0, 3.0])

    filtered = filter_logits(logits, top_k=2)

    assert torch.isneginf(filtered[:2]).all()
    assert torch.isfinite(filtered[2:]).all()


def test_sampling_never_leaves_top_k_candidates() -> None:
    logits = torch.tensor([0.0, 1.0, 2.0, 3.0])
    config = SamplingConfig(top_k=2, seed=9)
    generator = torch.Generator().manual_seed(config.seed)

    samples = {
        sample_token(logits, config=config, generator=generator)[0]
        for _ in range(50)
    }

    assert samples <= {2, 3}


def test_fixed_seed_makes_generation_reproducible() -> None:
    torch.manual_seed(17)
    model, tokenizer = build_components()
    config = SamplingConfig(
        max_new_tokens=8,
        temperature=0.8,
        top_k=5,
        seed=123,
    )

    first = generate(
        model,
        tokenizer,
        "a",
        config=config,
        device=torch.device("cpu"),
    )
    second = generate(
        model,
        tokenizer,
        "a",
        config=config,
        device=torch.device("cpu"),
    )

    assert first.token_ids == second.token_ids
    assert first.text == second.text


def test_greedy_generation_records_candidates() -> None:
    model, tokenizer = build_components()

    result = generate(
        model,
        tokenizer,
        "a",
        config=SamplingConfig(max_new_tokens=2, greedy=True, candidate_count=3),
        device=torch.device("cpu"),
    )

    assert len(result.steps) >= 1
    assert len(result.steps[0].candidates) == 3
    assert result.steps[0].probability > 0.0

