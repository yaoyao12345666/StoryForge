import torch

from storyforge.data import IGNORE_INDEX, CausalSequenceDataset, build_corpus_bundle, clean_text


def test_clean_text_normalizes_line_endings_and_trailing_space() -> None:
    raw = "First line.  \r\nSecond line.\x00\r\n"

    assert clean_text(raw) == "First line.\nSecond line."


def test_dataset_uses_explicit_next_token_shift() -> None:
    dataset = CausalSequenceDataset(
        [1, 4, 5, 2],
        seq_len=3,
        pad_id=0,
    )

    sample = dataset[0]

    assert torch.equal(sample["input_ids"], torch.tensor([1, 4, 5]))
    assert torch.equal(sample["labels"], torch.tensor([4, 5, 2]))
    assert torch.equal(sample["attention_mask"], torch.tensor([True, True, True]))


def test_padding_targets_are_ignored() -> None:
    dataset = CausalSequenceDataset(
        [1, 7, 2],
        seq_len=5,
        pad_id=0,
    )

    sample = dataset[0]

    assert torch.equal(sample["input_ids"], torch.tensor([1, 7, 2, 0, 0]))
    assert torch.equal(
        sample["labels"],
        torch.tensor([7, 2, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]),
    )
    assert torch.equal(
        sample["attention_mask"],
        torch.tensor([True, True, True, False, False]),
    )


def test_corpus_bundle_uses_contiguous_non_overlapping_splits() -> None:
    text = "abcdefghijklmnopqrstuvwxyz"

    bundle = build_corpus_bundle(text, seq_len=4, validation_fraction=0.25)

    assert bundle.train_text + bundle.validation_text == text
    assert bundle.train_text[-1] != bundle.validation_text[0]
    assert bundle.tokenizer.decode(
        bundle.tokenizer.encode(text, add_bos=True, add_eos=True)
    ) == text
    assert len(bundle.train_dataset) > 0
    assert len(bundle.validation_dataset) > 0

