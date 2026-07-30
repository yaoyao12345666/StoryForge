from pathlib import Path

import pytest

from storyforge.tokenizer import CharacterTokenizer


def test_special_token_ids_are_stable() -> None:
    tokenizer = CharacterTokenizer.build("story")

    assert tokenizer.pad_id == 0
    assert tokenizer.bos_id == 1
    assert tokenizer.eos_id == 2
    assert tokenizer.unk_id == 3


def test_encode_decode_is_reversible() -> None:
    text = "A small story.\nA second line."
    tokenizer = CharacterTokenizer.build(text)

    encoded = tokenizer.encode(text, add_bos=True, add_eos=True)

    assert encoded[0] == tokenizer.bos_id
    assert encoded[-1] == tokenizer.eos_id
    assert tokenizer.decode(encoded) == text


def test_unknown_characters_use_unk_token() -> None:
    tokenizer = CharacterTokenizer.build("abc")

    assert tokenizer.encode("az") == [tokenizer.token_to_id("a"), tokenizer.unk_id]
    assert tokenizer.decode([tokenizer.unk_id], skip_special_tokens=False) == "<unk>"


def test_vocabulary_is_deterministic() -> None:
    first = CharacterTokenizer.build("cabba")
    second = CharacterTokenizer.build("abcab")

    assert first.tokens == second.tokens


def test_min_frequency_filters_rare_characters() -> None:
    tokenizer = CharacterTokenizer.build("aaab", min_frequency=2)

    assert tokenizer.token_to_id("a") != tokenizer.unk_id
    assert tokenizer.token_to_id("b") == tokenizer.unk_id


def test_save_and_load_preserve_encoding(tmp_path: Path) -> None:
    tokenizer = CharacterTokenizer.build("clockwork")
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)

    restored = CharacterTokenizer.load(path)

    assert restored.tokens == tokenizer.tokens
    assert restored.encode("work") == tokenizer.encode("work")


def test_invalid_token_id_is_rejected() -> None:
    tokenizer = CharacterTokenizer.build("abc")

    with pytest.raises(ValueError, match="outside"):
        tokenizer.id_to_token(tokenizer.vocab_size)

