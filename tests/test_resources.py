from scripts.download_resources import preferred_weight_patterns


def test_safetensors_weights_are_preferred_when_available() -> None:
    patterns, description = preferred_weight_patterns(
        ["config.json", "model.safetensors", "pytorch_model.bin"]
    )

    assert "*.safetensors" in patterns
    assert description == "safetensors"


def test_binary_weights_are_used_as_a_documented_fallback() -> None:
    patterns, description = preferred_weight_patterns(
        ["config.json", "pytorch_model.bin"]
    )

    assert "pytorch_model.bin" in patterns
    assert description == "PyTorch binary fallback"
