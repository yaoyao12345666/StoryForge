import storyforge.ui as ui
from storyforge.quality_generation import (
    MIN_WEIGHT_BYTES,
    quality_model_is_ready,
    trim_to_complete_sentence,
    verify_quality_model_loadable,
)
from storyforge.ui import CUSTOM_BACKEND, _create_ui_run_dir, build_demo


def test_gradio_demo_builds_with_expected_api_endpoints() -> None:
    demo = build_demo()
    config = demo.get_config_file()
    dependencies = config["dependencies"]
    length_components = [
        component
        for component in config["components"]
        if component.get("props", {}).get("label") == "故事长度"
    ]

    assert len(dependencies) >= 3
    assert len(length_components) == 1
    assert length_components[0]["props"]["value"] == "280"
    assert any(item.get("api_name") == "generate_from_ui" for item in dependencies)
    assert any(item.get("api_name") == "train_from_ui" for item in dependencies)
    assert any(item.get("api_name") == "inspect_checkpoint" for item in dependencies)


def test_story_text_finishes_at_sentence_boundary_after_target() -> None:
    text = "Once upon a time, Lily was worried. Her friend helped her. A new sentence"

    result = trim_to_complete_sentence(text, "Once upon a time", target_chars=30)

    assert result == "Once upon a time, Lily was worried. Her friend helped her."


def test_quality_model_readiness_rejects_invalid_metadata(tmp_path) -> None:
    assert not quality_model_is_ready(tmp_path)

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pytorch_model.bin").write_bytes(b"w" * MIN_WEIGHT_BYTES)
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert not quality_model_is_ready(tmp_path)


def test_quality_model_readiness_loads_config_and_tokenizer(tmp_path, monkeypatch) -> None:
    (tmp_path / "config.json").write_text('{"model_type": "gpt_neo"}', encoding="utf-8")
    (tmp_path / "pytorch_model.bin").write_bytes(b"w" * MIN_WEIGHT_BYTES)
    (tmp_path / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    monkeypatch.setattr(
        "storyforge.quality_generation.AutoConfig.from_pretrained",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        "storyforge.quality_generation.AutoTokenizer.from_pretrained",
        lambda *_args, **_kwargs: object(),
    )

    assert quality_model_is_ready(tmp_path)


def test_quality_model_readiness_accepts_sharded_weights(tmp_path, monkeypatch) -> None:
    (tmp_path / "config.json").write_text('{"model_type": "gpt_neo"}', encoding="utf-8")
    shard_size = MIN_WEIGHT_BYTES // 2
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"a" * shard_size)
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"b" * shard_size)
    (tmp_path / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    monkeypatch.setattr(
        "storyforge.quality_generation.AutoConfig.from_pretrained",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        "storyforge.quality_generation.AutoTokenizer.from_pretrained",
        lambda *_args, **_kwargs: object(),
    )

    assert quality_model_is_ready(tmp_path)


def test_download_verification_deserializes_weights(tmp_path, monkeypatch) -> None:
    (tmp_path / "config.json").write_text('{"model_type": "gpt_neo"}', encoding="utf-8")
    (tmp_path / "pytorch_model.bin").write_bytes(b"w" * MIN_WEIGHT_BYTES)
    (tmp_path / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    monkeypatch.setattr(
        "storyforge.quality_generation.AutoConfig.from_pretrained",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        "storyforge.quality_generation.AutoTokenizer.from_pretrained",
        lambda *_args, **_kwargs: object(),
    )
    loaded_paths = []
    monkeypatch.setattr(
        "storyforge.quality_generation.AutoModelForCausalLM.from_pretrained",
        lambda path, **_kwargs: loaded_paths.append(path) or object(),
    )

    verify_quality_model_loadable(tmp_path)

    assert loaded_paths == [tmp_path]


def test_ui_run_directory_is_unique_for_repeated_names(tmp_path) -> None:
    first = _create_ui_run_dir("lesson demo", root=tmp_path, timestamp="20260730_120000")
    second = _create_ui_run_dir("lesson demo", root=tmp_path, timestamp="20260730_120000")

    assert first.name == "lesson_demo_20260730_120000"
    assert second.name == "lesson_demo_20260730_120000_2"


def test_demo_defaults_to_custom_backend_when_quality_model_is_missing(monkeypatch) -> None:
    monkeypatch.setattr(ui, "quality_model_is_ready", lambda: False)

    demo = build_demo()
    config = demo.get_config_file()
    backend_components = [
        component
        for component in config["components"]
        if component.get("props", {}).get("label") == "生成模型"
    ]

    assert len(backend_components) == 1
    assert backend_components[0]["props"]["value"] == CUSTOM_BACKEND
