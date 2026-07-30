import storyforge.ui as ui
from storyforge.quality_generation import quality_model_is_ready, trim_to_complete_sentence
from storyforge.ui import CUSTOM_BACKEND, build_demo


def test_gradio_demo_builds_with_expected_api_endpoints() -> None:
    demo = build_demo()
    config = demo.get_config_file()
    dependencies = config["dependencies"]

    assert len(dependencies) >= 3
    assert any(item.get("api_name") == "generate_from_ui" for item in dependencies)
    assert any(item.get("api_name") == "train_from_ui" for item in dependencies)
    assert any(item.get("api_name") == "inspect_checkpoint" for item in dependencies)


def test_story_text_finishes_at_sentence_boundary_after_target() -> None:
    text = "Once upon a time, Lily was worried. Her friend helped her. A new sentence"

    result = trim_to_complete_sentence(text, "Once upon a time", target_chars=30)

    assert result == "Once upon a time, Lily was worried. Her friend helped her."


def test_quality_model_readiness_requires_all_resource_types(tmp_path) -> None:
    assert not quality_model_is_ready(tmp_path)

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pytorch_model.bin").write_bytes(b"weights")
    assert not quality_model_is_ready(tmp_path)

    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert quality_model_is_ready(tmp_path)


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
