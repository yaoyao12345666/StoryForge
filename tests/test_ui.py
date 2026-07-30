from storyforge.quality_generation import trim_to_complete_sentence
from storyforge.ui import build_demo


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
