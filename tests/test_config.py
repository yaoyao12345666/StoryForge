from pathlib import Path

import pytest
import torch

from storyforge.config import load_config
from storyforge.runtime import collect_environment, resolve_device, seed_everything

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_cpu_smoke_config_loads_and_resolves_paths() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "cpu_smoke.yaml")

    assert config.data.path == PROJECT_ROOT / "data" / "smoke_story.txt"
    assert config.train.output_dir == PROJECT_ROOT / "outputs" / "cpu_smoke"
    assert config.model.hidden_size == 64
    assert config.model.hidden_size % config.model.num_heads == 0
    assert config.train.device == "cpu"


def test_invalid_attention_dimensions_are_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(
        """
data:
  path: corpus.txt
  seq_len: 16
model:
  hidden_size: 63
  num_layers: 2
  num_heads: 4
train:
  batch_size: 2
  learning_rate: 0.001
  max_steps: 2
  eval_interval: 1
  eval_batches: 1
  checkpoint_interval: 1
  grad_accum_steps: 1
  max_grad_norm: 1.0
  seed: 1
  device: cpu
  output_dir: outputs
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="divisible"):
        load_config(config_path)


def test_seed_everything_reproduces_torch_values() -> None:
    seed_everything(123)
    first = torch.rand(4)
    seed_everything(123)
    second = torch.rand(4)

    assert torch.equal(first, second)


def test_cpu_device_resolution() -> None:
    assert resolve_device("cpu") == torch.device("cpu")


def test_environment_metadata_contains_core_versions() -> None:
    metadata = collect_environment(PROJECT_ROOT)

    assert metadata["python_version"]
    assert metadata["torch_version"]
    assert isinstance(metadata["cuda_available"], bool)
