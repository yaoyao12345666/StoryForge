"""Download the optional public datasets and generation model."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

from storyforge.quality_generation import verify_quality_model_loadable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ("model", "tinystories", "shakespeare")
TINYSTORIES_SHA256 = "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d"
SHAKESPEARE_SHA256 = "a29d649defa42cc30feade39d794c74a4f54c23e7dac87b44ed9b9e3f20da95b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "resources",
        nargs="*",
        choices=RESOURCES,
        default=list(RESOURCES),
        help="Resources to download. The default downloads all resources.",
    )
    return parser.parse_args()


def verify_sha256(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != expected:
        path.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for {path}: expected {expected}, got {actual}")


def preferred_weight_patterns(repo_files: list[str]) -> tuple[list[str], str]:
    """Prefer safetensors weights when the upstream repository provides them."""

    if any(name.endswith(".safetensors") for name in repo_files):
        return ["*.safetensors", "model.safetensors.index.json"], "safetensors"
    return [
        "pytorch_model.bin",
        "pytorch_model-*.bin",
        "pytorch_model.bin.index.json",
    ], "PyTorch binary fallback"


def download_model() -> None:
    repo_id = "roneneldan/TinyStories-28M"
    destination = PROJECT_ROOT / "models" / "tinystories-28m"
    weight_patterns, weight_format = preferred_weight_patterns(list_repo_files(repo_id))
    snapshot_download(
        repo_id=repo_id,
        local_dir=destination,
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "merges.txt",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "vocab.json",
            *weight_patterns,
        ],
    )
    verify_quality_model_loadable(destination)
    print(f"Model ready ({weight_format}): {destination}")


def download_tinystories() -> None:
    cached_path = Path(
        hf_hub_download(
            repo_id="roneneldan/TinyStories",
            repo_type="dataset",
            filename="TinyStoriesV2-GPT4-valid.txt",
        )
    )
    destination = PROJECT_ROOT / "data" / "tinystories_gpt4_valid.txt"
    destination.write_bytes(cached_path.read_bytes())
    verify_sha256(destination, TINYSTORIES_SHA256)
    print(f"TinyStories corpus ready: {destination}")


def download_shakespeare() -> None:
    cached_path = Path(
        hf_hub_download(
            repo_id="karpathy/tiny_shakespeare",
            repo_type="dataset",
            filename="input.txt",
        )
    )
    destination = PROJECT_ROOT / "data" / "tiny_shakespeare.txt"
    destination.write_bytes(cached_path.read_bytes())
    verify_sha256(destination, SHAKESPEARE_SHA256)
    print(f"Tiny Shakespeare corpus ready: {destination}")


def main() -> None:
    args = parse_args()
    actions = {
        "model": download_model,
        "tinystories": download_tinystories,
        "shakespeare": download_shakespeare,
    }
    for resource in args.resources:
        actions[resource]()


if __name__ == "__main__":
    main()
