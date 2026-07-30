"""Command-line entry point for StoryForge generation."""

from __future__ import annotations

import argparse
from pathlib import Path

from storyforge.generation import SamplingConfig, generate, load_generation_components
from storyforge.runtime import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text with StoryForge.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidate-count", type=int, default=5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, tokenizer, _ = load_generation_components(args.checkpoint, device=device)
    result = generate(
        model,
        tokenizer,
        args.prompt,
        config=SamplingConfig(
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            greedy=args.greedy,
            seed=args.seed,
            candidate_count=args.candidate_count,
        ),
        device=device,
    )

    print(result.text)
    if result.steps:
        print("\nLast-step token candidates:")
        for candidate in result.steps[-1].candidates:
            display = candidate.token.replace("\n", "\\n")
            print(f"  {display!r}: {candidate.probability:.4f}")


if __name__ == "__main__":
    main()
