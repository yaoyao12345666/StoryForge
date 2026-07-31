# TinyStories-28M Model Provenance

- Repository: `roneneldan/TinyStories-28M`
- Source: https://huggingface.co/roneneldan/TinyStories-28M
- Architecture: GPT-Neo causal language model
- Local weight file: `pytorch_model.bin`
- Local weight size: 241,547,069 bytes
- Local SHA-256: `8DDD260F51B439744C8CC785B5516327D4BF32E31CCBFA9009BFADF12557FCF5`
- Retrieved: 2026-07-29

StoryForge uses this model as the default high-quality generation backend.
The locally trained character-level TinyGPT checkpoints remain available as
an alternative backend for training experiments and inspection.

At retrieval time the official repository did not publish safetensors weights.
The resource downloader therefore uses the upstream `pytorch_model.bin`
fallback after checking the repository file list.
