# StoryForge

StoryForge is a trainable and observable TinyGPT writing workshop. It will let a
user provide a text corpus, train a small autoregressive Transformer, inspect
training metrics, and generate text with configurable sampling strategies.

## Project Status

The core application is operational:

- Character-level tokenization with persistent vocabularies.
- Explicitly shifted causal language-model datasets.
- A decoder-only TinyGPT implemented with PyTorch.
- Training, validation, TensorBoard metrics, checkpoints, and resume support.
- Greedy, temperature, top-k, top-p, repetition-penalty, and seeded generation.
- A Gradio workspace for corpus training, text generation, token candidates,
  and checkpoint inspection.

## Planned User Flow

```text
Upload or select a text corpus
  -> clean and split the text
  -> build a character tokenizer
  -> configure TinyGPT
  -> train and validate
  -> inspect loss, gradients, and throughput
  -> enter a story prompt
  -> adjust sampling settings
  -> inspect generated text and token probabilities
```

## Repository Layout

```text
configs/       Training configurations
data/          Small local corpora for smoke tests
scripts/       Training, generation, and demo entry points
storyforge/    Importable application and model package
tests/         Unit and integration tests
assets/        Diagrams, plots, screenshots, and demo media
outputs/       Local checkpoints and generated artifacts (not committed)
```

## Quick Start

```powershell
git clone <your-repository-url>
Set-Location StoryForge

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

.\.venv\Scripts\python.exe scripts\download_resources.py model
.\.venv\Scripts\python.exe scripts\launch_demo.py --port 7862
```

Open `http://127.0.0.1:7862` to use the Chinese StoryForge workspace. The
resource downloader stores public model files locally; downloaded weights,
datasets, checkpoints, and run artifacts are intentionally excluded from Git.
For the exact course-delivery environment, install the verified direct versions
from `requirements-lock.txt` before installing the editable package:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

To verify the training and generation pipeline with the bundled smoke corpus:

```powershell
python scripts/train.py --config configs/cpu_smoke.yaml
python scripts/generate.py --checkpoint outputs/cpu_smoke/latest.pt --prompt "At three in the morning"
```

Download either optional training corpus before using its configuration:

```powershell
.\.venv\Scripts\python.exe scripts\download_resources.py shakespeare
.\.venv\Scripts\python.exe scripts\download_resources.py tinystories
```

The model downloader inspects the official repository and prefers safetensors
weights when available. TinyStories-28M currently publishes only
`pytorch_model.bin`, so the downloader uses that documented fallback. After
download, StoryForge loads the model once on CPU to verify that its
configuration, tokenizer, and serialized weights are all usable.

Run the complete smoke workflow with one command:

```powershell
.\.venv\Scripts\python.exe scripts\demo_smoke.py
```

The demo writes only to `outputs/demo_smoke/`, leaving the standard
`outputs/cpu_smoke/` run untouched.

Use `configs/cpu_quality.yaml` when the goal is a much lower training loss:

```powershell
python scripts/train.py --config configs/cpu_quality.yaml
python scripts/generate.py --checkpoint outputs/cpu_quality/latest.pt --prompt "At the"
```

Each run writes `latest.pt` for the final training state and `best.pt` for the
lowest observed validation loss.

For meaningful character-level generation, use the included Tiny Shakespeare
configuration:

```powershell
python scripts/train.py --config configs/tiny_shakespeare_cpu.yaml
python scripts/generate.py `
  --checkpoint outputs/tiny_shakespeare_cpu/best.pt `
  --prompt "ROMEO:" `
  --max-new-tokens 400 `
  --temperature 0.8 `
  --top-k 20 `
  --top-p 0.95
```

Dataset provenance and the verified SHA-256 digest are recorded in
`data/TINY_SHAKESPEARE_SOURCE.md`.

The verified CPU run trained an 818,560-parameter model for 2,400 steps. It
finished with training loss 1.8221 and validation loss 1.8289. Both
`latest.pt` and `best.pt` point to step 2,400 because validation loss was still
improving at the end of the run.

For a larger modern-story model on an NVIDIA GPU:

```powershell
python scripts/train.py --config configs/tinystories_gpu.yaml
python scripts/generate.py `
  --checkpoint outputs/tinystories_gpu/best.pt `
  --prompt "Once upon a time" `
  --max-new-tokens 500 `
  --temperature 0.8 `
  --top-k 30 `
  --top-p 0.95 `
  --device cuda
```

This configuration uses a 22.5 MB TinyStories text file, a six-layer TinyGPT,
a 256-character context, and CUDA bfloat16 autocast. Dataset provenance and
the verified SHA-256 digest are recorded in `data/TINYSTORIES_SOURCE.md`.

The verified RTX 5070 Laptop GPU run trained the 4,828,928-parameter model for
5,000 steps. Its validation loss improved from 0.8495 at step 4,500 to 0.8261
at step 5,000, while the final training loss was 0.9087. Both `best.pt` and
`latest.pt` point to step 5,000. Resume an interrupted run with:

```powershell
python scripts/train.py `
  --config configs/tinystories_gpu.yaml `
  --resume outputs/tinystories_gpu/best.pt
```

The Gradio Generate workspace defaults to the official
`roneneldan/TinyStories-28M` GPT-Neo model for more coherent user-facing
stories. It uses subword tokenization, repetition controls, and
sentence-boundary completion. Select `Custom TinyGPT` in Advanced settings to
generate from a locally trained StoryForge checkpoint instead. The downloaded
model provenance and local weight digest are recorded in
`models/tinystories-28m/SOURCE.md`.

The included smoke configuration writes its checkpoint to
`outputs/cpu_smoke/latest.pt`, so the verified local commands are:

```powershell
.\.venv\Scripts\python.exe scripts\train.py --config configs\cpu_smoke.yaml
.\.venv\Scripts\python.exe scripts\generate.py `
  --checkpoint outputs\cpu_smoke\latest.pt `
  --prompt "At the" `
  --max-new-tokens 40 `
  --top-k 8 `
  --top-p 0.9
.\.venv\Scripts\python.exe scripts\launch_demo.py `
  --checkpoint outputs\cpu_smoke\latest.pt
```

## Verified Smoke Run

The default CPU smoke run uses a 104,640-parameter model and a 39-token
vocabulary. On the development machine it completed 40 steps in 12.83 seconds.
Training loss decreased from 3.6823 to 2.3667, and validation loss reached
2.9592.

The CPU quality configuration trains the same model for 250 steps. It reduced
training loss to 0.0600 in approximately seven seconds on the development
machine. Its higher final validation loss demonstrates overfitting on the
bundled 680-character corpus; use `best.pt` or a larger corpus when generation
quality matters more than memorization.

Smoke results are only a pipeline check. The bundled corpus is intentionally
small, so coherent long-form generation requires a larger corpus and a longer
training run.

## Reproducibility Evidence

The lightweight evidence package in `reports/` contains training curves derived
from the actual TensorBoard scalar events and a machine-readable
`run_summary.json` with checkpoint SHA-256 digests, metrics, configurations,
environments, and recorded-point counts. Rebuild it from local run artifacts:

```powershell
.\.venv\Scripts\python.exe scripts\build_report.py
```

The generation workspace deliberately separates two goals:

- **High-quality TinyStories 28M** is the presentation backend for coherent
  English stories.
- **Custom TinyGPT** is the educational backend for training, checkpoint
  inspection, sampling controls, and token-probability observations.

At startup StoryForge verifies that the high-quality model has configuration,
weights, and tokenizer files. If it is incomplete, the UI selects Custom
TinyGPT when a local checkpoint exists and displays the exact model-download
command instead of failing during generation.

## Engineering Standards

- Python 3.11 or newer.
- Core logic lives in the `storyforge` package.
- Configuration is stored in YAML and recorded with each run.
- Random seeds are controlled for reproducibility.
- Mathematical behavior is covered by exact small-tensor tests.
- CPU smoke training must finish within two minutes.
- Checkpoints are stored outside version control.

## License

MIT
