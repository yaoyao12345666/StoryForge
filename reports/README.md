# Reproducibility Report

This directory contains lightweight evidence produced from real StoryForge run
artifacts. Large checkpoints, model weights, datasets, and TensorBoard event
files remain outside version control.

## Included Evidence

- `training_curves.png` plots training and validation loss from TensorBoard
  scalar events for the verified TinyStories GPU and Tiny Shakespeare CPU runs.
- `run_summary.json` records checkpoint digests, final metrics, configurations,
  environments, and the number of TensorBoard points used by each curve.

![Verified training curves](training_curves.png)

## Rebuild

Place the corresponding local run artifacts under `outputs/`, then run:

```powershell
.\.venv\Scripts\python.exe scripts\build_report.py
```

To execute a fresh end-to-end pipeline check:

```powershell
.\.venv\Scripts\python.exe scripts\demo_smoke.py
```

The smoke demo trains a small model, saves a checkpoint, generates deterministic
text, and prints checkpoint metadata. It is a pipeline demonstration rather
than a language-quality benchmark.
