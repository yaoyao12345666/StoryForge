# Reproducibility Report

This directory contains lightweight evidence produced from real StoryForge run
artifacts. Large checkpoints, model weights, datasets, and TensorBoard event
files remain outside version control.

## Included Evidence

- `training_curves.png` plots training and validation loss from TensorBoard
  scalar events for the verified TinyStories GPU and Tiny Shakespeare CPU runs.
- `run_summary.json` records checkpoint digests, final metrics, configurations,
  environments, the repository commit used to build the report, and the number
  of TensorBoard points used by each curve. The original long runs predate the
  repository's first commit, so their checkpoint commit is explicitly recorded
  as unavailable rather than inferred.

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

The smoke demo trains a small model, saves a checkpoint under
`outputs/demo_smoke/`, generates deterministic text, and prints checkpoint
metadata. It never overwrites the standard `outputs/cpu_smoke/` evidence. It is
a pipeline demonstration rather than a language-quality benchmark.
