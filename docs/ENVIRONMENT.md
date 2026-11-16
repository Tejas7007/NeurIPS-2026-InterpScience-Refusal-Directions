# Reproduction environment

## Software

| Package | Version used for the reported runs | Source |
|---|---|---|
| Python | 3.12 (3.12.2 in the run manifests) | |
| torch | `2.8.0+cu128` (CUDA 12.8 wheels) | `https://download.pytorch.org/whl/cu128` |
| transformers | `4.57.3` | PyPI, pinned (see below) |
| accelerate / safetensors / einops / hf_transfer | current | `.[steering]` extra |
| numpy / matplotlib | see `results/exp1_refusal_scores/analysis-environment.json` | `.[plots]` extra |

Every model run records its exact `torch`, `transformers`, Python and GPU versions in its
`measurement.json` (EXP1) or `verification.json` (EXP2).

## Install

```bash
uv venv --python 3.12
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -e ".[steering,plots,dev]"
```

Install the CUDA build of torch first so the `steering` extra does not pull a CPU wheel.

Judging (EXP2) calls a hosted model and requires `OPENROUTER_API_KEY` in the environment or in
an ignored `.env.local`/`.env` file at the repository root.

## Verify

```bash
uv run python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

## Hardware and numerics used for the reported runs

- **EXP1** and the **original EXP2** (prompt-position edits): NVIDIA GeForce RTX 4090, 24 GB.
- **Sustained EXP2 rerun**: NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 96 GB.
- All model inference ran in **float32** with **TF32 disabled**
  (`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`);
  direction statistics accumulate in float64. fp32 Gemma-3-4B weights alone occupy ~16 GB;
  peak allocated memory in the original EXP2 hook verification was ~17.3 GB (Gemma-3-4B).

CPU-only stages (preparation, analysis, reports, plotting, audits) need only NumPy and
Matplotlib; see `experiments/refusal_direction/README.md`.

## Notes

- **transformers is pinned to `4.57.3`** so that all results are produced by the same version
  and remain comparable. The pin was verified to be numerically transparent relative to
  transformers 5.x: Gemma-3-4B harmful-vs-harmless layer separations reproduce bit-identically
  across all 34 layers (e.g. L15 `3160.2987`, L32 `20648.3729`).
- **`dtype=` is a first-class `from_pretrained` parameter in 4.57.3**; `jbct.models.load_model`
  takes `dtype` as a parameter.
- **Gemma-3 nesting** (`Gemma3Model.language_model`) differs between transformers 4.x and 5.x;
  `jbct.models._LAYER_PATHS` tries both orderings.
- `pyproject.toml` keeps version *floors* for flexibility; the versions above are the record
  of what produced the reported results.
