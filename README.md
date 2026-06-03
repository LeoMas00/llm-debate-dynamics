# Debate Reproducibility Repository

This repository contains the code used to reproduce the debate experiments described in the paper. It includes two independent experiment geometries:

- `square`: three-agent debate mapped onto a square opinion space.
- `triangle`: two-agent debate mapped onto a triangular opinion space, with a third coherent orientation detected during analysis.

## Setup

Use Python 3.10 or newer. Run each experiment from inside its own folder.

```bash
cd square
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` with the API key, model, endpoint if needed, debate settings, and agent opinions. Repeat the same setup inside `triangle` when running the triangle experiment.

## Pipeline

Run the scripts in this order inside either `square` or `triangle`:

```bash
python debate.py
python analyze_debate.py
python generate_total_stat.py
python fit.py
```

The expected flow is:

1. `debate.py` generates debate logs or transcripts.
2. `analyze_debate.py` classifies each response and computes opinion-space trajectories.
3. `generate_total_stat.py` aggregates per-model coordinate statistics into `results/total_stat.txt`.
4. `fit.py` fits the ODE model to the `StdRadius` trajectory and exports fit parameters and plots.

## Outputs

Generated files are written under local folders such as `logs`, `outputs`, `analysis`, and `results`. These folders are ignored by Git because they contain run-specific artifacts.

## Reproducibility Notes

The `.env.example` files document all required configuration variables. Do not commit `.env` files or generated run outputs. For paper reproduction, record the model name, endpoint, number of rounds, memory/context settings, and the exact agent opinions used in each run.
