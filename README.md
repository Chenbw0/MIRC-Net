# MIRC-Net

MIRC-Net is a Python toolkit for trajectory-based driving risk cognition and multi-horizon warning. It builds learning-ready samples from vehicle trajectory CSV files, extracts interaction and surrogate-safety features, trains warning models and baselines, and exports metrics, tables, and diagnostic visualizations.

## Features

- Flexible trajectory CSV field mapping for INTERACTION-style data.
- Surrogate-safety feature extraction, including TTC, MTTC, PET, DRAC, THW, gap, distance margin, and motion-history statistics.
- MIRC-Net model utilities for risk-level recognition, warning probability estimation, calibration, ablation, and interaction attribution.
- Baseline model runners for rule-based, classical machine-learning, gradient-boosting, temporal, and graph-inspired variants.
- Multi-horizon warning metrics and reproducible cached experiment scripts.
- Optional SUMO and embedded-runtime utilities for deployment-oriented checks.

## Repository Layout

```text
configs/                  YAML configuration files
deployment/               Optional runtime and benchmark utilities
scripts/                  Command-line entry points
src/risk_cognition_warning/
  config.py               Configuration and project-path helpers
  data.py                 Trajectory loading and sample construction
  models.py               MIRC-Net, baselines, metrics runners, and ablations
  metrics.py              Evaluation and bootstrap utilities
  qualitative.py          Qualitative replay and diagnostic helpers
  reporting.py            Table, figure, and summary exporters
  sumo_tools.py           Optional SUMO integration helpers
tests/                    Lightweight schema and metric tests
```

Generated outputs are written under `results/` by default.

## Installation

Create a Conda environment:

```bash
conda env create -f environment.yml
conda activate risk_cognition_warning
pip install -e .
```

Or install with pip:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
pip install -e .
```

## Data

The pipeline expects trajectory CSV files with fields such as case/scenario id, track id, frame or timestamp, position, velocity, heading, length, and width. Common column-name variants are inferred automatically in `src/risk_cognition_warning/data.py`.

Pass the dataset location explicitly when building samples:

```bash
python scripts/run_all_quick.py --data-root /path/to/trajectory_data
```

The dataset itself is not bundled with this repository.

## Quick Start

Run tests and import checks:

```bash
python -m compileall src scripts tests
pytest -q tests
```

Build samples and run the quick configuration:

```bash
python scripts/run_all_quick.py --data-root /path/to/trajectory_data
```

Rerun model tables from cached samples:

```bash
python scripts/run_cached_experiments.py --mode quick
```

Run a cached multi-seed sweep:

```bash
python scripts/run_seed_sweep.py --mode quick --seeds 2024 2025 2026
```

## Configuration

The default settings live in `configs/default.yaml`. Use `configs/quick.yaml` for a small smoke run and `configs/full.yaml` for a larger run. You can create an additional YAML file and pass it through the existing script patterns if you need custom limits, warning horizons, model settings, or output directories.

## Outputs

Typical generated files include:

- `results/cache/samples.csv`
- `results/tables/*.csv`
- `results/figures/*.png`
- `results/logs/*.log`

These outputs are intentionally ignored by git so experiments can be rerun without polluting the repository history.
