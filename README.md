# Cross-Lingual Transfer Learning for Sign Language Recognition

Advanced Machine Learning — Universitat Autonoma de Barcelona
Academic Year 2026/2027

## Overview

This project investigates how visual knowledge learned from one
sign-language dataset can be transferred to another, with the
objective of building more generalizable and data-efficient
sign-recognition models.

Rather than assuming that different sign languages share the same
alphabet or linguistic meaning, we investigate whether they share
useful visual representations of hand geometry, finger positioning,
orientation and articulation.

## Main Research Question

What makes one sign-language dataset useful for transferring
knowledge to another, and how can we exploit this to build more
generalizable sign-recognition models?

## Objectives

- Learn transferable visual hand representations.
- Investigate cross-language and cross-dataset knowledge transfer.
- Understand positive and negative transfer.
- Measure the relationship between dataset similarity and
  transferability.
- Improve transfer through multitask learning and domain adaptation.
- Investigate continual learning if time permits.

## Experiments

| Experiment | Description |
|------------|-------------|
| E1 | Independent training and baseline evaluation |
| E2 | Cross-language transfer learning |
| E3 | Dataset similarity and transferability analysis |
| E4 | Multitask and similarity-guided learning |
| E5 | Domain adaptation through feature alignment |
| E6 | Continual learning (optional) |

## Architecture

The main architecture is a ResNet-18 visual encoder with
language-specific classification heads.

Different sign languages retain independent label spaces.

## Start here: experiments in Jupyter

Use the existing VM environment and datasets. From the repository root:

    conda activate aml_project
    python -m pip install jupyterlab ipykernel
    python -m jupyter lab

Open [E1 independent training](notebooks/E1_independent_training.ipynb).
Edit the hyperparameter cell and run all cells from a fresh kernel.
Use the default ASL 20-shot run to verify the workflow before launching
larger experiments. The default configuration matches the historical pilot.

For E2, first train a full-data source model in E1 (shots and sampling_seed
both None), then open [E2 cross-language transfer](notebooks/E2_cross_language_transfer.ipynb)
and set the source checkpoint, target language and freeze option.
The target training subset and validation partition remain fixed.
Fine-tuning uses separate encoder and classifier learning rates; control for
optimizer-policy differences when comparing with scratch baselines.

The notebooks use the same validated dataset, model, metrics, and checkpoint
implementations as the command-line runner. No new data preparation is needed.
Do not rerun dataset cleaning or partition generation for routine experiments.
The test partition is deliberately not loaded by either notebook.

Results: E1 writes to outputs/runs/ and E2 to outputs/transfer_runs/.
Each run saves configuration, metadata, history, best model, summary and curves.
Keep the existing scripts for audit, reproducibility, and command-line use;
they are not required for everyday notebook execution.

E3-E6 remain research tasks, not completed experimental implementations.
See [workflow and file reference](docs/notebook_workflow.md).

## Project Structure

    aml_project/
    ├── configs/       # Experiment configurations
    ├── data/
    │   ├── raw/       # Original datasets
    │   ├── processed/ # Preprocessed datasets
    │   └── splits/    # Reproducible dataset partitions
    ├── src/
    │   ├── datasets/  # Dataset loaders and preprocessing
    │   ├── models/    # Encoders and classification heads
    │   ├── training/  # Training and adaptation methods
    │   ├── losses/    # Custom loss functions
    │   ├── analysis/  # Similarity and transferability
    │   └── utils/     # Shared utilities
    ├── scripts/       # Experiment execution scripts
    ├── notebooks/     # Exploratory analysis
    ├── tests/         # Unit tests
    ├── outputs/       # Generated experimental results
    ├── docs/          # Project documentation
    └── requirements.txt

## Installation

Create the Python environment:

    conda create -n aml_project python=3.11 pip -y
    conda activate aml_project

Install CUDA-enabled PyTorch:

    python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

Install remaining dependencies:

    python -m pip install -r requirements.txt

Verify the installation:

    python -m pip check
    python -c "import torch; print(torch.cuda.is_available())"

See [Environment Documentation](docs/environment.md)
for additional details.

## Documentation

- [Research Specification](docs/research.md)
- [Development Environment](docs/environment.md)
- [Project Roadmap](docs/roadmap.md)

## Reproducibility

Experiments will use fixed dataset partitions, recorded random seeds,
versioned configurations and consistent evaluation metrics.

Raw datasets, trained model weights and large generated outputs
are excluded from Git tracking.

## Project Status

Under development.
