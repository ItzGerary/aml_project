# Low-Resource Sign Language Recognition

Advanced Machine Learning — Universitat Autònoma de Barcelona  
Academic Year 2026/2027

**Authors:** Llívia Beltran, Ivet Sanchez and Gerard Vera

## Overview

This project investigates whether visual representations learned from one sign-language dataset can improve static fingerspelling recognition in another, particularly under low-resource conditions. The main architecture is a ResNet-18 encoder with language-specific classification heads and independent label spaces.

## Experiments

| Experiment | Notebook | Description |
|---|---|---|
| E1 | [Training](notebooks/E1_independent_training.ipynb) · [Analysis](notebooks/E1_results_analysis.ipynb) | Independent scratch and ImageNet baselines |
| E2 | [Training](notebooks/E2_cross_language_transfer.ipynb) · [Analysis](notebooks/E2_results_analysis.ipynb) | Cross-language transfer |
| E3 | [Notebook](notebooks/E3_Dataset%20similarity%20and%20transferability%20analysis.ipynb) | Dataset similarity and transferability |
| E4 | [Notebook](notebooks/E4_Multitask_learning.ipynb) | Multitask and similarity-guided learning |
| E5 | [Notebook](notebooks/E5_coral.ipynb) | CORAL feature alignment |
| E6 | [Notebook](notebooks/E6_continual_learning.ipynb) | Continual learning |

## Datasets

| Dataset | Classes | Original source | Acquisition instructions | Documented licence |
|---|---:|---|---|---|
| ASL | 24 | [Pugeault and Bowden](https://empslocal.ex.ac.uk/people/staff/np331/index.php?section=FingerSpellingDataset) | [ASL](docs/datasets/asl.md) | Not verified |
| ArSL | 32 | [Latif et al.](https://data.mendeley.com/datasets/y7pckrw6z2/1) | [ArSL](docs/datasets/arsl.md) | CC BY 4.0 |
| LSM | 21 | [Morfin](https://zenodo.org/records/10067509) | [LSM](docs/datasets/lsm.md) | CC BY 4.0 |
| LSE | 23 | [Marroquin et al.](https://zenodo.org/records/21351703) | [LSE](docs/datasets/lse.md) | CC BY 4.0 |

Original datasets are not included. Obtain them from their original sources and comply with their respective terms. See the [dataset pipeline](docs/datasets/pipeline.md), [cleaning](docs/datasets/cleaning.md), [partitions](docs/datasets/partitions.md) and [low-resource sampling](docs/datasets/low_resource.md) documentation.

## Installation

The experiments were developed using Python 3.11.18, PyTorch 2.6.0 and CUDA 12.4 on a university GPU VM.

```bash
conda create -n aml_project python=3.11.18 pip -y
conda activate aml_project
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.cuda.is_available())"
```

The requirements describe the Linux GPU environment. Other platforms may require dependency adjustments. See [environment documentation](docs/environment.md).

## Running the experiments

1. Download and extract the datasets under `data/raw/` according to the dataset-specific documentation.
2. Follow the documented preparation pipeline to reconstruct the generated manifests, including `data/processed/partitioned_manifest.csv`. The frozen low-resource selections are retained under `data/splits/`. On the original VM, the prepared datasets and manifests already exist; do not regenerate them unnecessarily.
3. Launch Jupyter from the repository root:

   ```bash
   python -m jupyter lab
   ```

4. Open the relevant notebook from the experiment table. Review dataset paths, hyperparameters, random seeds and checkpoint paths before execution. Restart the kernel before a new training run.
5. For E2, first train the corresponding full-data source model in E1. For subsequent experiments, consult the notebook configuration for required checkpoints and prior results.

Model checkpoints and large generated artifacts are not distributed. Recreate required checkpoints through the corresponding training notebooks. The original full training runs have not been independently reproduced on a fresh external installation.

## Experimental results

- [E1 baseline results](docs/experiments/e1_seed42/)
- [E2 transfer results](docs/experiments/e2_seed42/)
- [E3 similarity results](outputs/e3/)
- [E4 multitask results](outputs/e4/)
- [E5 CORAL run records](outputs/runs_e5/)
- [E5 layer alignment run records](outputs/runs_e5_layers/)
- [E6 continual learning notebook](notebooks/E6_continual_learning.ipynb)

## Repository structure

```text
aml_project/
├── configs/       # Experiment configurations
├── data/          # Local datasets, generated manifests and frozen subsets
├── docs/          # Dataset, environment and experiment documentation
├── notebooks/     # E1–E6 experiments and analysis
├── outputs/       # Selected experimental results
├── scripts/       # Preparation, diagnostics and training utilities
├── src/           # Shared implementation
├── tests/         # Automated tests
└── requirements.txt
```

## Validation and reproducibility

The experiments use fixed partitions and recorded random seeds. The low-resource subsets contain 5 or 20 training examples per class. Validation macro-F1 is used for the E1/E2 comparisons.

Run the automated tests from the repository root:

```bash
python -m pytest tests/ -q
```

The final VM audit reported 274 passing tests and no broken requirements. This verifies the tested infrastructure, not independent end-to-end execution of every notebook.

## Additional documentation

- [Notebook workflow](docs/notebook_workflow.md)
- [Research specification](docs/research.md)
- [Development roadmap (historical)](docs/roadmap.md)
- [Model architecture](docs/models/resnet18.md)
