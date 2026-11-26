# Development Environment

## Hardware

- GPU: NVIDIA L40S-48Q
- GPU memory: 47.71 GiB
- NVIDIA driver: 550.54.15
- CUDA runtime: 12.4
- RAM: 63 GiB
- Logical CPUs: 24

## Software

- Python: 3.11.18
- PyTorch: 2.6.0+cu124
- Torchvision: 0.21.0+cu124
- Environment manager: Conda

## Environment installation

Create and activate the environment:

    conda create -n aml_project python=3.11.18 pip -y
    conda activate aml_project

Install CUDA-enabled PyTorch:

    python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

Install the remaining dependencies:

    python -m pip install -r requirements.txt

## Verification

Check dependency consistency:

    python -m pip check

Check GPU availability:

    python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"

## Notes

- The system Python installation must not be modified.
- Activate the aml_project environment before running experiments.
- The requirements file records the Linux GPU environment.
- Other operating systems or GPU drivers may require adjustments.
- Random seeds and experiment configurations will be recorded
  separately to ensure experimental reproducibility.
