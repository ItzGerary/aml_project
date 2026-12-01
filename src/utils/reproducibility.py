"""Global reproducibility controls for machine-learning experiments."""

import os
import random

import numpy as np
import torch


EXPERIMENT_SEEDS = (42, 123, 2026)


def seed_everything(seed=42, deterministic=True):
    """Initialize random generators and computational settings.

    Call before constructing models, creating DataLoaders,
    or performing CUDA computations.
    """

    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Invalid experiment seed.")

    if not isinstance(deterministic, bool):
        raise ValueError("Invalid deterministic setting.")

    # Required by certain deterministic CUDA operations.
    if deterministic:

        workspace = os.environ.get(
            "CUBLAS_WORKSPACE_CONFIG"
        )

        if workspace not in (":4096:8", ":16:8"):

            if torch.cuda.is_initialized():
                raise RuntimeError(
                    "Configure deterministic CUDA before "
                    "initializing CUDA."
                )

            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    # Python and NumPy randomness.
    random.seed(seed)
    np.random.seed(seed)

    # PyTorch randomness.
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Computational reproducibility.
    torch.use_deterministic_algorithms(deterministic)

    torch.backends.cudnn.deterministic = deterministic

    # Disable automatic convolution benchmarking.
    torch.backends.cudnn.benchmark = False

    # Explicit FP32 precision policy.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    return {
        "seed": seed,
        "deterministic": deterministic,
        "cudnn_benchmark": (
            torch.backends.cudnn.benchmark
        ),
        "cudnn_deterministic": (
            torch.backends.cudnn.deterministic
        ),
        "tf32_matmul": (
            torch.backends.cuda.matmul.allow_tf32
        ),
        "tf32_cudnn": (
            torch.backends.cudnn.allow_tf32
        ),
        "cuda_available": torch.cuda.is_available(),
    }
