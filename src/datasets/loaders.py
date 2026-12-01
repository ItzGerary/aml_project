"""Reproducible PyTorch data loading."""

import random

import numpy as np
import torch

from torch.utils.data import DataLoader


def seed_worker(worker_id):
    """Seed NumPy and Python RNGs inside each worker."""

    worker_seed = torch.initial_seed() % (2 ** 32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloader(
    dataset,
    batch_size=64,
    num_workers=4,
    seed=42,
    shuffle=None,
    pin_memory=False,
):
    """Construct a reproducible loader for a selected dataset."""

    if batch_size <= 0:
        raise ValueError("Invalid batch size.")

    if num_workers < 0:
        raise ValueError("Invalid worker count.")

    if shuffle is None:
        shuffle = dataset.split == "train"

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=False,
    )
