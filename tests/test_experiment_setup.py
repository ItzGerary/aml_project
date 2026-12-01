"""Tests for reproducibility and experiment configuration."""

import random

import numpy as np
import pytest
import torch

from src.utils.config import (
    ExperimentConfig,
    load_config,
)

from src.utils.reproducibility import seed_everything


@pytest.fixture
def preserve_random_state(monkeypatch):

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()

    deterministic = (
        torch.are_deterministic_algorithms_enabled()
    )

    benchmark = torch.backends.cudnn.benchmark
    cudnn_deterministic = torch.backends.cudnn.deterministic
    tf32_matmul = torch.backends.cuda.matmul.allow_tf32
    tf32_cudnn = torch.backends.cudnn.allow_tf32

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    monkeypatch.setattr(
        torch.cuda,
        "manual_seed_all",
        lambda seed: None,
    )

    monkeypatch.setenv(
        "CUBLAS_WORKSPACE_CONFIG",
        ":4096:8",
    )

    yield

    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(torch_state)

    torch.use_deterministic_algorithms(deterministic)

    torch.backends.cudnn.benchmark = benchmark
    torch.backends.cudnn.deterministic = cudnn_deterministic
    torch.backends.cuda.matmul.allow_tf32 = tf32_matmul
    torch.backends.cudnn.allow_tf32 = tf32_cudnn


def test_repeated_seed(preserve_random_state):

    def collect():

        seed_everything(42)

        return (
            random.random(),
            np.random.rand(10),
            torch.rand(10),
        )

    first = collect()
    second = collect()

    assert first[0] == second[0]

    assert np.array_equal(
        first[1],
        second[1],
    )

    assert torch.equal(
        first[2],
        second[2],
    )


def test_different_seeds(preserve_random_state):

    seed_everything(42)
    first = torch.rand(10)

    seed_everything(123)
    second = torch.rand(10)

    assert not torch.equal(first, second)


def test_deterministic_settings(preserve_random_state):

    settings = seed_everything(
        42,
        deterministic=True,
    )

    assert settings["deterministic"]

    assert (
        torch.are_deterministic_algorithms_enabled()
    )

    assert not torch.backends.cudnn.benchmark

    assert torch.backends.cudnn.deterministic

    assert not settings["tf32_matmul"]


def test_invalid_seed():

    with pytest.raises(
        ValueError,
        match="Invalid experiment seed",
    ):
        seed_everything(-1)


def test_full_data_configuration():

    config = ExperimentConfig(dataset="lsm")

    assert config.budget == "full"

    assert config.sampling_seed is None

    assert config.experiment_name == (
        "lsm_imagenet_full_seed42"
    )


def test_low_resource_configuration():

    config = ExperimentConfig(
        dataset="asl",
        shots=20,
        sampling_seed=42,
    )

    assert config.budget == "20shot"

    assert config.experiment_name == (
        "asl_imagenet_20shot_seed42_sampling42"
    )


@pytest.mark.parametrize(
    "values",
    [
        {"dataset": "unknown"},
        {"dataset": "asl", "initialization": "unknown"},
        {"dataset": "asl", "shots": 10},
        {"dataset": "asl", "shots": 5},
        {"dataset": "asl", "sampling_seed": 42},
        {"dataset": "asl", "batch_size": 0},
        {"dataset": "asl", "num_workers": -1},
        {"dataset": "asl", "encoder_lr": -0.01},
        {"dataset": "asl", "image_size": 224},
    ],
)
def test_invalid_configuration(values):

    with pytest.raises(ValueError):

        ExperimentConfig(**values)


def test_yaml_configuration(tmp_path):

    path = tmp_path / "experiment.yaml"

    path.write_text(
        "dataset: asl\n"
        "shots: 20\n"
        "sampling_seed: 42\n"
        "batch_size: 32\n",
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.dataset == "asl"

    assert config.shots == 20

    assert config.sampling_seed == 42

    assert config.batch_size == 32
