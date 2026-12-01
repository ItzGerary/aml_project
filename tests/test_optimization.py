"""Tests for optimizer construction and scheduling."""

import pytest
import torch

from torch import nn

from src.utils.config import ExperimentConfig

from src.training.optimization import (
    build_optimizer,
    build_scheduler,
    get_learning_rates,
)


class ToyModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder = nn.Linear(4, 8)
        self.classifier = nn.Linear(8, 3)


def test_scratch_learning_rates():

    model = ToyModel()

    config = ExperimentConfig(
        dataset="asl",
        initialization="scratch",
    )

    optimizer = build_optimizer(model, config)

    assert isinstance(
        optimizer,
        torch.optim.AdamW,
    )

    assert get_learning_rates(optimizer) == {
        "encoder": 0.001,
        "classifier": 0.001,
    }

    assert all(
        group["weight_decay"] == config.weight_decay
        for group in optimizer.param_groups
    )


def test_pretrained_learning_rates():

    model = ToyModel()

    config = ExperimentConfig(
        dataset="asl",
        initialization="imagenet",
    )

    optimizer = build_optimizer(model, config)

    assert get_learning_rates(optimizer) == {
        "encoder": 0.0001,
        "classifier": 0.001,
    }


@pytest.mark.parametrize(
    "initialization",
    ["scratch", "imagenet"],
)
def test_frozen_encoder_excluded(initialization):

    model = ToyModel()

    model.encoder.requires_grad_(False)

    config = ExperimentConfig(
        dataset="asl",
        initialization=initialization,
    )

    optimizer = build_optimizer(model, config)

    assert len(optimizer.param_groups) == 1

    assert get_learning_rates(optimizer) == {
        "classifier": 0.001,
    }

    actual = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }

    expected = {
        id(parameter)
        for parameter in model.classifier.parameters()
    }

    assert actual == expected


def test_no_trainable_parameters_rejected():

    model = ToyModel()

    model.requires_grad_(False)

    config = ExperimentConfig(dataset="asl")

    with pytest.raises(
        ValueError,
        match="No trainable parameters",
    ):

        build_optimizer(model, config)


def test_complete_parameter_coverage():

    model = ToyModel()

    config = ExperimentConfig(dataset="asl")

    optimizer = build_optimizer(model, config)

    actual = [
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]

    expected = {
        id(parameter)
        for parameter in model.parameters()
    }

    assert len(actual) == len(set(actual))
    assert set(actual) == expected

    # An unexpected additional trainable component
    # must not silently be omitted from optimization.
    model.extra = nn.Linear(3, 3)

    with pytest.raises(
        ValueError,
        match="Incorrect optimizer parameter coverage",
    ):

        build_optimizer(model, config)


def test_cosine_scheduler():

    model = ToyModel()

    config = ExperimentConfig(
        dataset="asl",
        epochs=4,
    )

    optimizer = build_optimizer(model, config)

    scheduler = build_scheduler(
        optimizer,
        config,
    )

    initial = get_learning_rates(optimizer)

    assert initial["encoder"] == pytest.approx(
        0.0001
    )

    assert initial["classifier"] == pytest.approx(
        0.001
    )

    history = [initial]

    for _ in range(config.epochs):

        optimizer.step()
        scheduler.step()

        history.append(
            get_learning_rates(optimizer)
        )

    assert history[2]["encoder"] == pytest.approx(
        0.00005
    )

    assert history[2]["classifier"] == pytest.approx(
        0.0005
    )

    assert history[-1]["encoder"] == pytest.approx(
        0.0
    )

    assert history[-1]["classifier"] == pytest.approx(
        0.0
    )

    for previous, current in zip(
        history,
        history[1:],
    ):

        assert current["encoder"] < previous["encoder"]

        assert (
            current["classifier"]
            < previous["classifier"]
        )

    for rates in history[:-1]:

        assert (
            rates["classifier"] / rates["encoder"]
        ) == pytest.approx(10.0)
