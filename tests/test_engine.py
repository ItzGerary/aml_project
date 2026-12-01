"""Tests for the supervised training and evaluation engine."""

import math

import pytest
import torch

from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from src.training.engine import (
    train_one_epoch,
    evaluate,
)


class ToyDataset(Dataset):

    def __init__(self, split="train"):

        self.split = split

        self.images = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
        ])

        self.targets = torch.tensor(
            [0, 1, 2, 0, 1],
            dtype=torch.int64,
        )

    def __len__(self):

        return len(self.targets)

    def __getitem__(self, index):

        return {
            "image": self.images[index],
            "target": self.targets[index],
        }


class ToyModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.num_classes = 3

        self.bn = nn.BatchNorm1d(4)

        self.head = nn.Linear(4, 3)

    def forward(self, images):

        return self.head(
            self.bn(images)
        )


@pytest.fixture
def prepared():

    dataset = ToyDataset()

    loader = DataLoader(
        dataset,
        batch_size=3,
        shuffle=False,
    )

    model = ToyModel()

    return dataset, loader, model


def test_sample_weighted_epoch_loss(prepared):

    dataset, loader, model = prepared

    result = evaluate(
        model,
        loader,
        "cpu",
    )

    with torch.inference_mode():

        expected = F.cross_entropy(
            model(dataset.images),
            dataset.targets,
        ).item()

    assert result["loss"] == pytest.approx(
        expected,
        abs=1e-6,
    )

    assert result["num_samples"] == 5
    assert result["num_batches"] == 2

    assert result["per_class_support"] == [
        2, 2, 1
    ]


def test_training_updates_parameters(prepared):

    _, loader, model = prepared

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.1,
    )

    before = model.head.weight.detach().clone()

    result = train_one_epoch(
        model,
        loader,
        optimizer,
        "cpu",
    )

    assert not torch.equal(
        before,
        model.head.weight.detach(),
    )

    assert model.training

    assert result["num_samples"] == 5

    assert result["num_batches"] == 2

    assert math.isfinite(result["loss"])

    assert 0 <= result["macro_f1"] <= 1

    assert 0 <= result["accuracy"] <= 1


def test_evaluation_preserves_model_state(prepared):

    _, loader, model = prepared

    model.train()

    before = {
        name: tensor.clone()
        for name, tensor
        in model.state_dict().items()
    }

    first = evaluate(
        model,
        loader,
        "cpu",
    )

    second = evaluate(
        model,
        loader,
        "cpu",
    )

    assert not model.training

    for name, tensor in model.state_dict().items():

        assert torch.equal(
            tensor,
            before[name],
        )

    assert all(
        parameter.grad is None
        for parameter in model.parameters()
    )

    assert first["loss"] == second["loss"]

    assert (
        first["confusion_matrix"]
        == second["confusion_matrix"]
    )


def test_empty_loader_rejected():

    dataset = ToyDataset()

    dataset.images = dataset.images[:0]
    dataset.targets = dataset.targets[:0]

    loader = DataLoader(
        dataset,
        batch_size=3,
    )

    with pytest.raises(
        ValueError,
        match="without observations",
    ):

        evaluate(
            ToyModel(),
            loader,
            "cpu",
        )


def test_nonfinite_logits_rejected(prepared):

    _, loader, model = prepared

    with torch.no_grad():

        model.head.weight.fill_(
            float("nan")
        )

    with pytest.raises(
        FloatingPointError,
        match="Non-finite model logits",
    ):

        evaluate(
            model,
            loader,
            "cpu",
        )


def test_invalid_targets_rejected(prepared):

    dataset, loader, model = prepared

    dataset.targets[0] = 3

    with pytest.raises(
        ValueError,
        match="outside valid class range",
    ):

        evaluate(
            model,
            loader,
            "cpu",
        )


def test_wrong_classifier_shape_rejected(prepared):

    _, loader, model = prepared

    model.head = nn.Linear(4, 2)

    with pytest.raises(
        ValueError,
        match="Unexpected logits shape",
    ):

        evaluate(
            model,
            loader,
            "cpu",
        )


def test_validation_optimization_rejected():

    dataset = ToyDataset(
        split="validation"
    )

    loader = DataLoader(
        dataset,
        batch_size=3,
    )

    model = ToyModel()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.1,
    )

    with pytest.raises(
        ValueError,
        match="restricted to training",
    ):

        train_one_epoch(
            model,
            loader,
            optimizer,
            "cpu",
        )


def test_missing_optimizer_rejected(prepared):

    _, loader, model = prepared

    with pytest.raises(
        ValueError,
        match="requires an optimizer",
    ):

        train_one_epoch(
            model,
            loader,
            None,
            "cpu",
        )
