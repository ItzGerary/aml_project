"""Tests for the shared ResNet-18 model."""

import pytest
import torch

from torch import nn

from torchvision.models import ResNet18_Weights

from src.models import resnet

from src.models.resnet import (
    build_model,
    count_parameters,
)


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():

    previous = torch.get_num_threads()

    torch.set_num_threads(1)

    yield

    torch.set_num_threads(previous)


@pytest.mark.parametrize(
    "num_classes",
    [21, 32, 24, 23],
)
def test_output_shape(num_classes):

    model = build_model(num_classes)

    model.eval()

    images = torch.randn(2, 3, 128, 128)

    with torch.no_grad():

        logits = model(images)

    assert logits.shape == (2, num_classes)

    assert torch.isfinite(logits).all()


def test_feature_dimension():

    model = build_model(24)

    model.eval()

    images = torch.randn(2, 3, 128, 128)

    with torch.no_grad():

        features = model.encode(images)

        logits = model(images)

        reconstructed = model.classifier(features)

    assert features.shape == (2, 512)

    torch.testing.assert_close(
        logits,
        reconstructed,
    )


def test_parameter_counts():

    model = build_model(24)

    counts = count_parameters(model)

    assert counts["total"] == 11188824
    assert counts["trainable"] == 11188824
    assert counts["frozen"] == 0


def test_replace_classifier():

    model = build_model(21)

    original = {
        name: tensor.clone()
        for name, tensor
        in model.encoder.state_dict().items()
    }

    model.replace_classifier(24)

    assert model.num_classes == 24

    assert model.classifier.weight.shape == (
        24, 512
    )

    for name, tensor in model.encoder.state_dict().items():

        assert torch.equal(tensor, original[name])


def test_replacement_preserves_dtype():

    model = build_model(21).double()

    model.replace_classifier(24)

    assert model.classifier.weight.dtype == torch.float64


def test_freeze_encoder():

    model = build_model(24)

    model.freeze_encoder()

    model.train()

    assert model.encoder_frozen
    assert not model.encoder.training
    assert model.classifier.training

    assert all(
        not parameter.requires_grad
        for parameter in model.encoder.parameters()
    )

    assert all(
        parameter.requires_grad
        for parameter in model.classifier.parameters()
    )

    counts = count_parameters(model)

    assert counts["trainable"] == 12312
    assert counts["frozen"] == 11176512


def test_frozen_encoder_training_step():

    model = build_model(24)

    model.freeze_encoder()
    model.train()

    before = {
        name: tensor.clone()
        for name, tensor
        in model.encoder.state_dict().items()
    }

    head_before = model.classifier.weight.detach().clone()

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=0.001,
    )

    images = torch.randn(2, 3, 128, 128)

    targets = torch.tensor([0, 1])

    optimizer.zero_grad(set_to_none=True)

    loss = nn.CrossEntropyLoss()(
        model(images),
        targets,
    )

    loss.backward()

    assert all(
        parameter.grad is None
        for parameter in model.encoder.parameters()
    )

    optimizer.step()

    assert not torch.equal(
        head_before,
        model.classifier.weight.detach(),
    )

    # Includes BatchNorm buffers and running statistics.
    for name, tensor in model.encoder.state_dict().items():

        assert torch.equal(tensor, before[name])


def test_unfreeze_encoder():

    model = build_model(24)

    model.freeze_encoder()
    model.unfreeze_encoder()

    model.train()

    assert not model.encoder_frozen

    assert model.encoder.training

    assert all(
        parameter.requires_grad
        for parameter in model.encoder.parameters()
    )


def test_encoder_transfer():

    source = build_model(21)

    target = build_model(24)

    target.encoder.load_state_dict(
        source.encoder.state_dict(),
        strict=True,
    )

    source.eval()
    target.eval()

    images = torch.randn(2, 3, 128, 128)

    with torch.no_grad():

        first = source.encode(images)

        second = target.encode(images)

    torch.testing.assert_close(first, second)

    assert source.num_classes == 21
    assert target.num_classes == 24


def test_imagenet_weight_selection(monkeypatch):

    original = resnet.resnet18

    requested_weights = []

    def fake_resnet18(*, weights):

        requested_weights.append(weights)

        # Avoid downloading weights during unit tests.
        return original(weights=None)

    monkeypatch.setattr(
        resnet,
        "resnet18",
        fake_resnet18,
    )

    model = build_model(
        24,
        initialization="imagenet",
    )

    assert requested_weights == [
        ResNet18_Weights.IMAGENET1K_V1
    ]

    assert isinstance(
        model.encoder.fc,
        nn.Identity,
    )

    assert model.num_classes == 24


def test_invalid_initialization():

    with pytest.raises(
        ValueError,
        match="Unknown initialization",
    ):

        build_model(24, "unknown")


def test_invalid_num_classes():

    with pytest.raises(
        ValueError,
        match="Invalid number of classes",
    ):

        build_model(0)
