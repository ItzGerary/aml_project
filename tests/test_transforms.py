"""Tests for common sign-language image transformations."""

import pytest
import torch

from PIL import Image

from src.datasets.transforms import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PADDING_RGB,
    ResizeLongestSide,
    PadToSquare,
    build_transforms,
)


@pytest.mark.parametrize(
    "original,expected",
    [
        ((360, 360), (128, 128)),
        ((64, 64), (128, 128)),
        ((249, 64), (128, 33)),
        ((4288, 2408), (128, 72)),
    ],
)
def test_aspect_ratio_resize(original, expected):

    image = Image.new("RGB", original)

    result = ResizeLongestSide(128)(image)

    assert result.size == expected


def test_center_padding():

    image = Image.new(
        "RGB",
        (125, 128),
        color=(255, 0, 0),
    )

    result = PadToSquare(128)(image)

    assert result.size == (128, 128)

    # Three extra columns:
    # one on the left, two on the right.
    assert result.getpixel((0, 64)) == PADDING_RGB
    assert result.getpixel((1, 64)) == (255, 0, 0)
    assert result.getpixel((125, 64)) == (255, 0, 0)
    assert result.getpixel((126, 64)) == PADDING_RGB
    assert result.getpixel((127, 64)) == PADDING_RGB


def test_grayscale_conversion_and_normalization():

    image = Image.new(
        "L",
        (64, 64),
        color=128,
    )

    result = build_transforms("validation")(image)

    assert isinstance(result, torch.Tensor)
    assert result.dtype == torch.float32

    assert result.shape == (
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
    )

    expected = torch.tensor([
        (128 / 255 - mean) / std
        for mean, std in zip(
            IMAGENET_MEAN,
            IMAGENET_STD,
        )
    ])

    torch.testing.assert_close(
        result[:, 64, 64],
        expected,
    )


def test_deterministic_evaluation():

    image = Image.new(
        "RGB",
        (200, 300),
        color=(100, 150, 200),
    )

    validation = build_transforms("validation")
    testing = build_transforms("test")

    first = validation(image)
    second = validation(image)
    third = testing(image)

    assert torch.equal(first, second)
    assert torch.equal(first, third)
    assert torch.isfinite(first).all()


def test_training_without_augmentation():

    image = Image.new(
        "RGB",
        (300, 200),
        color=(100, 150, 200),
    )

    train = build_transforms(
        "train",
        augment=False,
    )

    validation = build_transforms("validation")

    assert torch.equal(
        train(image),
        validation(image),
    )


def test_training_augmentation():

    image = Image.new(
        "RGB",
        (300, 200),
        color=(100, 150, 200),
    )

    transform = build_transforms("train")

    with torch.random.fork_rng(devices=[]):

        torch.manual_seed(42)
        first = transform(image)

        torch.manual_seed(42)
        repeated = transform(image)

        torch.manual_seed(123)
        different = transform(image)

    assert first.shape == (3, 128, 128)
    assert first.dtype == torch.float32
    assert torch.isfinite(first).all()

    assert torch.equal(first, repeated)
    assert not torch.equal(first, different)

    # Augmentation must not change padding values.
    assert torch.equal(
        first[:, 0, 0],
        different[:, 0, 0],
    )


def test_invalid_split():

    with pytest.raises(
        ValueError,
        match="Unknown experimental split",
    ):

        build_transforms("unknown")


def test_invalid_image_size():

    with pytest.raises(
        ValueError,
        match="Invalid image size",
    ):

        build_transforms(
            "train",
            image_size=0,
        )
