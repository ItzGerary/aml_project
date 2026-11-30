"""Tests for quantitative image similarity verification."""

import numpy as np
import pytest

from PIL import Image

from src.datasets.similarity import (
    compute_similarity,
    load_comparison_image,
)


def test_identical_images():

    rng = np.random.default_rng(42)
    image = rng.random((64, 64))

    result = compute_similarity(image, image)

    assert result["ssim"] == pytest.approx(1.0)
    assert result["ssim_p10"] == pytest.approx(1.0)
    assert result["mae"] == pytest.approx(0.0)


def test_similarity_is_symmetric():

    rng = np.random.default_rng(42)

    first = rng.random((64, 64))
    second = rng.random((64, 64))

    forward = compute_similarity(first, second)
    backward = compute_similarity(second, first)

    assert forward == pytest.approx(backward)


def test_completely_different_images():

    first = np.zeros((64, 64))
    second = np.ones((64, 64))

    result = compute_similarity(first, second)

    assert result["mae"] == pytest.approx(1.0)
    assert result["ssim"] < 0.01


def test_localized_image_difference():

    first = np.ones((64, 64)) * 0.8
    second = first.copy()

    second[20:35, 20:35] = 0.2

    result = compute_similarity(first, second)

    assert result["mae"] > 0
    assert result["ssim"] < 1
    assert result["ssim_p10"] < result["ssim"]


def test_invalid_shapes():

    with pytest.raises(ValueError):

        compute_similarity(
            np.zeros((64, 64)),
            np.zeros((32, 32)),
        )

    with pytest.raises(ValueError):

        compute_similarity(
            np.zeros((8, 8)),
            np.zeros((8, 8)),
        )


def test_invalid_values():

    with pytest.raises(ValueError):

        compute_similarity(
            np.zeros((64, 64)),
            np.ones((64, 64)) * 2,
        )

    with pytest.raises(ValueError):

        compute_similarity(
            np.zeros((64, 64)),
            np.full((64, 64), np.nan),
        )


def test_load_comparison_image(tmp_path):

    path = tmp_path / "image.png"

    Image.new(
        "RGB",
        (100, 200),
        (128, 128, 128),
    ).save(path)

    image = load_comparison_image(path)

    assert image.shape == (64, 64)
    assert image.dtype == np.float64

    assert image.min() >= 0
    assert image.max() <= 1

    assert image.mean() == pytest.approx(128 / 255)
