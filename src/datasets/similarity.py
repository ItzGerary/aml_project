"""Quantitative verification of near-duplicate image candidates."""

from pathlib import Path

import cv2
import numpy as np

from PIL import Image


COMPARISON_SIZE = 64


def load_comparison_image(path: Path) -> np.ndarray:
    """Load a normalized grayscale image for similarity analysis."""

    with Image.open(path) as image:

        gray = image.convert("L").resize(
            (COMPARISON_SIZE, COMPARISON_SIZE),
            Image.Resampling.BILINEAR,
        )

        return np.asarray(
            gray,
            dtype=np.float64,
        ) / 255.0


def compute_similarity(
    first: np.ndarray,
    second: np.ndarray,
) -> dict[str, float]:
    """Calculate local SSIM and normalized pixel MAE."""

    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)

    if first.shape != second.shape:
        raise ValueError("Image shapes must match.")

    if first.ndim != 2 or min(first.shape) < 11:
        raise ValueError(
            "Expected grayscale images of at least 11x11."
        )

    for image in (first, second):

        if (
            not np.isfinite(image).all()
            or image.min() < 0
            or image.max() > 1
        ):
            raise ValueError(
                "Image values must be finite and in [0, 1]."
            )

    # Mean absolute error.
    mae = float(
        np.abs(first - second).mean()
    )

    # SSIM constants for normalized pixel values.
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    def gaussian(image):

        return cv2.GaussianBlur(
            image,
            (11, 11),
            sigmaX=1.5,
            sigmaY=1.5,
        )

    mu_first = gaussian(first)
    mu_second = gaussian(second)

    mu_first_sq = mu_first ** 2
    mu_second_sq = mu_second ** 2

    mu_product = mu_first * mu_second

    variance_first = np.maximum(
        gaussian(first ** 2) - mu_first_sq,
        0,
    )

    variance_second = np.maximum(
        gaussian(second ** 2) - mu_second_sq,
        0,
    )

    covariance = (
        gaussian(first * second) - mu_product
    )

    numerator = (
        (2 * mu_product + c1)
        * (2 * covariance + c2)
    )

    denominator = (
        (mu_first_sq + mu_second_sq + c1)
        * (variance_first + variance_second + c2)
    )

    ssim_map = numerator / denominator

    # Ignore border pixels affected by Gaussian padding.
    interior = ssim_map[5:-5, 5:-5]

    return {
        "ssim": float(interior.mean()),
        "ssim_p10": float(
            np.percentile(interior, 10)
        ),
        "mae": mae,
    }
