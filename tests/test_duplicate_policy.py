"""Tests for provisional near-duplicate screening."""

import pytest

from src.datasets.duplicate_policy import classify_candidate


@pytest.mark.parametrize(
    "distance,ssim,p10,mae,expected",
    [
        (1, 0.97949, 0.95290, 0.00580, "strong"),
        (0, 0.86392, 0.64694, 0.01678, "review"),
        (0, 0.67181, 0.12234, 0.05912, "rejected"),
        (4, 0.90, 0.70, 0.025, "strong"),
        (5, 0.99, 0.99, 0.001, "rejected"),
        (2, 0.95, 0.40, 0.010, "review"),
    ],
)
def test_candidate_classification(
    distance,
    ssim,
    p10,
    mae,
    expected,
):

    scores = {
        "ssim": ssim,
        "ssim_p10": p10,
        "mae": mae,
    }

    assert classify_candidate(
        distance,
        scores,
    ) == expected
