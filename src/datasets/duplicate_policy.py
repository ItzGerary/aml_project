"""Provisional near-duplicate screening criteria."""


MAX_DISTANCE = 4

STRONG_MIN_SSIM = 0.90
STRONG_MAX_MAE = 0.025
STRONG_MIN_SSIM_P10 = 0.70

REVIEW_MIN_SSIM = 0.85
REVIEW_MAX_MAE = 0.030


def classify_candidate(
    distance: int,
    scores: dict[str, float],
) -> str:
    """Classify a perceptual candidate for further investigation."""

    if distance < 0:
        raise ValueError("Distance cannot be negative.")

    if distance > MAX_DISTANCE:
        return "rejected"

    if (
        scores["ssim"] >= STRONG_MIN_SSIM
        and scores["mae"] <= STRONG_MAX_MAE
        and scores["ssim_p10"] >= STRONG_MIN_SSIM_P10
    ):
        return "strong"

    if (
        scores["ssim"] >= REVIEW_MIN_SSIM
        and scores["mae"] <= REVIEW_MAX_MAE
    ):
        return "review"

    return "rejected"
