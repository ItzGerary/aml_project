"""Preliminary calibration of image similarity metrics."""

from functools import lru_cache
from itertools import combinations
from pathlib import Path

import pandas as pd

from src.datasets.similarity import (
    compute_similarity,
    load_comparison_image,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_ROOT = PROJECT_ROOT / "data/raw"

PROCESSED = PROJECT_ROOT / "data/processed"

DUPLICATE_DIR = PROCESSED / "duplicates"

AUDIT_PATH = (
    PROCESSED / "manifests/audited_manifest.csv"
)


@lru_cache(maxsize=128)
def load_image(relative_path):

    return load_comparison_image(
        RAW_ROOT / relative_path
    )


def evaluate_pair(path_a, path_b):

    first = load_image(path_a)
    second = load_image(path_b)

    return compute_similarity(first, second)


def print_statistics(df):

    columns = ["ssim", "ssim_p10", "mae"]

    print(
        df[columns].describe().to_string(
            float_format=lambda x: f"{x:.5f}"
        )
    )


def main():

    print("=" * 65)
    print("NEAR-DUPLICATE SIMILARITY CALIBRATION")
    print("=" * 65)

    review = pd.read_csv(
        DUPLICATE_DIR / "arsl_near_duplicate_review.csv",
        dtype=str,
        keep_default_na=False,
    )

    assert len(review) == 30

    review_results = []

    for _, row in review.iterrows():

        scores = evaluate_pair(
            row["path_a"],
            row["path_b"],
        )

        review_results.append({
            **row.to_dict(),
            **scores,
        })

    review = pd.DataFrame(review_results)

    review["distance"] = review["distance"].astype(int)

    review["filename_a"] = review["path_a"].map(
        lambda p: Path(p).name
    )

    review["filename_b"] = review["path_b"].map(
        lambda p: Path(p).name
    )

    print("\nREVIEW PAIR SCORES")

    columns = [
        "distance",
        "relation",
        "filename_a",
        "filename_b",
        "ssim",
        "ssim_p10",
        "mae",
    ]

    print(
        review[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        )
    )

    print("\nSCORE DISTRIBUTION BY LABEL RELATION")

    for relation, group in review.groupby("relation"):

        print("\nRelation:", relation)
        print_statistics(group)

    print("\nMEAN SCORES BY DISTANCE AND LABEL RELATION")

    print(
        review.groupby(
            ["distance", "relation"]
        )[["ssim", "ssim_p10", "mae"]]
        .mean()
        .to_string(
            float_format=lambda x: f"{x:.5f}"
        )
    )

    # HAA high-resolution sequence.
    audit = pd.read_csv(
        AUDIT_PATH,
        dtype=str,
        keep_default_na=False,
    )

    haa = audit.loc[
        (audit["dataset"] == "arsl")
        & (audit["label"] == "haa")
        & (audit["width"] == "768")
        & (audit["height"] == "1024")
    ].sort_values("relative_path")

    assert len(haa) == 10

    haa_results = []

    for (_, first), (_, second) in combinations(
        haa.iterrows(),
        2,
    ):

        scores = evaluate_pair(
            first["relative_path"],
            second["relative_path"],
        )

        distance = (
            int(first["dhash"], 16)
            ^ int(second["dhash"], 16)
        ).bit_count()

        haa_results.append({
            "path_a": first["relative_path"],
            "path_b": second["relative_path"],
            "distance": distance,
            **scores,
        })

    haa_results = pd.DataFrame(haa_results)

    assert len(haa_results) == 45

    print("\n" + "=" * 65)
    print("HIGH-RESOLUTION HAA SCORES")
    print("=" * 65)

    print("Pairs:", len(haa_results))

    print_statistics(haa_results)

    print("\nLEAST SIMILAR HAA PAIRS")

    weakest = haa_results.nsmallest(5, "ssim").copy()

    weakest["filename_a"] = weakest["path_a"].map(
        lambda p: Path(p).name
    )

    weakest["filename_b"] = weakest["path_b"].map(
        lambda p: Path(p).name
    )

    print(
        weakest[
            [
                "filename_a",
                "filename_b",
                "distance",
                "ssim",
                "ssim_p10",
                "mae",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        )
    )

    review_path = (
        DUPLICATE_DIR / "arsl_review_similarity.csv"
    )

    haa_path = (
        DUPLICATE_DIR / "arsl_haa_similarity.csv"
    )

    review.to_csv(review_path, index=False)
    haa_results.to_csv(haa_path, index=False)

    print("\nOUTPUT FILES")
    print(review_path)
    print(haa_path)

    print("\nNo images have been removed.")
    print("Similarity calibration: COMPLETED")


if __name__ == "__main__":
    main()
