"""Screen potential near-duplicate leakage across datasets and partitions."""

import csv
import os
import tempfile

from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from src.datasets.near_duplicates import HammingIndex

from src.datasets.similarity import (
    compute_similarity,
    load_comparison_image,
    COMPARISON_SIZE,
)

from src.datasets.duplicate_policy import (
    classify_candidate,
    MAX_DISTANCE,
    REVIEW_MAX_MAE,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data/raw"
PROCESSED = PROJECT_ROOT / "data/processed"

OUTPUT_DIR = PROCESSED / "duplicates"

EXPECTED_COUNTS = {
    "lsm": 279711,
    "arsl": 48334,
    "asl": 65774,
    "lse": 66942,
}

COLUMNS = [
    "sample_id_a",
    "sample_id_b",
    "dataset_a",
    "dataset_b",
    "path_a",
    "path_b",
    "label_a",
    "label_b",
    "signer_a",
    "signer_b",
    "split_a",
    "split_b",
    "scope",
    "distance",
    "ssim",
    "ssim_p10",
    "mae",
    "decision",
]


def comparison_scope(
    dataset_a,
    dataset_b,
    signer_a="",
    signer_b="",
    split_a="",
    split_b="",
):
    """Determine whether a pair requires leakage screening."""

    if dataset_a != dataset_b:
        return "cross_dataset"

    if dataset_a in ("lsm", "asl"):

        if not signer_a or not signer_b:
            raise ValueError("Missing signer metadata.")

        if signer_a != signer_b:
            return "cross_signer"

    elif dataset_a == "lse":

        if not split_a or not split_b:
            raise ValueError("Missing partition metadata.")

        if split_a != split_b:
            return "cross_official_split"

    return None


def load_cleaned_inventory():

    df = pd.read_csv(
        PROCESSED / "manifests/audited_manifest.csv",
        dtype=str,
        keep_default_na=False,
    )

    exact = pd.read_csv(
        OUTPUT_DIR / "exact_duplicate_groups.csv",
        dtype=str,
        keep_default_na=False,
    )

    for flag in (
        "cross_dataset",
        "cross_signer",
        "cross_official_split",
    ):
        assert not exact[flag].eq("1").any()

    conflicts = set(
        exact.loc[
            exact["label_conflict"] == "1",
            "duplicate_group_id",
        ].str.removeprefix("exact_")
    )

    cleaned = df.loc[
        df["is_valid"].eq("1")
        & ~df["pixel_sha256"].isin(conflicts)
    ].sort_values(
        ["dataset", "relative_path", "sample_id"]
    ).drop_duplicates(
        "pixel_sha256",
        keep="first",
    ).reset_index(drop=True)

    assert len(cleaned) == 460761

    assert (
        cleaned["dataset"].value_counts().to_dict()
        == EXPECTED_COUNTS
    )

    assert cleaned["sample_id"].is_unique

    return cleaned


def main():

    start = perf_counter()

    cv2.setNumThreads(1)

    df = load_cleaned_inventory()

    total = len(df)

    datasets = df["dataset"].tolist()
    paths = df["relative_path"].tolist()
    labels = df["label"].tolist()
    signers = df["signer_id"].tolist()
    splits = df["official_split"].tolist()
    ids = df["sample_id"].tolist()

    hashes = [
        int(value, 16)
        for value in df["dhash"]
    ]

    print("=" * 65)
    print("GLOBAL NEAR-DUPLICATE SCREENING")
    print("=" * 65)

    print("Indexed images:", total)

    print("\nLoading comparison image cache...", flush=True)

    images = np.empty(
        (total, COMPARISON_SIZE, COMPARISON_SIZE),
        dtype=np.uint8,
    )

    for i, path in enumerate(paths):

        image = load_comparison_image(RAW_ROOT / path)

        images[i] = np.rint(
            image * 255
        ).astype(np.uint8)

        if (i + 1) % 50000 == 0:
            print(
                f"Loaded {i + 1:,}/{total:,} images",
                flush=True,
            )

    print(
        "Cache size (GiB):",
        round(images.nbytes / 1024**3, 3),
    )

    print("\nBuilding Hamming index...", flush=True)

    index = HammingIndex(hashes)

    print("Largest index bucket:", max(index.bucket_sizes()))

    candidate_counts = Counter()
    retained_counts = Counter()

    mae_rejected = 0
    ssim_rejected = 0
    ssim_evaluations = 0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output = OUTPUT_DIR / (
        "global_near_duplicate_candidates.csv"
    )

    temporary_path = None
    search_start = perf_counter()

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=OUTPUT_DIR,
            suffix=".tmp",
            delete=False,
        ) as file:

            temporary_path = Path(file.name)

            writer = csv.DictWriter(
                file,
                fieldnames=COLUMNS,
                lineterminator="\n",
            )

            writer.writeheader()

            for i, value in enumerate(hashes):

                first = images[i].astype(np.float64) / 255.0

                for j, distance in index.search(
                    value,
                    radius=MAX_DISTANCE,
                ):

                    if j <= i:
                        continue

                    scope = comparison_scope(
                        datasets[i],
                        datasets[j],
                        signers[i],
                        signers[j],
                        splits[i],
                        splits[j],
                    )

                    if scope is None:
                        continue

                    key = (
                        datasets[i],
                        datasets[j],
                        scope,
                    )

                    candidate_counts[key] += 1

                    second = (
                        images[j].astype(np.float64) / 255.0
                    )

                    mae = float(
                        np.abs(first - second).mean()
                    )

                    if mae > REVIEW_MAX_MAE:
                        mae_rejected += 1
                        continue

                    scores = compute_similarity(
                        first,
                        second,
                    )

                    ssim_evaluations += 1

                    decision = classify_candidate(
                        distance,
                        scores,
                    )

                    if decision == "rejected":
                        ssim_rejected += 1
                        continue

                    retained_counts[
                        (*key, decision)
                    ] += 1

                    writer.writerow({
                        "sample_id_a": ids[i],
                        "sample_id_b": ids[j],
                        "dataset_a": datasets[i],
                        "dataset_b": datasets[j],
                        "path_a": paths[i],
                        "path_b": paths[j],
                        "label_a": labels[i],
                        "label_b": labels[j],
                        "signer_a": signers[i],
                        "signer_b": signers[j],
                        "split_a": splits[i],
                        "split_b": splits[j],
                        "scope": scope,
                        "distance": distance,
                        **scores,
                        "decision": decision,
                    })

                if (i + 1) % 25000 == 0:

                    print(
                        f"Queries: {i + 1:,}/{total:,} | "
                        f"Candidates: "
                        f"{sum(candidate_counts.values()):,} | "
                        f"Retained: "
                        f"{sum(retained_counts.values()):,}",
                        flush=True,
                    )

        total_candidates = sum(candidate_counts.values())
        total_retained = sum(retained_counts.values())

        assert total_candidates == (
            mae_rejected + ssim_rejected + total_retained
        )

        assert ssim_evaluations == (
            ssim_rejected + total_retained
        )

        os.replace(temporary_path, output)

    finally:

        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    print("\nGLOBAL SCREENING SUMMARY")

    print("Candidate pairs:", total_candidates)
    print("Rejected by MAE:", mae_rejected)
    print("SSIM evaluations:", ssim_evaluations)
    print("Rejected after SSIM:", ssim_rejected)
    print("Retained candidate edges:", total_retained)

    print("\nRESULTS BY DATASET COMBINATION")

    for key, count in sorted(candidate_counts.items()):

        first, second, scope = key

        strong = retained_counts[(*key, "strong")]
        review = retained_counts[(*key, "review")]

        print(
            f"{first.upper():5s} / {second.upper():5s} | "
            f"{scope:22s} | "
            f"candidates={count:>10,} | "
            f"strong={strong:>8,} | "
            f"review={review:>8,}"
        )

    print("\nOutput:", output)

    print(
        f"Search time: "
        f"{perf_counter() - search_start:.2f} seconds"
    )

    print(
        f"Total elapsed: "
        f"{perf_counter() - start:.2f} seconds"
    )

    print("\nNo images have been removed.")
    print("Global near-duplicate screening: COMPLETED")


if __name__ == "__main__":
    main()
