"""Exhaustive radius-four perceptual screening of ArSL."""

import csv
import os
import tempfile

from collections import Counter, defaultdict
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

AUDIT_PATH = (
    PROCESSED / "manifests/audited_manifest.csv"
)

OUTPUT_DIR = PROCESSED / "duplicates"

COLUMNS = [
    "sample_id_a",
    "sample_id_b",
    "path_a",
    "path_b",
    "label_a",
    "label_b",
    "distance",
    "ssim",
    "ssim_p10",
    "mae",
    "relation",
    "decision",
]


def load_exact_cleaned_arsl():

    df = pd.read_csv(
        AUDIT_PATH,
        dtype=str,
        keep_default_na=False,
    )

    arsl = df.loc[
        (df["dataset"] == "arsl")
        & (df["is_valid"] == "1")
    ].copy()

    assert len(arsl) == 54049

    label_counts = arsl.groupby(
        "pixel_sha256"
    )["label"].nunique()

    conflicts = set(
        label_counts[label_counts > 1].index
    )

    assert len(conflicts) == 43

    arsl = arsl.loc[
        ~arsl["pixel_sha256"].isin(conflicts)
    ]

    arsl = arsl.sort_values(
        ["dataset", "relative_path", "sample_id"]
    ).drop_duplicates(
        "pixel_sha256",
        keep="first",
    ).reset_index(drop=True)

    assert len(arsl) == 48334
    assert arsl["label"].nunique() == 32

    return arsl


class UnionFind:
    """Connected components for diagnostic grouping."""

    def __init__(self, size):
        self.parent = list(range(size))
        self.size = [1] * size

    def find(self, value):

        while self.parent[value] != value:

            self.parent[value] = (
                self.parent[self.parent[value]]
            )

            value = self.parent[value]

        return value

    def union(self, first, second):

        a = self.find(first)
        b = self.find(second)

        if a == b:
            return

        if self.size[a] < self.size[b]:
            a, b = b, a

        self.parent[b] = a
        self.size[a] += self.size[b]


def main():

    start = perf_counter()

    # Avoid unnecessary internal OpenCV thread overhead.
    cv2.setNumThreads(1)

    print("=" * 65)
    print("COMPLETE ARSL NEAR-DUPLICATE SCREENING")
    print("=" * 65)

    arsl = load_exact_cleaned_arsl()

    total = len(arsl)

    paths = arsl["relative_path"].tolist()
    labels = arsl["label"].tolist()
    sample_ids = arsl["sample_id"].tolist()

    hashes = [
        int(value, 16)
        for value in arsl["dhash"]
    ]

    print("Indexed images:", total)

    print("\nLoading comparison images...", flush=True)

    images = np.empty(
        (
            total,
            COMPARISON_SIZE,
            COMPARISON_SIZE,
        ),
        dtype=np.float64,
    )

    for i, relative_path in enumerate(paths):

        images[i] = load_comparison_image(
            RAW_ROOT / relative_path
        )

        if (i + 1) % 10000 == 0:

            print(
                f"Loaded {i + 1:,} images",
                flush=True,
            )

    print(
        "Cache size (GiB):",
        round(images.nbytes / 1024**3, 3),
    )

    index = HammingIndex(hashes)

    counts = Counter()

    candidate_pairs = 0
    mae_rejected = 0
    similarity_rejected = 0
    ssim_evaluations = 0

    components = UnionFind(total)

    strong_members = set()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output = OUTPUT_DIR / (
        "arsl_near_duplicate_candidates.csv"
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

                for j, distance in index.search(
                    value,
                    radius=MAX_DISTANCE,
                ):

                    # Exclude self-matches and repeated pairs.
                    if j <= i:
                        continue

                    candidate_pairs += 1

                    mae = float(
                        np.abs(
                            images[i] - images[j]
                        ).mean()
                    )

                    if mae > REVIEW_MAX_MAE:

                        mae_rejected += 1
                        continue

                    scores = compute_similarity(
                        images[i],
                        images[j],
                    )

                    ssim_evaluations += 1

                    decision = classify_candidate(
                        distance,
                        scores,
                    )

                    if decision == "rejected":

                        similarity_rejected += 1
                        continue

                    relation = (
                        "same_label"
                        if labels[i] == labels[j]
                        else "different_label"
                    )

                    counts[
                        decision,
                        relation,
                        distance,
                    ] += 1

                    writer.writerow({
                        "sample_id_a": sample_ids[i],
                        "sample_id_b": sample_ids[j],
                        "path_a": paths[i],
                        "path_b": paths[j],
                        "label_a": labels[i],
                        "label_b": labels[j],
                        "distance": distance,
                        **scores,
                        "relation": relation,
                        "decision": decision,
                    })

                    if decision == "strong":

                        components.union(i, j)

                        strong_members.add(i)
                        strong_members.add(j)

                if (i + 1) % 5000 == 0:

                    print(
                        f"Queries: {i + 1:,}/{total:,} | "
                        f"Candidates: {candidate_pairs:,} | "
                        f"Retained edges: "
                        f"{sum(counts.values()):,}",
                        flush=True,
                    )

        assert candidate_pairs == (
            mae_rejected
            + similarity_rejected
            + sum(counts.values())
        )

        os.replace(temporary_path, output)

    finally:

        if temporary_path is not None:

            temporary_path.unlink(missing_ok=True)

    print("\nCANDIDATE SCREENING SUMMARY")

    print("Candidate pairs:", candidate_pairs)
    print("Rejected by MAE:", mae_rejected)
    print("SSIM evaluations:", ssim_evaluations)
    print("Rejected after SSIM:", similarity_rejected)
    print("Retained candidate edges:", sum(counts.values()))

    for decision in ("strong", "review"):

        print(f"\nDecision: {decision}")

        for distance in range(MAX_DISTANCE + 1):

            same = counts[
                decision,
                "same_label",
                distance,
            ]

            different = counts[
                decision,
                "different_label",
                distance,
            ]

            print(
                f"Distance {distance}: "
                f"same_label={same:,} | "
                f"different_label={different:,}"
            )

        print(
            "Total:",
            sum(
                count
                for (category, _, _), count
                in counts.items()
                if category == decision
            ),
        )

    # Diagnose connected components of strong candidates.
    # These are NOT yet final partition groups.
    groups = defaultdict(list)

    for i in sorted(strong_members):

        groups[components.find(i)].append(i)

    group_sizes = sorted(
        [len(group) for group in groups.values()],
        reverse=True,
    )

    mixed_label_groups = [
        group
        for group in groups.values()
        if len({labels[i] for i in group}) > 1
    ]

    print("\nSTRONG-CANDIDATE COMPONENT ANALYSIS")

    print("Components:", len(groups))
    print("Images in components:", len(strong_members))
    print("Mixed-label components:", len(mixed_label_groups))

    print(
        "Largest component:",
        max(group_sizes, default=0),
    )

    print("Ten largest component sizes:", group_sizes[:10])

    print("\nCOMPONENT SIZE DISTRIBUTION")

    size_distribution = Counter(group_sizes)

    for size, count in sorted(
        size_distribution.items()
    ):

        print(
            f"Size {size:4d}: "
            f"{count:6d} components"
        )

    print("\nLARGEST COMPONENT DETAILS")

    largest = sorted(
        groups.values(),
        key=lambda group: (
            -len(group),
            min(group),
        ),
    )[:10]

    for group in largest:

        distribution = Counter(
            labels[i] for i in group
        )

        print(
            f"Size={len(group)} | "
            f"Labels={dict(distribution)}"
        )

    # Check whether the visually related HAA sequence
    # is connected by our strong-candidate rule.
    haa = [
        i
        for i in range(total)
        if labels[i] == "haa"
        and arsl.iloc[i]["width"] == "768"
        and arsl.iloc[i]["height"] == "1024"
    ]

    assert len(haa) == 10

    haa_roots = Counter(
        components.find(i)
        for i in haa
    )

    print("\nHIGH-RESOLUTION HAA CONNECTIVITY")

    print("HAA images:", len(haa))
    print("Distinct components:", len(haa_roots))
    print(
        "HAA membership sizes:",
        sorted(
            haa_roots.values(),
            reverse=True,
        ),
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
    print("ArSL near-duplicate screening: COMPLETED")


if __name__ == "__main__":
    main()
