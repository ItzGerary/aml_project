"""Pilot perceptual duplicate search on the ArSL dataset."""

import random

from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.datasets.near_duplicates import HammingIndex


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED = PROJECT_ROOT / "data/processed"

AUDIT_PATH = (
    PROCESSED / "manifests/audited_manifest.csv"
)

DUPLICATE_DIR = PROCESSED / "duplicates"

SEED = 42
QUERY_COUNT = 1000
RADIUS = 4
REVIEW_PER_STRATUM = 3


def main():

    start = perf_counter()

    df = pd.read_csv(
        AUDIT_PATH,
        dtype=str,
        keep_default_na=False,
    )

    groups = pd.read_csv(
        DUPLICATE_DIR / "exact_duplicate_groups.csv",
        dtype=str,
        keep_default_na=False,
    )

    # This pilot assumes the observed exact-duplicate results.
    assert not groups["cross_dataset"].eq("1").any()
    assert not groups["cross_signer"].eq("1").any()
    assert not groups["cross_official_split"].eq("1").any()

    conflicting_hashes = set(
        groups.loc[
            groups["label_conflict"] == "1",
            "duplicate_group_id",
        ].str.removeprefix("exact_")
    )

    valid = df.loc[df["is_valid"] == "1"].copy()

    conflicts = valid[
        valid["pixel_sha256"].isin(conflicting_hashes)
    ]

    assert len(conflicts) == 86

    # Temporary inventory only. Nothing is deleted.
    cleaned = valid.loc[
        ~valid["pixel_sha256"].isin(conflicting_hashes)
    ].sort_values(
        ["dataset", "relative_path", "sample_id"]
    ).drop_duplicates(
        "pixel_sha256",
        keep="first",
    )

    print("=" * 65)
    print("PROVISIONAL EXACT CLEANING")
    print("=" * 65)

    original_counts = valid["dataset"].value_counts()
    retained_counts = cleaned["dataset"].value_counts()

    for dataset in sorted(original_counts.index):

        original = int(original_counts[dataset])
        retained = int(retained_counts[dataset])

        print(
            f"{dataset.upper():<8} "
            f"original={original:>8,} | "
            f"excluded={original-retained:>6,} | "
            f"retained={retained:>8,}"
        )

        before = set(
            valid.loc[
                valid["dataset"] == dataset, "label"
            ]
        )

        after = set(
            cleaned.loc[
                cleaned["dataset"] == dataset, "label"
            ]
        )

        assert before == after

    assert len(cleaned) == 460761

    arsl = cleaned.loc[
        cleaned["dataset"] == "arsl"
    ].reset_index(drop=True)

    assert len(arsl) == 48334

    print("\nClass coverage preserved: PASSED")

    print("\nARS L CLASS COUNTS AFTER PROVISIONAL CLEANING")

    print(
        arsl["label"].value_counts().sort_index()
    )

    print("\nUNUSUAL ARSL IMAGES: EXACT GROUP SIZES")

    original_arsl = valid[
        valid["dataset"] == "arsl"
    ].copy()

    sizes = original_arsl["pixel_sha256"].value_counts()

    unusual = original_arsl.loc[
        (original_arsl["mode"] != "L")
        | (original_arsl["width"] == "768")
        | (original_arsl["height"] == "1024")
    ].copy()

    unusual["exact_group_size"] = (
        unusual["pixel_sha256"].map(sizes)
    )

    print(
        unusual[
            [
                "relative_path",
                "label",
                "mode",
                "exact_group_size",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("ARSL NEAR-DUPLICATE PILOT")
    print("=" * 65)

    hashes = [
        int(value, 16)
        for value in arsl["dhash"]
    ]

    index_start = perf_counter()

    index = HammingIndex(hashes)

    bucket_sizes = index.bucket_sizes()

    print("Indexed images:", len(hashes))
    print("Total index buckets:", len(bucket_sizes))
    print("Largest bucket:", max(bucket_sizes))
    print(
        "Index construction time:",
        round(perf_counter() - index_start, 2),
        "seconds",
    )

    rng = random.Random(SEED)

    queries = sorted(
        rng.sample(
            range(len(arsl)),
            min(QUERY_COUNT, len(arsl)),
        )
    )

    query_set = set(queries)

    labels = arsl["label"].tolist()
    paths = arsl["relative_path"].tolist()
    sample_ids = arsl["sample_id"].tolist()

    counts = Counter()
    review_samples = defaultdict(list)

    queries_with_matches = 0

    search_start = perf_counter()

    for number, query_id in enumerate(
        queries,
        start=1,
    ):

        has_match = False

        matches = index.search(
            hashes[query_id],
            radius=RADIUS,
        )

        for candidate_id, distance in matches:

            if candidate_id == query_id:
                continue

            has_match = True

            # Avoid counting a pair twice when both
            # endpoints belong to the query sample.
            if (
                candidate_id in query_set
                and candidate_id < query_id
            ):
                continue

            relation = (
                "same_label"
                if labels[query_id] == labels[candidate_id]
                else "different_label"
            )

            key = (distance, relation)

            counts[key] += 1

            row = {
                "distance": distance,
                "relation": relation,
                "sample_id_a": sample_ids[query_id],
                "sample_id_b": sample_ids[candidate_id],
                "label_a": labels[query_id],
                "label_b": labels[candidate_id],
                "path_a": paths[query_id],
                "path_b": paths[candidate_id],
            }

            # Reservoir sample for manual visual review.
            reservoir = review_samples[key]

            if len(reservoir) < REVIEW_PER_STRATUM:

                reservoir.append(row)

            else:

                position = rng.randrange(counts[key])

                if position < REVIEW_PER_STRATUM:
                    reservoir[position] = row

        queries_with_matches += int(has_match)

        if number % 100 == 0:

            print(
                f"Queries processed: {number:,} | "
                f"Pairs detected: {sum(counts.values()):,}",
                flush=True,
            )

    search_time = perf_counter() - search_start

    print("\nCANDIDATE DISTRIBUTION")

    print(
        f"{'Distance':<12}"
        f"{'Same label':>15}"
        f"{'Different label':>20}"
    )

    for distance in range(RADIUS + 1):

        print(
            f"{distance:<12}"
            f"{counts[distance, 'same_label']:>15,}"
            f"{counts[distance, 'different_label']:>20,}"
        )

    print("\nQueries:", len(queries))
    print("Queries with matches:", queries_with_matches)
    print("Candidate pairs:", sum(counts.values()))

    print(f"Search time: {search_time:.2f} seconds")

    print(
        f"Query throughput: "
        f"{len(queries) / search_time:.2f} queries/second"
    )

    rows = [
        row
        for key in sorted(review_samples)
        for row in review_samples[key]
    ]

    columns = [
        "distance",
        "relation",
        "sample_id_a",
        "sample_id_b",
        "label_a",
        "label_b",
        "path_a",
        "path_b",
    ]

    output_path = (
        DUPLICATE_DIR / "arsl_near_duplicate_review.csv"
    )

    pd.DataFrame(
        rows,
        columns=columns,
    ).to_csv(output_path, index=False)

    print("\nReview pairs exported:", len(rows))
    print("Review file:", output_path)

    print(f"Total elapsed: {perf_counter() - start:.2f} seconds")

    print("\nNo images have been permanently excluded.")
    print("Near-duplicate pilot: COMPLETED")


if __name__ == "__main__":
    main()
