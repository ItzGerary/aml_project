"""Generate reproducible nested low-resource training subsets."""

from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.datasets.sampling import (
    build_ranked_samples,
    select_budget,
    SAMPLING_SEEDS,
    SHOT_BUDGETS,
    DATASETS,
)

from scripts.detect_exact_duplicates import atomic_write_csv


ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "data/processed/manifests/"
    "partitioned_manifest.csv"
)

OUTPUT = ROOT / "data/splits"

EXPECTED_PARTITION_HASH = (
    "093e4c4ff65443ac188e697b3026a69f"
    "5e1642cc02b55fc5bb52cd626ab4f0ea"
)

EXPECTED_CLASSES = {
    "lsm": 21,
    "arsl": 32,
    "asl": 24,
    "lse": 23,
}

EXPECTED_TRAIN_COUNTS = {
    "lsm": 209034,
    "arsl": 33941,
    "asl": 39329,
    "lse": 56093,
}


def fingerprint(path):

    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def validate_subset(selected, train, shots):

    assert selected["sample_id"].is_unique

    merged = selected.merge(
        train,
        on=["sample_id", "dataset", "label"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    assert merged["_merge"].eq("both").all()
    assert merged["split"].eq("train").all()

    counts = merged.groupby(
        ["dataset", "label"]
    ).size()

    assert len(counts) == 100
    assert counts.eq(shots).all()

    expected_counts = {
        dataset: classes * shots
        for dataset, classes
        in EXPECTED_CLASSES.items()
    }

    assert (
        merged["dataset"].value_counts().to_dict()
        == expected_counts
    )

    available = train.groupby(
        ["dataset", "label"]
    )["sampling_unit"].nunique()

    achieved = merged.groupby(
        ["dataset", "label"]
    )["sampling_unit"].nunique()

    expected = available.clip(upper=shots)

    assert achieved.index.equals(expected.index)

    failures = achieved.loc[
        achieved.ne(expected)
    ]

    assert failures.empty, (
        f"Sampling diversity constraint failed: "
        f"{failures.to_dict()}"
    )

    return merged


def main():

    start = perf_counter()

    source_hash = fingerprint(SOURCE)

    assert source_hash == EXPECTED_PARTITION_HASH, (
        "Frozen partition fingerprint mismatch."
    )

    columns = [
        "sample_id",
        "dataset",
        "label",
        "split",
        "group_id",
        "signer_id",
        "collection_id",
        "recording_hint",
        "frame_index",
        "arsl_mixed_label",
    ]

    inventory = pd.read_csv(
        SOURCE,
        dtype=str,
        keep_default_na=False,
        usecols=columns,
    )

    assert len(inventory) == 458339

    train = inventory.loc[
        inventory["split"].eq("train")
    ].copy()

    assert (
        train["dataset"].value_counts().to_dict()
        == EXPECTED_TRAIN_COUNTS
    )

    assert (
        train.groupby("dataset")["label"]
        .nunique().to_dict()
        == EXPECTED_CLASSES
    )

    # For LSM and ASL, group_id represents the signer.
    # For ArSL, it represents the similarity component.
    train["sampling_unit"] = train["group_id"]

    # LSE photographs with unknown recording identity
    # constitute one separate sampling pool per class.
    lse_mask = train["dataset"].eq("lse")

    train.loc[lse_mask, "sampling_unit"] = (
        train.loc[lse_mask, "recording_hint"]
        .replace("", "__unknown_photographs__")
    )

    print("=" * 65)
    print("PERMANENT LOW-RESOURCE SUBSET GENERATION")
    print("=" * 65)

    print("Partition SHA-256:", source_hash)
    print("Training inventory:", len(train))

    print("\nLSM TRAINING SIGNER AVAILABILITY")

    lsm = train.loc[
        train["dataset"].eq("lsm")
    ]

    signer_counts = lsm.groupby(
        "label"
    )["signer_id"].nunique()

    print(signer_counts.to_string())

    ranked_parts = []
    artifacts = {}

    for seed in SAMPLING_SEEDS:

        ranked = build_ranked_samples(
            inventory,
            seed=seed,
            max_shots=20,
        )

        assert len(ranked) == 2000

        for _, group in ranked.groupby(
            ["dataset", "label"]
        ):

            assert sorted(
                group["sample_rank"].tolist()
            ) == list(range(1, 21))

        ranked_parts.append(ranked)

        print(f"\nSAMPLING SEED: {seed}")

        for shots in SHOT_BUDGETS:

            selected = select_budget(ranked, shots)

            merged = validate_subset(
                selected, train, shots
            )

            print(f"\n{shots}-SHOT RESULTS")

            for dataset in DATASETS:

                subset = selected.loc[
                    selected["dataset"].eq(dataset)
                ].reset_index(drop=True)

                metadata = merged.loc[
                    merged["dataset"].eq(dataset)
                ]

                diversity = metadata.groupby(
                    "label"
                )["sampling_unit"].nunique()

                filename = (
                    f"low_resource_{dataset}_"
                    f"{shots}shot_seed{seed}.csv"
                )

                artifacts[filename] = subset

                print(
                    f"{dataset.upper():5s} | "
                    f"images={len(subset):4d} | "
                    f"min_units={diversity.min():2d} | "
                    f"mean_units={diversity.mean():.2f} | "
                    f"max_units={diversity.max():2d}"
                )

        # Every 5-shot subset must be contained in
        # its corresponding 20-shot subset.
        for dataset in DATASETS:

            five = artifacts[
                f"low_resource_{dataset}_5shot_seed{seed}.csv"
            ]

            twenty = artifacts[
                f"low_resource_{dataset}_20shot_seed{seed}.csv"
            ]

            assert set(five["sample_id"]) < set(
                twenty["sample_id"]
            )

    canonical = pd.concat(
        ranked_parts,
        ignore_index=True,
    )

    assert len(canonical) == 6000

    assert not canonical.duplicated(
        ["sampling_seed", "sample_id"]
    ).any()

    assert len(artifacts) == 24

    assert sum(
        len(frame) for frame in artifacts.values()
    ) == 7500

    artifacts["low_resource_ranked.csv"] = canonical

    # Write only after all sampling validations pass.
    OUTPUT.mkdir(parents=True, exist_ok=True)

    for filename, frame in sorted(artifacts.items()):

        atomic_write_csv(
            frame,
            OUTPUT / filename,
        )

    print("\nFINAL VALIDATION")

    print("Individual subsets:", len(artifacts) - 1)
    print("Canonical ranked records:", len(canonical))
    print("Total generated CSV files:", len(artifacts))
    print("Non-training observations: 0")
    print("Repeated IDs within subsets: 0")
    print("Nested subset constraints: PASSED")
    print("Sampling diversity constraints: PASSED")

    print("\nCanonical manifest SHA-256:")

    print(
        fingerprint(
            OUTPUT / "low_resource_ranked.csv"
        )
    )

    print(
        f"\nElapsed time: "
        f"{perf_counter() - start:.2f} seconds"
    )

    print("\nLow-resource subset generation: PASSED")


if __name__ == "__main__":
    main()
