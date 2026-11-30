"""Generate and validate the final experimental inventory."""

from pathlib import Path
from time import perf_counter

import pandas as pd

from src.datasets.cleaning import clean_inventory
from src.datasets.audit import AUDITED_MANIFEST_COLUMNS
from scripts.detect_exact_duplicates import atomic_write_csv


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
MANIFESTS = PROCESSED / "manifests"

EXPECTED_COUNTS = {
    "lsm": 279711,
    "arsl": 48334,
    "asl": 65774,
    "lse": 64520,
}


def main():

    start = perf_counter()

    print("=" * 65)
    print("FINAL EXPERIMENTAL INVENTORY CLEANING")
    print("=" * 65)

    audit = pd.read_csv(
        MANIFESTS / "audited_manifest.csv",
        dtype=str,
        keep_default_na=False,
    )

    edges = pd.read_csv(
        PROCESSED / "duplicates/"
        "arsl_near_duplicate_candidates.csv",
        dtype=str,
        keep_default_na=False,
    )

    assert tuple(audit.columns) == AUDITED_MANIFEST_COLUMNS
    assert len(audit) == 466481

    assert edges["decision"].value_counts().to_dict() == {
        "strong": 94568,
        "review": 44727,
    }

    cleaned, excluded = clean_inventory(audit, edges)

    print("\nDATASET INVENTORY")

    for dataset, original in audit.groupby("dataset"):

        retained = cleaned.loc[
            cleaned["dataset"].eq(dataset)
        ]

        print(
            f"{dataset.upper():5s} | "
            f"original={len(original):>8,} | "
            f"excluded={len(original)-len(retained):>6,} | "
            f"retained={len(retained):>8,}"
        )

        assert set(original["label"]) == set(retained["label"]), (
            f"Class coverage changed: {dataset}"
        )

    assert cleaned["dataset"].value_counts().to_dict() == (
        EXPECTED_COUNTS
    )

    assert len(cleaned) == 458339
    assert len(excluded) == 8142

    print("\nEXCLUSIONS BY REASON")

    reasons = excluded["exclusion_reason"].value_counts()

    print(reasons.to_string())

    assert reasons.to_dict() == {
        "exact_redundant": 5634,
        "lse_evaluation_recording_hint_overlap": 2422,
        "exact_label_conflict": 86,
    }

    print("\nEXCLUSIONS BY DATASET")

    print(pd.crosstab(
        excluded["dataset"],
        excluded["exclusion_reason"],
    ).to_string())

    # Preserve official evaluation inventories.
    for dataset, partition in (
        ("lsm", "test"),
        ("lse", "evaluation"),
    ):

        before = audit.loc[
            audit["dataset"].eq(dataset)
            & audit["official_split"].eq(partition),
            "sample_id",
        ]

        after = cleaned.loc[
            cleaned["dataset"].eq(dataset)
            & cleaned["official_split"].eq(partition),
            "sample_id",
        ]

        assert set(before) == set(after)

        print(
            f"\n{dataset.upper()} official evaluation "
            f"preserved: {len(after):,} images"
        )

    print("\nOFFICIAL PARTITION COVERAGE")

    official = cleaned.loc[
        cleaned["official_split"].ne("")
    ]

    for (dataset, split), group in official.groupby(
        ["dataset", "official_split"]
    ):

        expected_labels = set(
            audit.loc[
                audit["dataset"].eq(dataset),
                "label",
            ]
        )

        missing = expected_labels - set(group["label"])

        print(
            f"{dataset:5s} | {split:12s} | "
            f"images={len(group):>8,} | "
            f"classes={group['label'].nunique()} | "
            f"missing={sorted(missing)}"
        )

        assert not missing, (
            f"Missing classes in {dataset}/{split}: {missing}"
        )

    # Verify ArSL grouping constraints.
    arsl = cleaned.loc[
        cleaned["dataset"].eq("arsl")
    ]

    arsl_group_map = arsl.set_index(
        "sample_id"
    )["group_id"]

    strong = edges.loc[
        edges["decision"].eq("strong")
    ]

    first_groups = strong["sample_id_a"].map(arsl_group_map)
    second_groups = strong["sample_id_b"].map(arsl_group_map)

    assert first_groups.notna().all()
    assert second_groups.notna().all()
    assert first_groups.eq(second_groups).all()

    arsl_sizes = arsl.groupby("group_id").size()

    assert len(arsl_sizes) == 17743
    assert int(arsl_sizes.max()) == 54

    assert int(arsl["arsl_mixed_label"].sum()) == 170

    mixed_groups = arsl.loc[
        arsl["arsl_mixed_label"].eq(1),
        "group_id",
    ].nunique()

    assert mixed_groups == 13

    # Verify LSE official partitions.
    lse = cleaned.loc[
        cleaned["dataset"].eq("lse")
    ]

    assert lse["official_split"].value_counts().to_dict() == {
        "train": 56093,
        "validation": 6106,
        "evaluation": 2321,
    }

    assert (
        lse.groupby("group_id")[
            "official_split"
        ].nunique() <= 1
    ).all()

    # Verify LSM signer separation.
    lsm = cleaned.loc[
        cleaned["dataset"].eq("lsm")
    ]

    assert (
        lsm.groupby("signer_id")[
            "official_split"
        ].nunique() == 1
    ).all()

    # Ensure every audited image is accounted for.
    retained_ids = set(cleaned["sample_id"])
    excluded_ids = set(excluded["sample_id"])

    assert retained_ids.isdisjoint(excluded_ids)

    assert (
        retained_ids | excluded_ids
    ) == set(audit["sample_id"])

    assert cleaned["pixel_sha256"].is_unique

    print("\nPARTITIONING GROUP SUMMARY")

    for dataset, group in cleaned.groupby("dataset"):

        sizes = group.groupby("group_id").size()

        print(
            f"{dataset.upper():5s} | "
            f"groups={len(sizes):>8,} | "
            f"largest={int(sizes.max()):>8,}"
        )

    print("\nARSL GROUP VALIDATION")

    print("Partitioning units:", len(arsl_sizes))
    print("Mixed-label components:", mixed_groups)
    print("Images in mixed-label components:", 170)
    print("Strong edges preserved:", len(strong))

    print("\nAll inventory and grouping checks: PASSED")

    # Publish outputs only after validation.
    cleaned_path = MANIFESTS / "cleaned_manifest.csv"
    excluded_path = MANIFESTS / "excluded_manifest.csv"

    atomic_write_csv(cleaned, cleaned_path)
    atomic_write_csv(excluded, excluded_path)

    print("\nOUTPUT FILES")
    print(cleaned_path)
    print(excluded_path)

    print("\nTotal retained:", len(cleaned))
    print("Total excluded:", len(excluded))

    print(
        f"Elapsed time: {perf_counter() - start:.2f} seconds"
    )

    print("\nNo raw files were modified or deleted.")
    print("Final experimental inventory cleaning: PASSED")


if __name__ == "__main__":
    main()
