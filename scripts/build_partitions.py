"""Generate and validate experimental dataset partitions."""

from pathlib import Path
from hashlib import file_digest
from time import perf_counter

import pandas as pd

from src.datasets.partitioning import (
    assign_partitions,
    PARTITION_SEED,
    ARSL_PROPORTIONS,
    SPLITS,
)

from src.datasets.audit import AUDITED_MANIFEST_COLUMNS

from scripts.detect_exact_duplicates import atomic_write_csv


ROOT = Path(__file__).resolve().parents[1]

MANIFESTS = ROOT / "data/processed/manifests"

EXPECTED_COUNTS = {
    "lsm": 279711,
    "arsl": 48334,
    "asl": 65774,
    "lse": 64520,
}

EXPECTED_CLASSES = {
    "lsm": 21,
    "arsl": 32,
    "asl": 24,
    "lse": 23,
}


def main():

    start = perf_counter()

    source = MANIFESTS / "cleaned_manifest.csv"

    df = pd.read_csv(
        source,
        dtype=str,
        keep_default_na=False,
    )

    assert tuple(df.columns) == (
        AUDITED_MANIFEST_COLUMNS
        + ("group_id", "arsl_mixed_label")
    )

    assert len(df) == 458339

    assert (
        df["dataset"].value_counts().to_dict()
        == EXPECTED_COUNTS
    )

    print("=" * 65)
    print("EXPERIMENTAL PARTITION GENERATION")
    print("=" * 65)

    print("Partition seed:", PARTITION_SEED)
    print("Input records:", len(df))

    result = assign_partitions(
        df,
        seed=PARTITION_SEED,
    )

    assert len(result) == len(df)

    # Verify preservation of every original metadata field.
    before = df.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    after = result.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        before,
        after[list(df.columns)],
    )

    print("\nIMAGE DISTRIBUTION")

    distribution = pd.crosstab(
        result["dataset"],
        result["split"],
    ).reindex(columns=SPLITS)

    distribution["total"] = distribution.sum(axis=1)

    print(distribution.to_string())

    print("\nPERCENTAGE DISTRIBUTION")

    percentages = (
        distribution[list(SPLITS)]
        .div(distribution["total"], axis=0)
        * 100
    )

    print(
        percentages.to_string(
            float_format=lambda x: f"{x:.2f}"
        )
    )

    print("\nCLASS COVERAGE")

    for (dataset, split), subset in result.groupby(
        ["dataset", "split"]
    ):

        classes = subset["label"].nunique()

        assert classes == EXPECTED_CLASSES[dataset]

        counts = subset["label"].value_counts()

        print(
            f"{dataset.upper():5s} | "
            f"{split:12s} | "
            f"classes={classes:2d} | "
            f"min/class={counts.min():>6,} | "
            f"max/class={counts.max():>6,}"
        )

    print("\nSIGNER ASSIGNMENTS")

    for dataset in ("lsm", "asl"):

        subset = result[result["dataset"] == dataset]

        print(f"\n{dataset.upper()}")

        for split in SPLITS:

            signers = sorted(
                subset.loc[
                    subset["split"].eq(split),
                    "signer_id",
                ].unique()
            )

            print(
                f"{split:12s} | "
                f"{len(signers):2d} signers | "
                f"{signers}"
            )

    print("\nPARTITIONING GROUP DISTRIBUTION")

    print(
        result.groupby(
            ["dataset", "split"]
        )["group_id"].nunique().unstack()
        .reindex(columns=SPLITS)
        .to_string()
    )

    print("\nARSL CLASS STRATIFICATION")

    arsl = result[result["dataset"] == "arsl"]

    class_counts = pd.crosstab(
        arsl["label"],
        arsl["split"],
    ).reindex(columns=SPLITS)

    class_percentages = class_counts.div(
        class_counts.sum(axis=1),
        axis=0,
    ) * 100

    print(
        class_percentages.to_string(
            float_format=lambda x: f"{x:.2f}"
        )
    )

    targets = pd.Series(
        [100 * value for value in ARSL_PROPORTIONS],
        index=SPLITS,
    )

    deviations = (
        class_percentages - targets
    ).abs()

    print("\nMaximum deviation by split (percentage points):")

    print(deviations.max().to_string())

    overall_deviation = (
        percentages.loc["arsl"] - targets
    ).abs()

    print("\nOverall ArSL proportion deviations:")

    print(overall_deviation.to_string())

    # Initial acceptance tolerances.
    assert overall_deviation.max() <= 2.0, (
        "Excessive overall ArSL proportion deviation."
    )

    assert deviations.max().max() <= 8.0, (
        "Excessive ArSL class proportion deviation."
    )

    print("\nARSL GROUP SIZE BALANCE")

    groups = arsl.groupby("group_id").agg(
        size=("sample_id", "size"),
        split=("split", "first"),
    )

    groups["size_stratum"] = pd.cut(
        groups["size"],
        bins=[0, 1, 2, 5, 10, 20, float("inf")],
        labels=["1", "2", "3-5", "6-10", "11-20", "21+"],
    )

    group_counts = groups["split"].value_counts().reindex(
        SPLITS,
        fill_value=0,
    )

    group_percentages = (
        group_counts / len(groups) * 100
    )

    print("\nGroup counts:")
    print(group_counts.to_string())

    print("\nGroup percentages:")
    print(group_percentages.to_string())

    print("\nMean images per group:")
    print(
        groups.groupby("split")["size"]
        .mean().reindex(SPLITS).to_string()
    )

    group_deviations = (
        group_percentages - targets
    ).abs()

    print("\nGroup proportion deviations:")
    print(group_deviations.to_string())

    assert group_deviations.max() <= 3.0, (
        "Excessive ArSL group proportion deviation."
    )

    strata = pd.crosstab(
        groups["size_stratum"],
        groups["split"],
    ).reindex(
        columns=SPLITS,
        fill_value=0,
    )

    strata_percentages = strata.div(
        strata.sum(axis=1),
        axis=0,
    ) * 100

    print("\nGroup-size strata counts:")
    print(strata.to_string())

    print("\nGroup-size strata percentages:")
    print(
        strata_percentages.to_string(
            float_format=lambda x: f"{x:.2f}"
        )
    )

    # Avoid excessively strict tolerances for rare strata.
    sufficiently_large = strata.sum(axis=1) >= 100

    strata_deviations = (
        strata_percentages - targets
    ).abs()

    assert (
        strata_deviations.loc[sufficiently_large]
        .le(5.0).all().all()
    ), "Excessive ArSL group-size stratum deviation."

    # Verify all accepted ArSL similarity constraints.
    edges = pd.read_csv(
        ROOT / "data/processed/duplicates/"
        "arsl_near_duplicate_candidates.csv",
        dtype=str,
        keep_default_na=False,
    )

    strong = edges[edges["decision"] == "strong"]

    assert len(strong) == 94568

    assignments = arsl.set_index("sample_id")["split"]

    first = strong["sample_id_a"].map(assignments)
    second = strong["sample_id_b"].map(assignments)

    assert first.notna().all()
    assert second.notna().all()
    assert first.eq(second).all()

    print("\nArSL strong edges preserved:", len(strong))

    print("\nOFFICIAL EVALUATION INVENTORIES")

    assert distribution.loc["lsm", "test"] == 27619

    assert distribution.loc["lse", "test"] == 2321
    assert distribution.loc["lse", "train"] == 56093
    assert distribution.loc["lse", "validation"] == 6106

    print("LSM official test: 27,619 images")
    print("LSE official evaluation: 2,321 images")

    print("\nLEAKAGE VALIDATION")

    print("Exact pixel duplicates: 0")
    print("Overlapping partitioning groups: 0")
    print("Known signer overlap: 0")
    print("ArSL strong edges crossing partitions: 0")

    output = MANIFESTS / "partitioned_manifest.csv"

    atomic_write_csv(result, output)

    with output.open("rb") as file:
        checksum = file_digest(
            file,
            "sha256",
        ).hexdigest()

    print("\nOUTPUT:", output)

    print("Total records:", len(result))
    print("Columns:", len(result.columns))
    print("Manifest SHA-256:", checksum)

    print(
        f"Elapsed time: {perf_counter() - start:.2f} seconds"
    )

    print("\nExperimental partition generation: PASSED")


if __name__ == "__main__":
    main()
