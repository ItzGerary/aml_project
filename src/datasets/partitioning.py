"""Deterministic and leakage-aware experimental partitioning."""

import numpy as np
import pandas as pd


PARTITION_SEED = 42

SPLITS = ("train", "validation", "test")

ARSL_PROPORTIONS = (0.70, 0.15, 0.15)

DATASETS = {"lsm", "arsl", "asl", "lse"}


def stratify_groups(
    df,
    proportions=ARSL_PROPORTIONS,
    seed=PARTITION_SEED,
):
    """Allocate complete groups using class and size targets."""

    proportions = np.asarray(
        proportions,
        dtype=np.float64,
    )

    if (
        proportions.shape != (3,)
        or not np.isfinite(proportions).all()
        or np.any(proportions <= 0)
        or not np.isclose(proportions.sum(), 1.0)
    ):
        raise ValueError("Invalid split proportions.")

    # Rows are groups; columns are language-specific labels.
    table = pd.crosstab(
        df["group_id"],
        df["label"],
    ).sort_index().sort_index(axis=1)

    if len(table) < 3:
        raise ValueError("At least three groups are required.")

    counts = table.to_numpy(dtype=np.float64)

    sizes = counts.sum(axis=1)

    class_totals = counts.sum(axis=0)

    class_targets = (
        proportions[:, None]
        * class_totals[None, :]
    )

    size_targets = proportions * sizes.sum()

    assigned_classes = np.zeros_like(class_targets)

    assigned_sizes = np.zeros(3, dtype=np.float64)

    rng = np.random.default_rng(seed)

    # Balance the number of groups as well as images.
    group_targets = proportions * len(sizes)
    assigned_groups = np.zeros(3, dtype=np.float64)

    # Group-size strata:
    # 1, 2, 3-5, 6-10, 11-20, and 21+ images.
    size_bins = np.digitize(
        sizes,
        bins=[2, 3, 6, 11, 21],
    )

    bin_totals = np.bincount(
        size_bins,
        minlength=6,
    )

    bin_targets = (
        proportions[:, None]
        * bin_totals[None, :]
    )

    assigned_bins = np.zeros_like(bin_targets)

    # Reproducibly shuffle groups to avoid systematic
    # concentration of large groups in smaller partitions.
    order = rng.permutation(len(sizes))

    assignments = {}

    for index in order:

        group_counts = counts[index]
        group_size = sizes[index]

        current_class_error = (
            (assigned_classes - class_targets)
            / class_targets
        ) ** 2

        proposed_class_error = (
            (
                assigned_classes
                + group_counts[None, :]
                - class_targets
            )
            / class_targets
        ) ** 2

        class_delta = (
            proposed_class_error
            - current_class_error
        ).mean(axis=1)

        current_size_error = (
            (assigned_sizes - size_targets)
            / size_targets
        ) ** 2

        proposed_size_error = (
            (
                assigned_sizes
                + group_size
                - size_targets
            )
            / size_targets
        ) ** 2

        size_delta = (
            proposed_size_error
            - current_size_error
        )

        group_delta = (
            (
                (assigned_groups + 1 - group_targets)
                / group_targets
            ) ** 2
            -
            (
                (assigned_groups - group_targets)
                / group_targets
            ) ** 2
        )

        bucket = size_bins[index]

        current_bin = assigned_bins[:, bucket]
        target_bin = bin_targets[:, bucket]

        bin_delta = (
            (
                (current_bin + 1 - target_bin)
                / target_bin
            ) ** 2
            -
            (
                (current_bin - target_bin)
                / target_bin
            ) ** 2
        )

        # Weight relative errors by desired partition size.
        # This reduces bias toward smaller partitions.
        scores = proportions * (
            2.0 * class_delta
            + size_delta
            + group_delta
            + bin_delta
        )

        best = int(np.argmin(scores))

        assigned_classes[best] += group_counts
        assigned_sizes[best] += group_size
        assigned_groups[best] += 1
        assigned_bins[best, bucket] += 1

        assignments[table.index[index]] = SPLITS[best]

    result = df["group_id"].map(assignments)

    if result.isna().any():
        raise ValueError("Unassigned similarity group.")

    return result


def partition_lsm(df, seed=PARTITION_SEED):
    """Preserve official test signers and select validation signers."""

    if set(df["official_split"]) != {"train", "test"}:
        raise ValueError("Unexpected LSM official partitions.")

    train_signers = sorted(
        df.loc[
            df["official_split"].eq("train"),
            "signer_id",
        ].unique()
    )

    test_signers = set(
        df.loc[
            df["official_split"].eq("test"),
            "signer_id",
        ]
    )

    if len(train_signers) != 18:
        raise ValueError("Expected 18 LSM development signers.")

    if test_signers != {"S18", "S20"}:
        raise ValueError("Unexpected LSM test signers.")

    if set(train_signers) & test_signers:
        raise ValueError("LSM signer overlap.")

    if df["signer_id"].eq("").any():
        raise ValueError("Missing LSM signer identifier.")

    rng = np.random.default_rng(seed)

    validation_signers = set(
        rng.choice(
            train_signers,
            size=3,
            replace=False,
        ).tolist()
    )

    result = pd.Series(
        "train",
        index=df.index,
        dtype=object,
    )

    result.loc[
        df["signer_id"].isin(validation_signers)
    ] = "validation"

    result.loc[
        df["official_split"].eq("test")
    ] = "test"

    return result


def partition_asl(df, seed=PARTITION_SEED):
    """Assign three training, one validation and one test signer."""

    signers = sorted(df["signer_id"].unique())

    if signers != ["A", "B", "C", "D", "E"]:
        raise ValueError("Unexpected ASL signer inventory.")

    rng = np.random.default_rng(seed)

    shuffled = rng.permutation(signers).tolist()

    assignments = {
        signer: "train"
        for signer in shuffled[:3]
    }

    assignments[shuffled[3]] = "validation"
    assignments[shuffled[4]] = "test"

    return df["signer_id"].map(assignments)


def partition_lse(df):
    """Preserve cleaned official partitions."""

    assignments = {
        "train": "train",
        "validation": "validation",
        "evaluation": "test",
    }

    result = df["official_split"].map(assignments)

    if result.isna().any():
        raise ValueError("Unknown LSE official partition.")

    return result


def validate_partitions(df):
    """Validate coverage, uniqueness and group isolation."""

    if set(df["dataset"]) != DATASETS:
        raise ValueError("Unexpected dataset inventory.")

    if not df["sample_id"].is_unique:
        raise ValueError("Duplicate sample IDs.")

    if not df["pixel_sha256"].is_unique:
        raise ValueError("Duplicate pixel hashes.")

    if (
        df["group_id"].isna().any()
        or df["group_id"].eq("").any()
    ):
        raise ValueError("Missing partitioning groups.")

    if not df["split"].isin(SPLITS).all():
        raise ValueError("Invalid experimental partition.")

    group_overlap = df.groupby(
        ["dataset", "group_id"]
    )["split"].nunique()

    if group_overlap.gt(1).any():
        raise ValueError("Partitioning group leakage.")

    for dataset, group in df.groupby("dataset"):

        expected_classes = set(group["label"])

        for split in SPLITS:

            subset = group.loc[
                group["split"].eq(split)
            ]

            missing = (
                expected_classes - set(subset["label"])
            )

            if missing:
                raise ValueError(
                    f"Missing classes in {dataset}/{split}: "
                    f"{sorted(missing)}"
                )

    for dataset, expected in (
        ("lsm", {"train": 15, "validation": 3, "test": 2}),
        ("asl", {"train": 3, "validation": 1, "test": 1}),
    ):

        group = df.loc[df["dataset"].eq(dataset)]

        if group["signer_id"].eq("").any():
            raise ValueError("Missing signer identifier.")

        overlap = group.groupby(
            "signer_id"
        )["split"].nunique()

        if overlap.gt(1).any():
            raise ValueError("Signer leakage.")

        counts = group.groupby(
            "split"
        )["signer_id"].nunique().to_dict()

        if counts != expected:
            raise ValueError("Unexpected signer allocation.")

    lsm = df.loc[df["dataset"].eq("lsm")]

    if not lsm["official_split"].eq("test").eq(
        lsm["split"].eq("test")
    ).all():
        raise ValueError("LSM official test inventory changed.")

    lse = df.loc[df["dataset"].eq("lse")]

    if not lse["split"].eq(partition_lse(lse)).all():
        raise ValueError("LSE official partitions changed.")


def assign_partitions(df, seed=PARTITION_SEED):
    """Generate the complete experimental partition inventory."""

    result = df.sort_values(
        ["dataset", "relative_path", "sample_id"]
    ).reset_index(drop=True).copy()

    if set(result["dataset"]) != DATASETS:
        raise ValueError("Unexpected dataset inventory.")

    result["split"] = ""

    for dataset in ("lsm", "arsl", "asl", "lse"):

        mask = result["dataset"].eq(dataset)

        subset = result.loc[mask]

        if dataset == "lsm":
            assigned = partition_lsm(subset, seed)

        elif dataset == "arsl":
            assigned = stratify_groups(subset, seed=seed)

        elif dataset == "asl":
            assigned = partition_asl(subset, seed)

        else:
            assigned = partition_lse(subset)

        result.loc[mask, "split"] = assigned

    validate_partitions(result)

    return result
