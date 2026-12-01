"""Tests for deterministic experimental partitions."""

from hashlib import sha256

import pandas as pd
import pytest

from src.datasets.partitioning import (
    assign_partitions,
    stratify_groups,
    validate_partitions,
)


@pytest.fixture
def inventory():

    rows = []

    def add(dataset, group, label, signer="", official=""):

        sid = f"{dataset}-{group}-{label}"

        rows.append({
            "sample_id": sid,
            "dataset": dataset,
            "relative_path": f"{dataset}/{sid}.jpg",
            "label": label,
            "group_id": f"{dataset}:{group}",
            "signer_id": signer,
            "official_split": official,
            "pixel_sha256": sha256(
                sid.encode()
            ).hexdigest(),
        })

    # LSM: 20 signers.
    for i in range(1, 21):

        signer = f"S{i}"

        official = (
            "test" if i in (18, 20) else "train"
        )

        for label in ("A", "B"):
            add("lsm", signer, label, signer, official)

    # ASL: 5 signers.
    for signer in "ABCDE":

        for label in ("a", "b"):
            add("asl", signer, label, signer)

    # ArSL: 30 groups with two labels each.
    for group in range(30):

        for label in ("ain", "ra"):
            add("arsl", group, label)

    # LSE: existing official partitions.
    for split in ("train", "validation", "evaluation"):

        for label in ("A", "B"):
            add("lse", split, label, official=split)

    return pd.DataFrame(rows)


def test_all_samples_preserved(inventory):

    result = assign_partitions(inventory)

    assert len(result) == len(inventory)

    assert set(result["sample_id"]) == set(
        inventory["sample_id"]
    )


def test_deterministic_partitioning(inventory):

    first = assign_partitions(inventory, seed=42)

    second = assign_partitions(
        inventory.sample(frac=1, random_state=123),
        seed=42,
    )

    pd.testing.assert_frame_equal(first, second)


def test_lsm_signer_counts(inventory):

    result = assign_partitions(inventory)

    lsm = result[result["dataset"] == "lsm"]

    assert lsm.groupby(
        "split"
    )["signer_id"].nunique().to_dict() == {
        "train": 15,
        "validation": 3,
        "test": 2,
    }

    assert set(
        lsm.loc[lsm["split"] == "test", "signer_id"]
    ) == {"S18", "S20"}


def test_asl_signer_counts(inventory):

    result = assign_partitions(inventory)

    asl = result[result["dataset"] == "asl"]

    assert asl.groupby(
        "split"
    )["signer_id"].nunique().to_dict() == {
        "train": 3,
        "validation": 1,
        "test": 1,
    }


def test_lse_official_partitions(inventory):

    result = assign_partitions(inventory)

    lse = result[result["dataset"] == "lse"]

    expected = lse["official_split"].replace({
        "evaluation": "test"
    })

    assert lse["split"].eq(expected).all()


def test_arsl_mixed_groups_preserved(inventory):

    result = assign_partitions(inventory)

    arsl = result[result["dataset"] == "arsl"]

    assert arsl.groupby(
        "group_id"
    )["split"].nunique().eq(1).all()

    counts = arsl["split"].value_counts(
        normalize=True
    )

    for split, expected in (
        ("train", 0.70),
        ("validation", 0.15),
        ("test", 0.15),
    ):
        assert abs(counts[split] - expected) < 0.10


def test_group_leakage_rejected(inventory):

    result = assign_partitions(inventory)

    mask = result["dataset"].eq("arsl")

    index = result.index[mask][0]

    result.loc[index, "split"] = (
        "test"
        if result.loc[index, "split"] != "test"
        else "train"
    )

    with pytest.raises(
        ValueError, match="group leakage"
    ):
        validate_partitions(result)


def test_missing_class_rejected(inventory):

    mask = (
        inventory["dataset"].eq("lse")
        & inventory["official_split"].eq("evaluation")
        & inventory["label"].eq("B")
    )

    with pytest.raises(
        ValueError, match="Missing classes"
    ):
        assign_partitions(inventory.loc[~mask])


def test_invalid_proportions(inventory):

    arsl = inventory[inventory["dataset"] == "arsl"]

    with pytest.raises(
        ValueError, match="Invalid split proportions"
    ):
        stratify_groups(
            arsl,
            proportions=(0.8, 0.2, 0.2),
        )


def test_duplicate_samples_rejected(inventory):

    duplicated = pd.concat(
        [inventory, inventory.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError, match="Duplicate sample IDs"
    ):
        assign_partitions(duplicated)


def test_group_size_distribution_balanced():
    """Different group sizes should be reasonably balanced."""

    rows = []

    for size in (1, 10):

        for group in range(120):

            label = "ain" if group % 2 == 0 else "ra"

            for _ in range(size):

                rows.append({
                    "group_id": f"{size}-{group}",
                    "label": label,
                })

    df = pd.DataFrame(rows)

    df["split"] = stratify_groups(df, seed=42)

    # Every group must remain intact.
    assert df.groupby("group_id")[
        "split"
    ].nunique().eq(1).all()

    groups = df.groupby("group_id").agg(
        size=("label", "size"),
        split=("split", "first"),
    )

    targets = {
        "train": 0.70,
        "validation": 0.15,
        "test": 0.15,
    }

    # Check each group-size population separately.
    for _, subset in groups.groupby("size"):

        proportions = subset["split"].value_counts(
            normalize=True
        )

        for split, expected in targets.items():

            assert abs(
                proportions.get(split, 0) - expected
            ) <= 0.05
