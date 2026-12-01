"""Tests for nested and diversity-aware low-resource sampling."""

import pandas as pd
import pytest

from src.datasets.sampling import (
    build_ranked_samples,
    select_budget,
)


def make_inventory(dataset):

    rows = []

    def add(
        sid,
        group,
        signer="",
        collection="",
        hint="",
        frame="",
        split="train",
        label="A",
    ):

        rows.append({
            "sample_id": f"{dataset}-{sid}",
            "dataset": dataset,
            "label": label,
            "split": split,
            "group_id": group,
            "signer_id": signer,
            "collection_id": collection,
            "recording_hint": hint,
            "frame_index": frame,
        })

    if dataset == "lsm":

        for signer in range(15):

            for collection in "ABC":

                for image in range(4):

                    add(
                        f"{signer}-{collection}-{image}",
                        group=f"S{signer}",
                        signer=f"S{signer}",
                        collection=collection,
                    )

    elif dataset == "asl":

        for signer in "CDE":

            for image in range(30):

                add(
                    f"{signer}-{image}",
                    group=signer,
                    signer=signer,
                )

    elif dataset == "arsl":

        for group in range(25):

            for image in range(3):

                add(
                    f"{group}-{image}",
                    group=f"group-{group}",
                )

    elif dataset == "lse":

        for recording in range(3):

            for frame in range(40):

                add(
                    f"{recording}-{frame}",
                    group=f"recording-{recording}",
                    hint=f"recording-{recording}",
                    frame=str(frame),
                )

        for photo in range(30):

            add(
                f"photo-{photo}",
                group=f"singleton-{photo}",
            )

    add(
        "validation",
        group="validation",
        split="validation",
    )

    add(
        "test",
        group="test",
        split="test",
    )

    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    "dataset,expected_unique",
    [
        ("lsm", 15),
        ("asl", 3),
        ("arsl", 20),
        ("lse", 4),
    ],
)
def test_nested_budgets(dataset, expected_unique):

    inventory = make_inventory(dataset)

    ranked = build_ranked_samples(inventory)

    five = select_budget(ranked, 5)

    twenty = select_budget(ranked, 20)

    assert len(five) == 5
    assert len(twenty) == 20

    assert twenty["sample_id"].is_unique

    assert set(five["sample_id"]) < set(
        twenty["sample_id"]
    )

    metadata = twenty.merge(
        inventory,
        on=["sample_id", "dataset", "label"],
        validate="one_to_one",
    )

    assert metadata["split"].eq("train").all()

    if dataset in ("lsm", "asl"):

        actual = metadata["signer_id"].nunique()

    elif dataset == "arsl":

        actual = metadata["group_id"].nunique()

    else:

        actual = metadata["recording_hint"].nunique()

    assert actual == expected_unique


def test_reproducibility():

    inventory = make_inventory("arsl")

    first = build_ranked_samples(
        inventory, seed=42
    )

    second = build_ranked_samples(
        inventory.sample(
            frac=1,
            random_state=123,
        ),
        seed=42,
    )

    pd.testing.assert_frame_equal(
        first, second
    )


def test_different_sampling_seeds():

    inventory = make_inventory("arsl")

    first = build_ranked_samples(
        inventory, seed=42
    )

    second = build_ranked_samples(
        inventory, seed=123
    )

    assert set(first["sample_id"]) != set(
        second["sample_id"]
    )


def test_lsm_collection_diversity():

    inventory = make_inventory("lsm")

    ranked = build_ranked_samples(inventory)

    selected = ranked.merge(
        inventory,
        on=["sample_id", "dataset", "label"],
    )

    first_five = selected.loc[
        selected["sample_rank"].le(5)
    ]

    assert first_five["signer_id"].nunique() == 5

    assert selected["signer_id"].nunique() == 15

    for _, group in selected.groupby("signer_id"):

        assert group["collection_id"].is_unique


def test_lse_temporal_coverage():

    inventory = make_inventory("lse")

    inventory = inventory.loc[
        inventory["recording_hint"].eq("recording-0")
    ]

    ranked = build_ranked_samples(inventory)

    selected = ranked.merge(
        inventory,
        on=["sample_id", "dataset", "label"],
    )

    frames = selected["frame_index"].astype(int)

    # Forty frames divided into twenty bins.
    # Exactly one selected observation per bin.
    assert (frames // 2).nunique() == 20


def test_insufficient_training_images():

    inventory = make_inventory("arsl").iloc[:10]

    with pytest.raises(
        ValueError,
        match="Insufficient training images",
    ):

        build_ranked_samples(inventory)


def test_duplicate_ids_rejected():

    inventory = make_inventory("asl")

    duplicated = pd.concat(
        [inventory, inventory.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate sample IDs",
    ):

        build_ranked_samples(duplicated)


def test_missing_training_class():

    inventory = make_inventory("arsl")

    inventory.loc[
        inventory["split"].eq("validation"),
        "label",
    ] = "B"

    with pytest.raises(
        ValueError,
        match="missing from the training inventory",
    ):

        build_ranked_samples(inventory)
