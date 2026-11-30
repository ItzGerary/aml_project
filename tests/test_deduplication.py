"""Tests for exact duplicate detection."""

import pandas as pd
import pytest

from src.datasets.deduplication import (
    find_exact_duplicates,
    summarize_dataset_duplicates,
)


def make_row(
    sample,
    *,
    dataset="asl",
    label="a",
    signer="",
    split="",
    file_hash="a",
    pixel_hash="b",
    valid="1",
):

    return {
        "sample_id": sample,
        "dataset": dataset,
        "relative_path": f"{dataset}/{sample}.png",
        "label": label,
        "signer_id": signer,
        "recording_id": "",
        "recording_hint": "",
        "official_split": split,
        "file_sha256": file_hash * 64,
        "pixel_sha256": (
            pixel_hash * 64 if valid == "1" else ""
        ),
        "dhash": "0" * 16,
        "is_valid": valid,
    }


def test_exact_pixel_duplicate_group():

    df = pd.DataFrame([
        make_row("one"),
        make_row("two"),
        make_row("three", file_hash="c"),
        make_row(
            "unique",
            file_hash="d",
            pixel_hash="e",
        ),
    ])

    members, groups = find_exact_duplicates(df)

    assert len(members) == 3
    assert len(groups) == 1

    assert groups.iloc[0]["group_size"] == 3
    assert groups.iloc[0]["unique_file_hashes"] == 2

    assert set(members["sample_id"]) == {
        "one", "two", "three",
    }

    summary = summarize_dataset_duplicates(df).iloc[0]

    assert summary["extra_file_copies"] == 1
    assert summary["extra_pixel_copies"] == 2
    assert summary["duplicate_members"] == 3


def test_cross_dataset_not_automatically_label_conflict():

    df = pd.DataFrame([
        make_row(
            "one",
            dataset="asl",
            label="a",
            signer="A",
        ),
        make_row(
            "two",
            dataset="lsm",
            label="B",
            signer="S1",
        ),
    ])

    _, groups = find_exact_duplicates(df)

    group = groups.iloc[0]

    assert group["cross_dataset"] == 1
    assert group["label_conflict"] == 0
    assert group["cross_signer"] == 0


def test_within_dataset_metadata_conflicts():

    df = pd.DataFrame([
        make_row(
            "one",
            label="a",
            signer="A",
            split="train",
        ),
        make_row(
            "two",
            label="b",
            signer="B",
            split="test",
        ),
    ])

    _, groups = find_exact_duplicates(df)

    group = groups.iloc[0]

    assert group["label_conflict"] == 1
    assert group["cross_signer"] == 1
    assert group["cross_official_split"] == 1


def test_unknown_metadata_is_not_conflict():

    df = pd.DataFrame([
        make_row("one", signer="A", split="train"),
        make_row("two", signer="", split=""),
    ])

    _, groups = find_exact_duplicates(df)

    assert groups.iloc[0]["cross_signer"] == 0
    assert groups.iloc[0]["cross_official_split"] == 0


def test_invalid_images_are_excluded():

    df = pd.DataFrame([
        make_row("one"),
        make_row("two"),
        make_row(
            "corrupt",
            valid="0",
            file_hash="c",
        ),
    ])

    members, groups = find_exact_duplicates(df)

    assert len(members) == 2
    assert len(groups) == 1

    assert "corrupt" not in set(members["sample_id"])


def test_no_exact_duplicates():

    df = pd.DataFrame([
        make_row("one"),
        make_row(
            "two",
            file_hash="c",
            pixel_hash="d",
        ),
    ])

    members, groups = find_exact_duplicates(df)

    assert members.empty
    assert groups.empty

    summary = summarize_dataset_duplicates(df).iloc[0]

    assert summary["extra_pixel_copies"] == 0


def test_deterministic_grouping():

    df = pd.DataFrame([
        make_row("one"),
        make_row("two"),
        make_row("three", file_hash="c"),
    ])

    first_members, first_groups = find_exact_duplicates(df)

    shuffled = df.sample(
        frac=1,
        random_state=42,
    )

    second_members, second_groups = find_exact_duplicates(
        shuffled
    )

    pd.testing.assert_frame_equal(
        first_members,
        second_members,
    )

    pd.testing.assert_frame_equal(
        first_groups,
        second_groups,
    )


def test_inconsistent_file_and_pixel_hashes():

    df = pd.DataFrame([
        make_row("one"),
        make_row("two", pixel_hash="c"),
    ])

    with pytest.raises(
        ValueError,
        match="inconsistent pixel hashes",
    ):
        find_exact_duplicates(df)


def test_duplicate_sample_ids_rejected():

    df = pd.DataFrame([
        make_row("one"),
        make_row("one"),
    ])

    with pytest.raises(
        ValueError,
        match="Duplicate sample IDs",
    ):
        find_exact_duplicates(df)
