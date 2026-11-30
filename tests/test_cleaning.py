"""Tests for final experimental inventory cleaning."""

from hashlib import sha256

import pandas as pd
import pytest

from src.datasets.cleaning import clean_inventory


def make_row(
    sid,
    dataset="arsl",
    label="ain",
    pixel=None,
    signer="",
    split="",
    hint="",
):

    digest = sha256(
        (pixel or sid).encode()
    ).hexdigest()

    return {
        "sample_id": sid,
        "dataset": dataset,
        "relative_path": f"{dataset}/{sid}.jpg",
        "label": label,
        "signer_id": signer,
        "recording_id": "",
        "recording_hint": hint,
        "official_split": split,
        "file_sha256": digest,
        "pixel_sha256": digest,
        "dhash": "0" * 16,
        "is_valid": "1",
    }


def make_edges(rows=()):

    return pd.DataFrame(
        rows,
        columns=[
            "sample_id_a",
            "sample_id_b",
            "decision",
        ],
    )


def test_exact_redundancy_and_conflicting_labels():

    df = pd.DataFrame([
        make_row("a", pixel="first"),
        make_row("b", pixel="first"),
        make_row("c", pixel="second"),
        make_row("d", label="ra", pixel="second"),
        make_row("e"),
    ])

    cleaned, excluded = clean_inventory(
        df, make_edges()
    )

    assert set(cleaned["sample_id"]) == {"a", "e"}

    assert excluded["exclusion_reason"].value_counts().to_dict() == {
        "exact_label_conflict": 2,
        "exact_redundant": 1,
    }


def test_arsl_strong_component_grouping():

    df = pd.DataFrame([
        make_row("a"),
        make_row("b"),
        make_row("c", label="ra"),
        make_row("d"),
    ])

    edges = make_edges([
        ("a", "b", "strong"),
        ("b", "c", "strong"),
        ("c", "d", "review"),
    ])

    cleaned, excluded = clean_inventory(df, edges)

    groups = cleaned.set_index("sample_id")

    assert (
        groups.loc["a", "group_id"]
        == groups.loc["b", "group_id"]
        == groups.loc["c", "group_id"]
    )

    assert (
        groups.loc["a", "group_id"]
        != groups.loc["d", "group_id"]
    )

    assert cleaned["arsl_mixed_label"].sum() == 3
    assert excluded.empty


def test_lse_recording_hint_exclusion():

    df = pd.DataFrame([
        make_row(
            "a", dataset="lse",
            split="train", hint="A/a1.mov",
        ),
        make_row(
            "b", dataset="lse",
            split="validation", hint="A/a1.mov",
        ),
        make_row(
            "c", dataset="lse",
            split="evaluation", hint="A/a1.mov",
        ),
        make_row(
            "d", dataset="lse",
            split="train", hint="",
        ),
    ])

    cleaned, excluded = clean_inventory(
        df, make_edges()
    )

    assert set(cleaned["sample_id"]) == {"c", "d"}

    assert len(excluded) == 2

    assert excluded["exclusion_reason"].eq(
        "lse_evaluation_recording_hint_overlap"
    ).all()


def test_signer_grouping():

    df = pd.DataFrame([
        make_row("a", dataset="asl", signer="A"),
        make_row("b", dataset="asl", signer="A"),
        make_row("c", dataset="asl", signer="B"),
    ])

    cleaned, _ = clean_inventory(
        df, make_edges()
    )

    assert cleaned["group_id"].nunique() == 2

    assert cleaned.loc[
        cleaned["signer_id"].eq("A"),
        "group_id",
    ].nunique() == 1


def test_cross_partition_exact_duplicate_rejected():

    df = pd.DataFrame([
        make_row(
            "a", dataset="lsm", signer="S1",
            split="train", pixel="same",
        ),
        make_row(
            "b", dataset="lsm", signer="S1",
            split="test", pixel="same",
        ),
    ])

    with pytest.raises(
        ValueError, match="cross_official_split"
    ):
        clean_inventory(df, make_edges())


def test_cleaning_is_deterministic():

    df = pd.DataFrame([
        make_row("a"),
        make_row("b"),
        make_row("c"),
    ])

    edges = make_edges([
        ("a", "b", "strong"),
        ("b", "c", "strong"),
    ])

    first, first_excluded = clean_inventory(df, edges)

    second, second_excluded = clean_inventory(
        df.sample(frac=1, random_state=42),
        edges.iloc[::-1],
    )

    pd.testing.assert_frame_equal(first, second)

    pd.testing.assert_frame_equal(
        first_excluded,
        second_excluded,
    )


def test_unknown_candidate_endpoint():

    df = pd.DataFrame([make_row("a")])

    edges = make_edges([
        ("a", "missing", "strong"),
    ])

    with pytest.raises(
        ValueError, match="Unknown ArSL candidate endpoint"
    ):
        clean_inventory(df, edges)
