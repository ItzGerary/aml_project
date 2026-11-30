"""Tests for global near-duplicate screening scope."""

import pytest

from scripts.screen_global_near_duplicates import (
    comparison_scope,
)


@pytest.mark.parametrize(
    "a,b,sa,sb,pa,pb,expected",
    [
        ("arsl", "lse", "", "", "", "evaluation",
         "cross_dataset"),

        ("lsm", "lsm", "S1", "S1", "train", "train",
         None),

        ("lsm", "lsm", "S1", "S18", "train", "test",
         "cross_signer"),

        ("asl", "asl", "A", "A", "", "",
         None),

        ("asl", "asl", "A", "B", "", "",
         "cross_signer"),

        ("lse", "lse", "", "", "train", "train",
         None),

        ("lse", "lse", "", "", "train", "evaluation",
         "cross_official_split"),

        ("arsl", "arsl", "", "", "", "",
         None),
    ],
)
def test_comparison_scope(a, b, sa, sb, pa, pb, expected):

    assert comparison_scope(
        a, b, sa, sb, pa, pb
    ) == expected

    assert comparison_scope(
        b, a, sb, sa, pb, pa
    ) == expected


def test_missing_signer_metadata():

    with pytest.raises(ValueError):
        comparison_scope("asl", "asl", "", "A")


def test_missing_partition_metadata():

    with pytest.raises(ValueError):
        comparison_scope("lse", "lse")
