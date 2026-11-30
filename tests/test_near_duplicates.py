"""Tests for exact perceptual-hash radius search."""

import random

import pytest

from src.datasets.near_duplicates import (
    split_hash,
    HammingIndex,
)


def test_split_hash():

    assert split_hash(0) == (0, 0, 0, 0, 0)

    assert split_hash(2**64 - 1) == (
        8191, 8191, 8191, 8191, 4095
    )


def test_search_matches_brute_force():

    rng = random.Random(42)

    base = rng.getrandbits(64)

    hashes = [
        rng.getrandbits(64)
        for _ in range(500)
    ]

    hashes.extend([
        base,
        base ^ 1,
        base ^ (1 << 13),
        base ^ 15,
        base ^ 31,
        base ^ (
            (1 << 0)
            | (1 << 13)
            | (1 << 26)
            | (1 << 39)
        ),
    ])

    index = HammingIndex(hashes)

    for query in [base] + hashes[:20]:

        for radius in range(5):

            expected = [
                (i, (query ^ value).bit_count())
                for i, value in enumerate(hashes)
                if (query ^ value).bit_count() <= radius
            ]

            assert index.search(query, radius) == expected


def test_identical_perceptual_hashes():

    index = HammingIndex([123, 123, 123])

    assert index.search(123, radius=0) == [
        (0, 0),
        (1, 0),
        (2, 0),
    ]


def test_invalid_radius():

    index = HammingIndex([0])

    with pytest.raises(ValueError):
        index.search(0, radius=5)

    with pytest.raises(ValueError):
        index.search(0, radius=-1)


def test_invalid_hashes():

    with pytest.raises(ValueError):
        split_hash(-1)

    with pytest.raises(ValueError):
        split_hash(2**64)
