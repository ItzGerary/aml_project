"""Tests for dataset-specific metadata parsers."""

from pathlib import Path

import pytest

from src.datasets.parsers.lsm import (
    parse_lsm_image,
    iter_lsm_records,
)


LSM_EXAMPLE = (
    "lsm/MSL-ABC/lsm-abc-A/train/N/S16-N-1-32.jpg"
)


def test_lsm_parse_valid_image(tmp_path):

    record = parse_lsm_image(
        tmp_path / LSM_EXAMPLE,
        tmp_path,
    )

    assert record.dataset == "lsm"
    assert record.relative_path == LSM_EXAMPLE
    assert record.label == "N"
    assert record.signer_id == "S16"
    assert record.official_split == "train"
    assert record.collection_id == "A"


def test_lsm_unknown_recording_metadata(tmp_path):

    record = parse_lsm_image(
        tmp_path / LSM_EXAMPLE,
        tmp_path,
    )

    assert record.recording_id is None
    assert record.recording_hint is None
    assert record.frame_index is None


@pytest.mark.parametrize("collection", ["A", "B", "C"])
@pytest.mark.parametrize("split", ["train", "test"])
def test_lsm_collections_and_splits(
    tmp_path,
    collection,
    split,
):

    path = (
        tmp_path
        / "lsm"
        / "MSL-ABC"
        / f"lsm-abc-{collection}"
        / split
        / "A"
        / "S1-A-1-1.jpg"
    )

    record = parse_lsm_image(path, tmp_path)

    assert record.collection_id == collection
    assert record.official_split == split
    assert record.signer_id == "S1"


@pytest.mark.parametrize("relative_path", [
    "lsm/MSL-ABC/lsm-abc-D/train/A/S1-A-1-1.jpg",
    "lsm/MSL-ABC/lsm-abc-A/validation/A/S1-A-1-1.jpg",
    "lsm/MSL-ABC/lsm-abc-A/train/J/S1-J-1-1.jpg",
    "lsm/MSL-ABC/lsm-abc-A/train/A/unknown.jpg",
    "lsm/MSL-ABC/lsm-abc-A/train/A/S1-A-1-1.txt",
    "lsm/MSL-ABC/train/A/S1-A-1-1.jpg",
])
def test_lsm_invalid_path(tmp_path, relative_path):

    with pytest.raises(ValueError):
        parse_lsm_image(
            tmp_path / relative_path,
            tmp_path,
        )


def test_lsm_missing_dataset(tmp_path):

    with pytest.raises(FileNotFoundError):
        list(iter_lsm_records(tmp_path))


def test_lsm_missing_partition(tmp_path):

    (tmp_path / "lsm/MSL-ABC").mkdir(
        parents=True
    )

    with pytest.raises(FileNotFoundError):
        list(iter_lsm_records(tmp_path))


@pytest.fixture
def miniature_lsm(tmp_path):

    root = tmp_path / "lsm" / "MSL-ABC"

    for collection in ("A", "B", "C"):

        for split in ("train", "test"):

            directory = (
                root
                / f"lsm-abc-{collection}"
                / split
                / "A"
            )

            directory.mkdir(parents=True)

            signer = "S1" if split == "train" else "S18"

            (directory / f"{signer}-A-1-1.jpg").touch()
            (directory / f"{signer}-A-1-2.JPG").touch()

            # These files must not become image records.
            (directory / "README.txt").touch()
            (directory / ".DS_Store").touch()
            (directory / "._metadata.jpg").touch()

    return tmp_path


def test_lsm_iterator(miniature_lsm):

    records = list(
        iter_lsm_records(miniature_lsm)
    )

    assert len(records) == 12

    assert {
        record.collection_id
        for record in records
    } == {"A", "B", "C"}

    assert all(
        record.dataset == "lsm"
        for record in records
    )

    assert all(
        record.label == "A"
        for record in records
    )


def test_lsm_iterator_deterministic(miniature_lsm):

    first = list(iter_lsm_records(miniature_lsm))
    second = list(iter_lsm_records(miniature_lsm))

    assert first == second


def test_lsm_unique_sample_ids(miniature_lsm):

    records = list(
        iter_lsm_records(miniature_lsm)
    )

    assert len(records) == len({
        record.sample_id
        for record in records
    })
