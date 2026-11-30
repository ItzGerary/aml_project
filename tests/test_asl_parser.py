"""Tests for the ASL metadata parser."""

import pytest

from src.datasets.parsers.asl import (
    parse_asl_image,
    iter_asl_records,
    SIGNERS,
)


ASL_EXAMPLE = (
    "asl/dataset5/A/a/color_0_0472.png"
)


def test_asl_parse_valid_image(tmp_path):

    record = parse_asl_image(
        tmp_path / ASL_EXAMPLE,
        tmp_path,
    )

    assert record.dataset == "asl"
    assert record.relative_path == ASL_EXAMPLE
    assert record.label == "a"
    assert record.signer_id == "A"


def test_asl_unknown_metadata(tmp_path):

    record = parse_asl_image(
        tmp_path / ASL_EXAMPLE,
        tmp_path,
    )

    assert record.recording_id is None
    assert record.recording_hint is None
    assert record.frame_index is None
    assert record.official_split is None
    assert record.collection_id is None


@pytest.mark.parametrize("relative_path", [
    "asl/dataset5/F/a/color_0_0001.png",
    "asl/dataset5/A/j/color_0_0001.png",
    "asl/dataset5/A/z/color_0_0001.png",
    "asl/dataset5/A/a/depth_0_0001.png",
    "asl/dataset5/A/a/color_0_0001.jpg",
    "asl/wrong_folder/A/a/color_0_0001.png",
    "asl/dataset5/A/color_0_0001.png",
])
def test_asl_invalid_path(tmp_path, relative_path):

    with pytest.raises(ValueError):
        parse_asl_image(
            tmp_path / relative_path,
            tmp_path,
        )


def test_asl_missing_dataset(tmp_path):

    with pytest.raises(FileNotFoundError):
        list(iter_asl_records(tmp_path))


def test_asl_missing_signer(tmp_path):

    (tmp_path / "asl/dataset5/A").mkdir(
        parents=True
    )

    with pytest.raises(
        FileNotFoundError,
        match="Missing ASL signer",
    ):
        list(iter_asl_records(tmp_path))


@pytest.fixture
def miniature_asl(tmp_path):

    root = tmp_path / "asl/dataset5"

    for signer in sorted(SIGNERS):

        for label in ("a", "y"):

            directory = root / signer / label

            directory.mkdir(parents=True)

            (directory / "color_0_0001.png").touch()
            (directory / "color_0_0002.PNG").touch()

            # These files must not become records.
            (directory / "depth_0_0001.png").touch()
            (directory / "README.txt").touch()
            (directory / ".DS_Store").touch()
            (directory / "._color_0_0001.png").touch()

    return tmp_path


def test_asl_iterator(miniature_asl):

    records = list(
        iter_asl_records(miniature_asl)
    )

    assert len(records) == 20

    assert {
        record.signer_id
        for record in records
    } == SIGNERS

    assert {
        record.label
        for record in records
    } == {"a", "y"}

    assert all(
        record.dataset == "asl"
        for record in records
    )

    assert all(
        "/color_" in record.relative_path
        for record in records
    )

    assert len(records) == len({
        record.sample_id for record in records
    })


def test_asl_iterator_deterministic(miniature_asl):

    first = list(iter_asl_records(miniature_asl))
    second = list(iter_asl_records(miniature_asl))

    assert first == second
