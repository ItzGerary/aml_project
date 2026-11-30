"""Tests for the ArSL metadata parser."""

import csv

import pytest

from src.datasets.parsers.arsl import (
    parse_arsl_image,
    load_arsl_metadata,
    iter_arsl_records,
)


ARSL_EXAMPLE = (
    "arsl/ArASL_Database_54K_Final/ain/AIN (1).JPG"
)


def test_arsl_parse_valid_image(tmp_path):

    record = parse_arsl_image(
        tmp_path / ARSL_EXAMPLE,
        tmp_path,
    )

    assert record.dataset == "arsl"
    assert record.relative_path == ARSL_EXAMPLE
    assert record.label == "ain"


def test_arsl_unknown_metadata(tmp_path):

    record = parse_arsl_image(
        tmp_path / ARSL_EXAMPLE,
        tmp_path,
    )

    assert record.signer_id is None
    assert record.recording_id is None
    assert record.recording_hint is None
    assert record.frame_index is None
    assert record.official_split is None
    assert record.collection_id is None


@pytest.mark.parametrize("relative_path", [
    "arsl/ArASL_Database_54K_Final/unknown/image.jpg",
    "arsl/ArASL_Database_54K_Final/ain/image.txt",
    "arsl/wrong_folder/ain/image.jpg",
    "arsl/ArASL_Database_54K_Final/image.jpg",
])
def test_arsl_invalid_path(tmp_path, relative_path):

    with pytest.raises(ValueError):
        parse_arsl_image(
            tmp_path / relative_path,
            tmp_path,
        )


def write_metadata(path, rows):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.writer(file)
        writer.writerow(["#", "File_Name", "Class"])
        writer.writerows(rows)


@pytest.fixture
def miniature_arsl(tmp_path):

    root = tmp_path / "arsl"
    dataset = root / "ArASL_Database_54K_Final"

    (dataset / "ain").mkdir(parents=True)
    (dataset / "bb").mkdir(parents=True)

    (dataset / "ain/AIN (1).JPG").touch()
    (dataset / "ain/AIN (2).JPG").touch()
    (dataset / "bb/BB (1).jpg").touch()

    # Files that should not become image records.
    (dataset / "ain/.DS_Store").touch()
    (dataset / "ain/._metadata.jpg").touch()
    (dataset / "ain/README.txt").touch()

    write_metadata(
        root / "ArSL_Data_Labels.csv",
        [
            [1, "AIN (1).JPG", "ain"],
            [2, "AIN (2).JPG", "ain"],
            [3, "BB (1).jpg", "bb"],
        ],
    )

    return tmp_path


def test_arsl_iterator(miniature_arsl):

    records = list(
        iter_arsl_records(miniature_arsl)
    )

    assert len(records) == 3
    assert [r.label for r in records] == [
        "ain", "ain", "bb"
    ]


def test_arsl_iterator_deterministic(miniature_arsl):

    first = list(iter_arsl_records(miniature_arsl))
    second = list(iter_arsl_records(miniature_arsl))

    assert first == second


def test_arsl_unique_sample_ids(miniature_arsl):

    records = list(iter_arsl_records(miniature_arsl))

    assert len(records) == len({
        record.sample_id for record in records
    })


def test_arsl_missing_dataset(tmp_path):

    with pytest.raises(FileNotFoundError):
        list(iter_arsl_records(tmp_path))


def test_arsl_missing_metadata(miniature_arsl):

    metadata = (
        miniature_arsl / "arsl/ArSL_Data_Labels.csv"
    )

    metadata.unlink()

    with pytest.raises(FileNotFoundError):
        list(iter_arsl_records(miniature_arsl))


def test_arsl_missing_image(miniature_arsl):

    (miniature_arsl / ARSL_EXAMPLE).unlink()

    with pytest.raises(ValueError, match="CSV/disk mismatch"):
        list(iter_arsl_records(miniature_arsl))


def test_arsl_unexpected_image(miniature_arsl):

    directory = (
        miniature_arsl
        / "arsl/ArASL_Database_54K_Final/ain"
    )

    (directory / "AIN (999).JPG").touch()

    with pytest.raises(ValueError, match="CSV/disk mismatch"):
        list(iter_arsl_records(miniature_arsl))


def test_arsl_duplicate_metadata(tmp_path):

    metadata = tmp_path / "labels.csv"

    write_metadata(
        metadata,
        [
            [1, "AIN (1).JPG", "ain"],
            [2, "AIN (1).JPG", "ain"],
        ],
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_arsl_metadata(metadata)


def test_arsl_invalid_csv_columns(tmp_path):

    metadata = tmp_path / "labels.csv"
    metadata.write_text("filename,label\nimage.jpg,ain\n")

    with pytest.raises(ValueError, match="columns"):
        load_arsl_metadata(metadata)


@pytest.mark.parametrize("filename,label", [
    ("", "ain"),
    ("image.jpg", ""),
    ("image.jpg", "unknown"),
    ("../image.jpg", "ain"),
])
def test_arsl_invalid_metadata(tmp_path, filename, label):

    metadata = tmp_path / "labels.csv"

    write_metadata(
        metadata,
        [[1, filename, label]],
    )

    with pytest.raises(ValueError):
        load_arsl_metadata(metadata)
