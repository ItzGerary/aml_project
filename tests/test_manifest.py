"""Tests for unified manifest generation and loading."""

from dataclasses import replace

import pytest

from src.datasets.schema import ImageRecord
from src.datasets import manifest
from src.datasets.manifest import (
    write_manifest,
    read_manifest,
    iter_all_records,
)


@pytest.fixture
def records():

    return [
        ImageRecord(
            dataset="lsm",
            relative_path=(
                "lsm/MSL-ABC/lsm-abc-A/train/A/S1-A-1-0.jpg"
            ),
            label="A",
            signer_id="S1",
            official_split="train",
            collection_id="A",
        ),
        ImageRecord(
            dataset="arsl",
            relative_path=(
                "arsl/ArASL_Database_54K_Final/ain/AIN (1).JPG"
            ),
            label="ain",
        ),
        ImageRecord(
            dataset="asl",
            relative_path=(
                "asl/dataset5/A/a/color_0_0002.png"
            ),
            label="a",
            signer_id="A",
        ),
        ImageRecord(
            dataset="lse",
            relative_path=(
                "lse/192/Original/Train/A/A1.MOV-img-0.jpg"
            ),
            label="A",
            recording_hint="A/a1.mov",
            frame_index=0,
            official_split="train",
        ),
    ]


def test_manifest_round_trip(tmp_path, records):

    path = tmp_path / "manifest.csv"

    write_manifest(records, path)

    loaded = list(read_manifest(path))

    assert loaded == records


def test_manifest_dataset_counts(tmp_path, records):

    counts = write_manifest(
        records,
        tmp_path / "manifest.csv",
    )

    assert counts == {
        "lsm": 1,
        "arsl": 1,
        "asl": 1,
        "lse": 1,
    }


def test_manifest_deterministic_output(tmp_path, records):

    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"

    write_manifest(records, first)
    write_manifest(records, second)

    assert first.read_bytes() == second.read_bytes()


def test_manifest_missing_metadata(tmp_path, records):

    path = tmp_path / "manifest.csv"

    write_manifest(records, path)

    loaded = list(read_manifest(path))

    assert loaded[1].signer_id is None
    assert loaded[1].recording_id is None
    assert loaded[1].frame_index is None


def test_manifest_zero_frame_index(tmp_path, records):

    path = tmp_path / "manifest.csv"

    write_manifest(records, path)

    loaded = list(read_manifest(path))

    assert loaded[3].frame_index == 0


def test_manifest_duplicate_sample_id(tmp_path, records):

    path = tmp_path / "manifest.csv"

    with pytest.raises(ValueError, match="Duplicate sample ID"):

        write_manifest(
            records + [records[0]],
            path,
        )

    assert not path.exists()


def test_manifest_empty_input(tmp_path):

    path = tmp_path / "manifest.csv"

    with pytest.raises(ValueError, match="empty manifest"):
        write_manifest([], path)

    assert not path.exists()


def test_manifest_expected_count_mismatch(tmp_path, records):

    path = tmp_path / "manifest.csv"

    with pytest.raises(ValueError, match="count mismatch"):

        write_manifest(
            records,
            path,
            expected_counts={"lsm": 999},
        )

    assert not path.exists()


def test_manifest_expected_class_mismatch(tmp_path, records):

    path = tmp_path / "manifest.csv"

    with pytest.raises(ValueError, match="class coverage"):

        write_manifest(
            records,
            path,
            expected_classes={"lsm": {"Z"}},
        )

    assert not path.exists()


def test_manifest_preserves_existing_file(tmp_path, records):

    path = tmp_path / "manifest.csv"

    write_manifest(records, path)

    original = path.read_bytes()

    def failing_records():

        yield records[0]

        raise RuntimeError("Simulated parser failure")

    with pytest.raises(RuntimeError):

        write_manifest(
            failing_records(),
            path,
        )

    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_manifest_invalid_columns(tmp_path):

    path = tmp_path / "manifest.csv"
    path.write_text("dataset,label\nasl,a\n")

    with pytest.raises(ValueError, match="columns"):
        list(read_manifest(path))


def test_manifest_invalid_sample_id(tmp_path, records):

    path = tmp_path / "manifest.csv"

    write_manifest(records, path)

    contents = path.read_text()

    contents = contents.replace(
        records[0].sample_id,
        "invalid_id",
        1,
    )

    path.write_text(contents)

    with pytest.raises(ValueError, match="Sample ID"):
        list(read_manifest(path))


def test_manifest_reader_duplicate_id(tmp_path, records):

    path = tmp_path / "manifest.csv"

    write_manifest(records, path)

    lines = path.read_text().splitlines()

    with path.open("a") as file:
        file.write(lines[1] + "\n")

    with pytest.raises(ValueError, match="Duplicate sample ID"):
        list(read_manifest(path))


def test_manifest_parser_order(tmp_path, records, monkeypatch):

    parsers = {}

    for record in records:

        parsers[record.dataset] = (
            lambda root, r=record: iter([r])
        )

    monkeypatch.setattr(
        manifest,
        "DATASET_PARSERS",
        parsers,
    )

    assert list(iter_all_records(tmp_path)) == records
