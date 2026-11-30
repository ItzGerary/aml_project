"""Tests for the unified dataset metadata schema."""

from dataclasses import FrozenInstanceError, replace

import pytest

from src.datasets.schema import (
    ImageRecord,
    RAW_MANIFEST_COLUMNS,
)


@pytest.fixture
def record():
    return ImageRecord(
        dataset="asl",
        relative_path="asl/dataset5/A/a/color_0_0002.png",
        label="a",
        signer_id="A",
    )


def test_valid_record(record):
    assert record.dataset == "asl"
    assert record.label == "a"
    assert record.signer_id == "A"


def test_missing_metadata(record):
    assert record.recording_id is None
    assert record.recording_hint is None
    assert record.frame_index is None
    assert record.official_split is None


def test_deterministic_sample_id(record):
    duplicate = ImageRecord(
        dataset="asl",
        relative_path=record.relative_path,
        label="a",
    )

    assert record.sample_id == duplicate.sample_id
    assert len(record.sample_id) == 64


def test_different_paths_have_different_ids(record):
    other = replace(
        record,
        relative_path="asl/dataset5/A/a/color_0_0003.png",
    )

    assert record.sample_id != other.sample_id


def test_manifest_columns(record):
    values = record.to_dict()

    assert tuple(values.keys()) == RAW_MANIFEST_COLUMNS
    assert values["sample_id"] == record.sample_id


def test_unknown_dataset(record):
    with pytest.raises(ValueError):
        replace(record, dataset="unknown")


@pytest.mark.parametrize("path", [
    "/absolute/image.png",
    "asl/../image.png",
    "arsl/image.png",
    "asl/image.txt",
    "asl\\image.png",
    "asl//image.png",
])
def test_invalid_paths(record, path):
    with pytest.raises(ValueError):
        replace(record, relative_path=path)


@pytest.mark.parametrize("label", [
    "",
    " ",
    " a ",
])
def test_invalid_label(record, label):
    with pytest.raises(ValueError):
        replace(record, label=label)


def test_invalid_official_split(record):
    with pytest.raises(ValueError):
        replace(record, official_split="random")


@pytest.mark.parametrize("index", [-1, 1.5, True])
def test_invalid_frame_index(record, index):
    with pytest.raises(ValueError):
        replace(record, frame_index=index)


def test_recording_hint_is_not_verified_identity(record):
    other = replace(
        record,
        recording_hint="example.mov",
    )

    assert other.recording_hint == "example.mov"
    assert other.recording_id is None


def test_immutable_record(record):
    with pytest.raises(FrozenInstanceError):
        record.label = "b"
