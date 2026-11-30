"""Tests for the LSE metadata parser."""

import pytest

from src.datasets.parsers.lse import (
    parse_lse_image,
    iter_lse_records,
    OFFICIAL_SPLITS,
)


LSE_VIDEO_EXAMPLE = (
    "lse/192/Original/Train/A/A10.MOV-img-104.jpg"
)

LSE_PHOTO_EXAMPLE = (
    "lse/192/Original/Train/B/DSC00934.JPG"
)


def test_lse_parse_video_frame(tmp_path):

    record = parse_lse_image(
        tmp_path / LSE_VIDEO_EXAMPLE,
        tmp_path,
    )

    assert record.dataset == "lse"
    assert record.relative_path == LSE_VIDEO_EXAMPLE
    assert record.label == "A"
    assert record.official_split == "train"

    assert record.recording_hint == "A/a10.mov"
    assert record.frame_index == 104

    assert record.signer_id is None
    assert record.recording_id is None
    assert record.collection_id is None


def test_lse_parse_photograph(tmp_path):

    record = parse_lse_image(
        tmp_path / LSE_PHOTO_EXAMPLE,
        tmp_path,
    )

    assert record.dataset == "lse"
    assert record.label == "B"
    assert record.official_split == "train"

    assert record.recording_hint is None
    assert record.frame_index is None
    assert record.recording_id is None
    assert record.signer_id is None


@pytest.mark.parametrize(
    "folder,expected",
    [
        ("Train", "train"),
        ("Validation", "validation"),
        ("Evaluation", "evaluation"),
    ],
)
def test_lse_official_splits(
    tmp_path,
    folder,
    expected,
):

    path = (
        tmp_path
        / "lse/192/Original"
        / folder
        / "CH/CH1.mov-img-0.jpg"
    )

    record = parse_lse_image(path, tmp_path)

    assert record.official_split == expected
    assert record.label == "CH"
    assert record.recording_hint == "CH/ch1.mov"
    assert record.frame_index == 0


def test_lse_directory_label_is_authoritative(tmp_path):

    path = (
        tmp_path
        / "lse/192/Original/Train/U/V1.mp4-img-100.jpg"
    )

    record = parse_lse_image(path, tmp_path)

    assert record.label == "U"
    assert record.recording_hint == "U/v1.mp4"
    assert record.frame_index == 100


@pytest.mark.parametrize("relative_path", [
    "lse/512/Original/Train/A/A1.mov-img-0.jpg",
    "lse/192/Keypoints/Train/A/A1.mov-img-0.jpg",
    "lse/192/Original-Keypoints/Train/A/A1.mov-img-0.jpg",
    "lse/192/Original/Test/A/A1.mov-img-0.jpg",
    "lse/192/Original/Train/Z/Z1.mov-img-0.jpg",
    "lse/192/Original/Train/A/A1.mov-img-0.txt",
    "lse/192/Original/Train/A1.mov-img-0.jpg",
])
def test_lse_invalid_path(tmp_path, relative_path):

    with pytest.raises(ValueError):
        parse_lse_image(
            tmp_path / relative_path,
            tmp_path,
        )


def test_lse_missing_dataset(tmp_path):

    with pytest.raises(FileNotFoundError):
        list(iter_lse_records(tmp_path))


def test_lse_missing_partition(tmp_path):

    (tmp_path / "lse/192/Original/Train").mkdir(
        parents=True
    )

    with pytest.raises(
        FileNotFoundError,
        match="Missing LSE partition",
    ):
        list(iter_lse_records(tmp_path))


@pytest.fixture
def miniature_lse(tmp_path):

    root = tmp_path / "lse/192"

    for split in OFFICIAL_SPLITS:

        for label in ("A", "CH"):

            directory = (
                root / "Original" / split / label
            )

            directory.mkdir(parents=True)

            (directory / f"{label}1.MOV-img-0.jpg").touch()
            (directory / f"{label}1.MOV-img-2.JPG").touch()

            # These must not become image records.
            (directory / ".DS_Store").touch()
            (directory / "._metadata.jpg").touch()
            (directory / "README.txt").touch()

    # An image without recording metadata.
    (
        root
        / "Original/Train/A/DSC00934.JPG"
    ).touch()

    # Derived variants must remain excluded.
    for variant in ("Keypoints", "Original-Keypoints"):

        directory = root / variant / "Train/A"
        directory.mkdir(parents=True)

        (directory / "A1.MOV-img-0.jpg").touch()

    return tmp_path


def test_lse_iterator(miniature_lse):

    records = list(
        iter_lse_records(miniature_lse)
    )

    assert len(records) == 13

    assert {r.dataset for r in records} == {"lse"}
    assert {r.label for r in records} == {"A", "CH"}

    assert {
        r.official_split for r in records
    } == {"train", "validation", "evaluation"}

    assert all(
        "/Original/" in r.relative_path
        for r in records
    )

    assert sum(
        r.recording_hint is not None
        for r in records
    ) == 12

    assert sum(
        r.recording_hint is None
        for r in records
    ) == 1

    assert all(
        r.recording_id is None
        for r in records
    )

    assert len(records) == len({
        r.sample_id for r in records
    })


def test_lse_iterator_deterministic(miniature_lse):

    first = list(iter_lse_records(miniature_lse))
    second = list(iter_lse_records(miniature_lse))

    assert first == second
