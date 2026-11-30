"""Tests for image inspection and fingerprint generation."""

import csv

import pytest

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from src.datasets.schema import ImageRecord

from src.datasets.audit import (
    AUDITED_MANIFEST_COLUMNS,
    audit_image,
    compute_pixel_sha256,
    select_pilot_records,
    write_audited_manifest,
)


def make_record(root, name, image):

    relative = f"asl/{name}"

    path = root / relative

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image.save(path)

    return ImageRecord(
        dataset="asl",
        relative_path=relative,
        label="a",
    )


def test_valid_rgb_image(tmp_path):

    record = make_record(
        tmp_path,
        "rgb.png",
        Image.new("RGB", (20, 30), (100, 150, 200)),
    )

    result = audit_image(record, tmp_path)

    assert result["is_valid"] == 1
    assert result["width"] == 20
    assert result["height"] == 30
    assert result["mode"] == "RGB"
    assert result["file_size"] > 0

    assert len(result["file_sha256"]) == 64
    assert len(result["pixel_sha256"]) == 64
    assert len(result["dhash"]) == 16

    assert result["error"] is None


def test_identical_pixels_different_file_metadata(tmp_path):

    image = Image.new("RGB", (20, 30), "red")

    first = make_record(
        tmp_path,
        "first.png",
        image,
    )

    second = make_record(
        tmp_path,
        "second.png",
        image,
    )

    metadata = PngInfo()
    metadata.add_text("comment", "Different metadata")

    image.save(
        tmp_path / second.relative_path,
        pnginfo=metadata,
    )

    a = audit_image(first, tmp_path)
    b = audit_image(second, tmp_path)

    assert a["file_sha256"] != b["file_sha256"]
    assert a["pixel_sha256"] == b["pixel_sha256"]
    assert a["dhash"] == b["dhash"]


def test_pixel_hash_includes_dimensions():

    first = Image.new("RGB", (10, 20), "red")
    second = Image.new("RGB", (20, 10), "red")

    assert first.tobytes() == second.tobytes()

    assert (
        compute_pixel_sha256(first)
        != compute_pixel_sha256(second)
    )


def test_grayscale_image(tmp_path):

    record = make_record(
        tmp_path,
        "grayscale.png",
        Image.new("L", (64, 64), 100),
    )

    result = audit_image(record, tmp_path)

    assert result["is_valid"] == 1
    assert result["mode"] == "L"
    assert result["width"] == 64
    assert result["height"] == 64
    assert result["pixel_sha256"] is not None


def test_corrupt_image(tmp_path):

    record = make_record(
        tmp_path,
        "corrupt.png",
        Image.new("RGB", (20, 20)),
    )

    (tmp_path / record.relative_path).write_bytes(
        b"This is not a valid image."
    )

    result = audit_image(record, tmp_path)

    assert result["is_valid"] == 0
    assert result["error"]
    assert result["file_sha256"] is not None
    assert result["pixel_sha256"] is None
    assert result["dhash"] is None


def test_missing_image(tmp_path):

    record = ImageRecord(
        dataset="asl",
        relative_path="asl/missing.png",
        label="a",
    )

    with pytest.raises(FileNotFoundError):
        audit_image(record, tmp_path)


def test_audit_deterministic_parallel_output(tmp_path):

    raw_root = tmp_path / "raw"

    records = [
        make_record(
            raw_root,
            f"image_{index}.png",
            Image.new(
                "RGB",
                (20, 30),
                (index, 100, 200),
            ),
        )
        for index in range(5)
    ]

    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"

    write_audited_manifest(
        records,
        raw_root,
        first,
        workers=1,
    )

    write_audited_manifest(
        records,
        raw_root,
        second,
        workers=2,
    )

    assert first.read_bytes() == second.read_bytes()

    with first.open(newline="") as file:

        reader = csv.DictReader(file)
        rows = list(reader)

    assert tuple(reader.fieldnames) == (
        AUDITED_MANIFEST_COLUMNS
    )

    assert len(rows) == 5

    assert all(
        row["is_valid"] == "1"
        for row in rows
    )


def test_audit_preserves_existing_output_on_failure(tmp_path):

    raw_root = tmp_path / "raw"

    record = make_record(
        raw_root,
        "image.png",
        Image.new("RGB", (20, 20)),
    )

    output = tmp_path / "audit.csv"

    output.write_text("Existing output")

    with pytest.raises(ValueError, match="count mismatch"):

        write_audited_manifest(
            [record],
            raw_root,
            output,
            workers=1,
            expected_counts={"asl": 999},
        )

    assert output.read_text() == "Existing output"


def test_audit_rejects_duplicate_sample_ids(tmp_path):

    raw_root = tmp_path / "raw"

    record = make_record(
        raw_root,
        "image.png",
        Image.new("RGB", (20, 20)),
    )

    output = tmp_path / "audit.csv"

    with pytest.raises(ValueError, match="Duplicate sample ID"):

        write_audited_manifest(
            [record, record],
            raw_root,
            output,
            workers=1,
        )

    assert not output.exists()


def test_pilot_sampling_is_reproducible():

    records = [
        ImageRecord(
            dataset=dataset,
            relative_path=f"{dataset}/image_{index}.png",
            label="a",
        )
        for dataset in ("lsm", "arsl", "asl", "lse")
        for index in range(20)
    ]

    first = select_pilot_records(
        records,
        per_dataset=5,
        seed=42,
    )

    second = select_pilot_records(
        records,
        per_dataset=5,
        seed=42,
    )

    assert first == second
    assert len(first) == 20

    for dataset in ("lsm", "arsl", "asl", "lse"):

        assert sum(
            record.dataset == dataset
            for record in first
        ) == 5
