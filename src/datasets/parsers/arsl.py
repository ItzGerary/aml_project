"""Metadata parser for the Arabic Sign Language dataset."""

import csv
from pathlib import Path
from collections.abc import Iterator

from src.datasets.schema import (
    ImageRecord,
    VALID_IMAGE_EXTENSIONS,
)


DATASET_FOLDER = "ArASL_Database_54K_Final"
METADATA_FILENAME = "ArSL_Data_Labels.csv"

CLASSES = frozenset({
    "ain", "al", "aleff", "bb", "dal",
    "dha", "dhad", "fa", "gaaf", "ghain",
    "ha", "haa", "jeem", "kaaf", "khaa",
    "la", "laam", "meem", "nun", "ra",
    "saad", "seen", "sheen", "ta", "taa",
    "thaa", "thal", "toot", "waw", "ya",
    "yaa", "zay",
})


def parse_arsl_image(
    path: Path,
    raw_root: Path,
) -> ImageRecord:
    """Parse metadata from an individual ArSL image path."""

    relative = path.relative_to(raw_root)
    parts = relative.parts

    if len(parts) != 4:
        raise ValueError(
            f"Unexpected ArSL directory structure: {relative}"
        )

    dataset, dataset_folder, label, filename = parts

    if dataset != "arsl" or dataset_folder != DATASET_FOLDER:
        raise ValueError(
            f"Invalid ArSL dataset path: {relative}"
        )

    if label not in CLASSES:
        raise ValueError(
            f"Unknown ArSL class: {label}"
        )

    return ImageRecord(
        dataset="arsl",
        relative_path=relative.as_posix(),
        label=label,
    )


def load_arsl_metadata(
    metadata_path: Path,
) -> set[tuple[str, str]]:
    """Load and validate CSV class/filename pairs."""

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"ArSL metadata not found: {metadata_path}"
        )

    entries = set()

    with metadata_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "#",
            "File_Name",
            "Class",
        }

        if not required_columns.issubset(
            reader.fieldnames or []
        ):
            raise ValueError(
                "Missing required ArSL CSV columns."
            )

        for row_number, row in enumerate(reader, start=2):

            filename = row.get("File_Name")
            label = row.get("Class")

            if not filename or not label:
                raise ValueError(
                    f"Missing metadata at CSV row {row_number}"
                )

            if label not in CLASSES:
                raise ValueError(
                    f"Unknown ArSL CSV class: {label}"
                )

            if (
                "/" in filename
                or "\\" in filename
                or filename.startswith(".")
                or Path(filename).suffix.lower()
                not in VALID_IMAGE_EXTENSIONS
            ):
                raise ValueError(
                    f"Invalid ArSL CSV filename: {filename}"
                )

            key = (label, filename)

            if key in entries:
                raise ValueError(
                    f"Duplicate ArSL CSV entry: {key}"
                )

            entries.add(key)

    if not entries:
        raise ValueError("ArSL metadata is empty.")

    return entries


def iter_arsl_records(
    raw_root: Path,
) -> Iterator[ImageRecord]:
    """Validate metadata and yield deterministic ArSL records."""

    arsl_root = raw_root / "arsl"
    dataset_root = arsl_root / DATASET_FOLDER

    if not dataset_root.is_dir():
        raise FileNotFoundError(
            f"ArSL dataset not found: {dataset_root}"
        )

    metadata_entries = load_arsl_metadata(
        arsl_root / METADATA_FILENAME
    )

    images = sorted(
        path
        for path in dataset_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VALID_IMAGE_EXTENSIONS
        and not path.name.startswith(".")
    )

    records = []
    disk_entries = set()

    for path in images:

        record = parse_arsl_image(path, raw_root)

        key = (record.label, path.name)

        if key in disk_entries:
            raise ValueError(
                f"Duplicate ArSL disk entry: {key}"
            )

        disk_entries.add(key)
        records.append(record)

    missing = metadata_entries - disk_entries
    unexpected = disk_entries - metadata_entries

    if missing or unexpected:
        raise ValueError(
            "ArSL CSV/disk mismatch: "
            f"{len(missing)} missing images, "
            f"{len(unexpected)} unexpected images. "
            f"Missing examples: {sorted(missing)[:5]}. "
            f"Unexpected examples: {sorted(unexpected)[:5]}."
        )

    yield from records
