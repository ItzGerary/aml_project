"""Metadata parser for the Mexican Sign Language dataset."""

import re
from pathlib import Path
from collections.abc import Iterator

from src.datasets.schema import (
    ImageRecord,
    VALID_IMAGE_EXTENSIONS,
)


COLLECTIONS = ("A", "B", "C")

OFFICIAL_SPLITS = ("train", "test")

CLASSES = frozenset({
    "A", "B", "C", "D", "E", "F", "G",
    "H", "I", "L", "M", "N", "O", "P",
    "R", "S", "T", "U", "V", "W", "Y",
})

SIGNER_PATTERN = re.compile(r"^(S\d+)-")


def parse_lsm_image(
    path: Path,
    raw_root: Path,
) -> ImageRecord:
    """Parse metadata from an individual LSM image path."""

    relative = path.relative_to(raw_root)
    parts = relative.parts

    if len(parts) != 6:
        raise ValueError(
            f"Unexpected LSM directory structure: {relative}"
        )

    (
        dataset,
        dataset_folder,
        collection_folder,
        official_split,
        label,
        filename,
    ) = parts

    if dataset != "lsm" or dataset_folder != "MSL-ABC":
        raise ValueError(
            f"Invalid LSM dataset path: {relative}"
        )

    collection_map = {
        f"lsm-abc-{name}": name
        for name in COLLECTIONS
    }

    if collection_folder not in collection_map:
        raise ValueError(
            f"Unknown LSM collection: {collection_folder}"
        )

    collection_id = collection_map[collection_folder]

    if official_split not in OFFICIAL_SPLITS:
        raise ValueError(
            f"Unknown LSM partition: {official_split}"
        )

    if label not in CLASSES:
        raise ValueError(
            f"Unknown LSM class: {label}"
        )

    signer_match = SIGNER_PATTERN.match(filename)

    if signer_match is None:
        raise ValueError(
            f"Cannot identify LSM signer: {relative}"
        )

    signer_id = signer_match.group(1)

    return ImageRecord(
        dataset="lsm",
        relative_path=relative.as_posix(),
        label=label,
        signer_id=signer_id,
        official_split=official_split,
        collection_id=collection_id,
    )


def iter_lsm_records(
    raw_root: Path,
) -> Iterator[ImageRecord]:
    """Yield LSM metadata records in deterministic order."""

    dataset_root = raw_root / "lsm" / "MSL-ABC"

    if not dataset_root.is_dir():
        raise FileNotFoundError(
            f"LSM dataset not found: {dataset_root}"
        )

    for collection in COLLECTIONS:

        collection_root = (
            dataset_root / f"lsm-abc-{collection}"
        )

        for split in OFFICIAL_SPLITS:

            split_root = collection_root / split

            if not split_root.is_dir():
                raise FileNotFoundError(
                    f"Missing LSM partition: {split_root}"
                )

            images = sorted(
                path
                for path in split_root.rglob("*")
                if path.is_file()
                and path.suffix.lower()
                in VALID_IMAGE_EXTENSIONS
                and not path.name.startswith(".")
            )

            for path in images:
                yield parse_lsm_image(path, raw_root)
