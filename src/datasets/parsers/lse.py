"""Metadata parser for the Spanish Sign Language dataset."""

import re
from pathlib import Path
from collections.abc import Iterator

from src.datasets.schema import (
    ImageRecord,
    VALID_IMAGE_EXTENSIONS,
)


RESOLUTION_FOLDER = "192"
VARIANT_FOLDER = "Original"

OFFICIAL_SPLITS = {
    "Train": "train",
    "Validation": "validation",
    "Evaluation": "evaluation",
}

CLASSES = frozenset({
    "A", "B", "C", "CH", "D", "E",
    "F", "G", "H", "I", "K", "L",
    "M", "N", "O", "P", "Q", "R",
    "S", "T", "U", "W", "X",
})

FRAME_PATTERN = re.compile(
    r"^(.+)-img-(\d+)$",
    re.IGNORECASE,
)


def parse_lse_image(
    path: Path,
    raw_root: Path,
) -> ImageRecord:
    """Parse metadata from an individual original LSE image."""

    relative = path.relative_to(raw_root)
    parts = relative.parts

    if len(parts) != 6:
        raise ValueError(
            f"Unexpected LSE directory structure: {relative}"
        )

    (
        dataset,
        resolution,
        variant,
        split_folder,
        label,
        filename,
    ) = parts

    if dataset != "lse":
        raise ValueError(
            f"Invalid LSE dataset path: {relative}"
        )

    if resolution != RESOLUTION_FOLDER:
        raise ValueError(
            f"Unexpected LSE resolution variant: {resolution}"
        )

    if variant != VARIANT_FOLDER:
        raise ValueError(
            f"Unsupported LSE image variant: {variant}"
        )

    if split_folder not in OFFICIAL_SPLITS:
        raise ValueError(
            f"Unknown LSE partition: {split_folder}"
        )

    if label not in CLASSES:
        raise ValueError(
            f"Unknown LSE class: {label}"
        )

    if filename.startswith("."):
        raise ValueError(
            f"Invalid hidden image file: {relative}"
        )

    recording_hint = None
    frame_index = None

    match = FRAME_PATTERN.fullmatch(path.stem)

    if match is not None:

        recording_name = match.group(1).lower()

        recording_hint = f"{label}/{recording_name}"
        frame_index = int(match.group(2))

    return ImageRecord(
        dataset="lse",
        relative_path=relative.as_posix(),
        label=label,
        recording_hint=recording_hint,
        frame_index=frame_index,
        official_split=OFFICIAL_SPLITS[split_folder],
    )


def iter_lse_records(
    raw_root: Path,
) -> Iterator[ImageRecord]:
    """Yield original LSE image records in deterministic order."""

    dataset_root = (
        raw_root
        / "lse"
        / RESOLUTION_FOLDER
        / VARIANT_FOLDER
    )

    if not dataset_root.is_dir():
        raise FileNotFoundError(
            f"LSE dataset not found: {dataset_root}"
        )

    for split_folder in OFFICIAL_SPLITS:

        split_root = dataset_root / split_folder

        if not split_root.is_dir():
            raise FileNotFoundError(
                f"Missing LSE partition: {split_root}"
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
            yield parse_lse_image(path, raw_root)
