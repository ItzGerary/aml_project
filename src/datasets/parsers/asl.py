"""Metadata parser for the American Sign Language dataset."""

from pathlib import Path
from collections.abc import Iterator

from src.datasets.schema import ImageRecord


DATASET_FOLDER = "dataset5"

SIGNERS = frozenset({
    "A", "B", "C", "D", "E",
})

CLASSES = frozenset({
    "a", "b", "c", "d", "e", "f",
    "g", "h", "i", "k", "l", "m",
    "n", "o", "p", "q", "r", "s",
    "t", "u", "v", "w", "x", "y",
})


def parse_asl_image(
    path: Path,
    raw_root: Path,
) -> ImageRecord:
    """Parse metadata from an individual ASL color image."""

    relative = path.relative_to(raw_root)
    parts = relative.parts

    if len(parts) != 5:
        raise ValueError(
            f"Unexpected ASL directory structure: {relative}"
        )

    (
        dataset,
        dataset_folder,
        signer_id,
        label,
        filename,
    ) = parts

    if dataset != "asl" or dataset_folder != DATASET_FOLDER:
        raise ValueError(
            f"Invalid ASL dataset path: {relative}"
        )

    if signer_id not in SIGNERS:
        raise ValueError(
            f"Unknown ASL signer: {signer_id}"
        )

    if label not in CLASSES:
        raise ValueError(
            f"Unknown ASL class: {label}"
        )

    if (
        not filename.startswith("color_")
        or path.suffix.lower() != ".png"
    ):
        raise ValueError(
            f"Invalid ASL color image: {relative}"
        )

    return ImageRecord(
        dataset="asl",
        relative_path=relative.as_posix(),
        label=label,
        signer_id=signer_id,
    )


def iter_asl_records(
    raw_root: Path,
) -> Iterator[ImageRecord]:
    """Yield ASL color image records in deterministic order."""

    dataset_root = (
        raw_root / "asl" / DATASET_FOLDER
    )

    if not dataset_root.is_dir():
        raise FileNotFoundError(
            f"ASL dataset not found: {dataset_root}"
        )

    for signer in sorted(SIGNERS):

        signer_root = dataset_root / signer

        if not signer_root.is_dir():
            raise FileNotFoundError(
                f"Missing ASL signer directory: {signer_root}"
            )

    images = sorted(
        path
        for path in dataset_root.rglob("*")
        if path.is_file()
        and path.name.startswith("color_")
        and path.suffix.lower() == ".png"
    )

    for path in images:
        yield parse_asl_image(path, raw_root)
