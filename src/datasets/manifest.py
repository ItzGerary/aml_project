"""Unified dataset manifest generation and loading."""

import csv
import os
import tempfile

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

from src.datasets.schema import (
    ImageRecord,
    RAW_MANIFEST_COLUMNS,
)

from src.datasets.parsers.lsm import iter_lsm_records
from src.datasets.parsers.arsl import iter_arsl_records
from src.datasets.parsers.asl import iter_asl_records
from src.datasets.parsers.lse import iter_lse_records


DATASET_PARSERS = {
    "lsm": iter_lsm_records,
    "arsl": iter_arsl_records,
    "asl": iter_asl_records,
    "lse": iter_lse_records,
}

DATASET_ORDER = (
    "lsm",
    "arsl",
    "asl",
    "lse",
)

OPTIONAL_STRING_FIELDS = (
    "signer_id",
    "recording_id",
    "recording_hint",
    "official_split",
    "collection_id",
)


def iter_all_records(
    raw_root: Path,
) -> Iterator[ImageRecord]:
    """Yield records from all datasets in a fixed order."""

    for dataset in DATASET_ORDER:
        parser = DATASET_PARSERS[dataset]
        yield from parser(raw_root)


def write_manifest(
    records: Iterable[ImageRecord],
    output_path: Path,
    *,
    expected_counts: dict[str, int] | None = None,
    expected_classes: dict[str, set[str]] | None = None,
) -> dict[str, int]:
    """Write a validated manifest using atomic replacement.

    An existing manifest is preserved if generation fails.
    """

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    sample_ids = set()
    dataset_counts = Counter()
    dataset_classes = defaultdict(set)

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:

            temporary_path = Path(file.name)

            writer = csv.DictWriter(
                file,
                fieldnames=RAW_MANIFEST_COLUMNS,
                lineterminator="\n",
            )

            writer.writeheader()

            for record in records:

                if not isinstance(record, ImageRecord):
                    raise TypeError(
                        "Expected an ImageRecord object."
                    )

                row = record.to_dict()
                sample_id = row["sample_id"]

                if sample_id in sample_ids:
                    raise ValueError(
                        f"Duplicate sample ID: "
                        f"{record.relative_path}"
                    )

                sample_ids.add(sample_id)

                dataset_counts[record.dataset] += 1

                dataset_classes[record.dataset].add(
                    record.label
                )

                writer.writerow(row)

        if not sample_ids:
            raise ValueError(
                "Cannot write an empty manifest."
            )

        if expected_counts is not None:

            if dict(dataset_counts) != expected_counts:

                raise ValueError(
                    "Dataset count mismatch. "
                    f"Expected: {expected_counts}. "
                    f"Actual: {dict(dataset_counts)}."
                )

        if expected_classes is not None:

            if dict(dataset_classes) != expected_classes:

                raise ValueError(
                    "Dataset class coverage mismatch."
                )

        os.replace(
            temporary_path,
            output_path,
        )

    finally:

        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return dict(dataset_counts)


def read_manifest(
    manifest_path: Path,
) -> Iterator[ImageRecord]:
    """Read and validate records from a raw manifest."""

    manifest_path = Path(manifest_path)
    sample_ids = set()

    with manifest_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        if tuple(reader.fieldnames or []) != RAW_MANIFEST_COLUMNS:

            raise ValueError(
                "Unexpected manifest columns."
            )

        for row_number, row in enumerate(
            reader,
            start=2,
        ):

            try:

                if (
                    None in row
                    or any(value is None for value in row.values())
                ):
                    raise ValueError(
                        "Incorrect number of CSV fields."
                    )

                optional_values = {
                    field: row[field] or None
                    for field in OPTIONAL_STRING_FIELDS
                }

                frame_index = (
                    int(row["frame_index"])
                    if row["frame_index"] != ""
                    else None
                )

                record = ImageRecord(
                    dataset=row["dataset"],
                    relative_path=row["relative_path"],
                    label=row["label"],
                    frame_index=frame_index,
                    **optional_values,
                )

                if record.sample_id != row["sample_id"]:

                    raise ValueError(
                        "Sample ID does not match image path."
                    )

                if record.sample_id in sample_ids:

                    raise ValueError(
                        "Duplicate sample ID."
                    )

                sample_ids.add(record.sample_id)

            except (ValueError, TypeError, KeyError) as error:

                raise ValueError(
                    f"Invalid manifest row "
                    f"{row_number}: {error}"
                ) from error

            yield record

    if not sample_ids:
        raise ValueError("Manifest contains no records.")
