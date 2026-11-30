"""Image quality inspection and content fingerprint generation."""

import csv
import os
import random
import struct
import tempfile
import warnings

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from io import BytesIO
from itertools import islice
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from src.datasets.schema import (
    ImageRecord,
    RAW_MANIFEST_COLUMNS,
)


AUDIT_COLUMNS = (
    "width",
    "height",
    "mode",
    "file_size",
    "is_valid",
    "error",
    "file_sha256",
    "pixel_sha256",
    "dhash",
)

AUDITED_MANIFEST_COLUMNS = (
    RAW_MANIFEST_COLUMNS + AUDIT_COLUMNS
)


def compute_pixel_sha256(image: Image.Image) -> str:
    """Hash decoded RGB pixels, including image dimensions."""

    rgb = image.convert("RGB")

    digest = sha256()

    digest.update(
        struct.pack(">II", rgb.width, rgb.height)
    )

    digest.update(rgb.tobytes())

    return digest.hexdigest()


def compute_dhash(image: Image.Image) -> str:
    """Compute a 64-bit difference hash as hexadecimal."""

    gray = image.convert("L").resize(
        (9, 8),
        Image.Resampling.BILINEAR,
    )

    pixels = gray.tobytes()

    value = 0

    for row in range(8):

        for col in range(8):

            index = row * 9 + col

            value = (
                (value << 1)
                | int(pixels[index + 1] > pixels[index])
            )

    return f"{value:016x}"


def audit_image(
    record: ImageRecord,
    raw_root: Path,
) -> dict:
    """Inspect one image without modifying the original file."""

    path = raw_root / record.relative_path

    result = record.to_dict()

    result.update({
        "width": None,
        "height": None,
        "mode": None,
        "file_size": None,
        "is_valid": 0,
        "error": None,
        "file_sha256": None,
        "pixel_sha256": None,
        "dhash": None,
    })

    # Read the file once.
    # Filesystem errors propagate rather than being silently
    # interpreted as corrupt image content.
    data = path.read_bytes()

    result["file_size"] = len(data)
    result["file_sha256"] = sha256(data).hexdigest()

    try:

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning,
            )

            with Image.open(BytesIO(data)) as image:

                result["width"] = image.width
                result["height"] = image.height
                result["mode"] = image.mode

                # Force complete image decoding.
                image.load()

                rgb = image.convert("RGB")

                result["pixel_sha256"] = (
                    compute_pixel_sha256(rgb)
                )

                result["dhash"] = compute_dhash(rgb)

                result["is_valid"] = 1

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as error:

        result["error"] = " ".join(
            f"{type(error).__name__}: {error}".split()
        )

        result["pixel_sha256"] = None
        result["dhash"] = None

    return result


def select_pilot_records(
    records: Iterable[ImageRecord],
    per_dataset: int = 500,
    seed: int = 42,
) -> list[ImageRecord]:
    """Select a reproducible random sample from each dataset."""

    if per_dataset < 1:
        raise ValueError("per_dataset must be positive.")

    rng = random.Random(seed)

    counts = Counter()
    reservoirs = defaultdict(list)

    for index, record in enumerate(records):

        dataset = record.dataset

        counts[dataset] += 1
        reservoir = reservoirs[dataset]

        if len(reservoir) < per_dataset:

            reservoir.append((index, record))

        else:

            selected = rng.randrange(counts[dataset])

            if selected < per_dataset:

                reservoir[selected] = (index, record)

    selected_records = [
        item
        for reservoir in reservoirs.values()
        for item in reservoir
    ]

    selected_records.sort(key=lambda item: item[0])

    return [
        record
        for _, record in selected_records
    ]


def iter_audited_records(
    records: Iterable[ImageRecord],
    raw_root: Path,
    workers: int = 8,
    batch_size: int = 512,
) -> Iterator[dict]:
    """Audit images with bounded parallelism and stable ordering."""

    if workers < 1:
        raise ValueError("workers must be positive.")

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    worker = partial(
        audit_image,
        raw_root=raw_root,
    )

    if workers == 1:

        for record in records:
            yield worker(record)

        return

    iterator = iter(records)

    with ProcessPoolExecutor(
        max_workers=workers,
    ) as executor:

        while True:

            batch = list(
                islice(iterator, batch_size)
            )

            if not batch:
                break

            yield from executor.map(
                worker,
                batch,
                chunksize=16,
            )


def write_audited_manifest(
    records: Iterable[ImageRecord],
    raw_root: Path,
    output_path: Path,
    *,
    workers: int = 8,
    expected_counts: dict[str, int] | None = None,
    progress_every: int = 10000,
) -> dict:
    """Write an audited manifest with atomic replacement."""

    raw_root = Path(raw_root).resolve()
    output_path = Path(output_path).resolve()

    if (
        output_path == raw_root
        or raw_root in output_path.parents
    ):
        raise ValueError(
            "Audit output must remain outside data/raw."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    counts = Counter()
    invalid_counts = Counter()
    sample_ids = set()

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
                fieldnames=AUDITED_MANIFEST_COLUMNS,
                lineterminator="\n",
            )

            writer.writeheader()

            for index, row in enumerate(
                iter_audited_records(
                    records,
                    raw_root,
                    workers=workers,
                ),
                start=1,
            ):

                sample_id = row["sample_id"]

                if sample_id in sample_ids:

                    raise ValueError(
                        f"Duplicate sample ID: {sample_id}"
                    )

                sample_ids.add(sample_id)

                dataset = row["dataset"]
                counts[dataset] += 1

                if not row["is_valid"]:
                    invalid_counts[dataset] += 1

                writer.writerow(row)

                if (
                    progress_every > 0
                    and index % progress_every == 0
                ):

                    print(
                        f"Audited {index:,} images | "
                        f"Invalid: {sum(invalid_counts.values()):,}",
                        flush=True,
                    )

        if not counts:
            raise ValueError("Cannot write an empty audit.")

        if (
            expected_counts is not None
            and dict(counts) != expected_counts
        ):

            raise ValueError(
                "Audit count mismatch. "
                f"Expected: {expected_counts}. "
                f"Actual: {dict(counts)}."
            )

        os.replace(
            temporary_path,
            output_path,
        )

    finally:

        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return {
        "counts": dict(counts),
        "invalid_counts": dict(invalid_counts),
    }
