"""Generate the unified raw dataset manifest."""

import argparse
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

from src.datasets.manifest import (
    iter_all_records,
    write_manifest,
)

from src.datasets.parsers.lsm import CLASSES as LSM_CLASSES
from src.datasets.parsers.arsl import CLASSES as ARSL_CLASSES
from src.datasets.parsers.asl import CLASSES as ASL_CLASSES
from src.datasets.parsers.lse import CLASSES as LSE_CLASSES


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_COUNTS = {
    "lsm": 279716,
    "arsl": 54049,
    "asl": 65774,
    "lse": 66942,
}

EXPECTED_CLASSES = {
    "lsm": set(LSM_CLASSES),
    "arsl": set(ARSL_CLASSES),
    "asl": set(ASL_CLASSES),
    "lse": set(LSE_CLASSES),
}


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Build the unified raw dataset manifest."
    )

    parser.add_argument(
        "--raw-root",
        type=Path,
        default=PROJECT_ROOT / "data/raw",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data/processed/manifests/raw_manifest.csv"
        ),
    )

    args = parser.parse_args()

    raw_root = args.raw_root.resolve()
    output_path = args.output.resolve()

    if not raw_root.is_dir():
        parser.error(f"Raw dataset directory not found: {raw_root}")

    if (
        output_path == raw_root
        or raw_root in output_path.parents
    ):
        parser.error(
            "Generated manifests must remain outside data/raw."
        )

    start = perf_counter()

    print("=" * 65)
    print("UNIFIED RAW MANIFEST GENERATION")
    print("=" * 65)

    print("Raw root:", raw_root)
    print("Output:", output_path)

    def progress_records():

        previous_dataset = None

        for index, record in enumerate(
            iter_all_records(raw_root),
            start=1,
        ):

            if record.dataset != previous_dataset:

                print(
                    f"\nProcessing {record.dataset.upper()}...",
                    flush=True,
                )

                previous_dataset = record.dataset

            if index % 50000 == 0:

                print(
                    f"Total processed: {index:,}",
                    flush=True,
                )

            yield record

    counts = write_manifest(
        progress_records(),
        output_path,
        expected_counts=EXPECTED_COUNTS,
        expected_classes=EXPECTED_CLASSES,
    )

    print("\nDATASET SUMMARY")

    for dataset, count in counts.items():

        print(
            f"{dataset.upper():<10} "
            f"{count:>10,} images"
        )

    print("-" * 35)
    print(f"{'TOTAL':<10} {sum(counts.values()):>10,} images")

    size_mib = (
        output_path.stat().st_size / 1024**2
    )

    with output_path.open("rb") as file:
        checksum = file_digest(
            file,
            "sha256",
        ).hexdigest()

    print(f"\nManifest size: {size_mib:.2f} MiB")
    print("Manifest SHA-256:", checksum)
    print(f"Elapsed time: {perf_counter() - start:.2f} seconds")

    print("\nManifest generation: PASSED")


if __name__ == "__main__":
    main()
