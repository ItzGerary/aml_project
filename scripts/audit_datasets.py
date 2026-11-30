"""Run the complete dataset audit or a reproducible pilot."""

import argparse

from hashlib import file_digest
from pathlib import Path
from time import perf_counter

from src.datasets.manifest import read_manifest

from src.datasets.audit import (
    select_pilot_records,
    write_audited_manifest,
)

from scripts.build_manifests import EXPECTED_COUNTS


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_DIR = (
    PROJECT_ROOT / "data/processed/manifests"
)


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Inspect and fingerprint dataset images."
    )

    parser.add_argument(
        "--raw-root",
        type=Path,
        default=PROJECT_ROOT / "data/raw",
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST_DIR / "raw_manifest.csv",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Inspect a random sample from each dataset.",
    )

    parser.add_argument(
        "--pilot-per-dataset",
        type=int,
        default=500,
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be positive.")

    if args.pilot_per_dataset < 1:
        parser.error("--pilot-per-dataset must be positive.")

    raw_root = args.raw_root.resolve()
    manifest_path = args.manifest.resolve()

    output_name = (
        "pilot_audit.csv"
        if args.pilot
        else "audited_manifest.csv"
    )

    output_path = (
        args.output or MANIFEST_DIR / output_name
    ).resolve()

    if not raw_root.is_dir():
        parser.error("Raw dataset directory not found.")

    if not manifest_path.is_file():
        parser.error("Raw manifest not found.")

    if output_path == manifest_path:
        parser.error("Cannot overwrite the raw manifest.")

    if (
        output_path == raw_root
        or raw_root in output_path.parents
    ):
        parser.error("Cannot write audit output inside data/raw.")

    if (
        args.pilot
        and output_path.name == "audited_manifest.csv"
    ):
        parser.error(
            "Pilot must not overwrite the complete audit."
        )

    start = perf_counter()

    with manifest_path.open("rb") as file:

        source_checksum = file_digest(
            file,
            "sha256",
        ).hexdigest()

    print("=" * 65)
    print("DATASET IMAGE QUALITY AUDIT")
    print("=" * 65)

    print("Mode:", "Pilot" if args.pilot else "Full")
    print("Workers:", args.workers)
    print("Input manifest:", manifest_path)
    print("Input SHA-256:", source_checksum)
    print("Output:", output_path)

    records = read_manifest(manifest_path)

    if args.pilot:

        print(
            "\nSelecting reproducible pilot records...",
            flush=True,
        )

        records = select_pilot_records(
            records,
            per_dataset=args.pilot_per_dataset,
            seed=42,
        )

        expected_counts = {
            dataset: min(
                count,
                args.pilot_per_dataset,
            )
            for dataset, count
            in EXPECTED_COUNTS.items()
        }

    else:

        expected_counts = EXPECTED_COUNTS

    print("\nStarting image audit...", flush=True)

    summary = write_audited_manifest(
        records,
        raw_root,
        output_path,
        workers=args.workers,
        expected_counts=expected_counts,
        progress_every=(
            500 if args.pilot else 10000
        ),
    )

    elapsed = perf_counter() - start

    counts = summary["counts"]
    invalid_counts = summary["invalid_counts"]

    total = sum(counts.values())
    invalid = sum(invalid_counts.values())

    print("\nAUDIT SUMMARY")

    for dataset, count in counts.items():

        invalid_count = invalid_counts.get(dataset, 0)
        valid_count = count - invalid_count

        print(
            f"{dataset.upper():<8} "
            f"total={count:>8,} | "
            f"valid={valid_count:>8,} | "
            f"invalid={invalid_count:>6,}"
        )

    print("\nTotal audited:", total)
    print("Valid images:", total - invalid)
    print("Invalid images:", invalid)

    print(
        f"Invalid percentage: "
        f"{100 * invalid / total:.4f}%"
    )

    print(
        f"Output size: "
        f"{output_path.stat().st_size / 1024**2:.2f} MiB"
    )

    print(f"Elapsed time: {elapsed:.2f} seconds")

    print(
        f"Average throughput: "
        f"{total / elapsed:.2f} images/second"
    )

    with output_path.open("rb") as file:

        output_checksum = file_digest(
            file,
            "sha256",
        ).hexdigest()

    print("Audit SHA-256:", output_checksum)

    print("\nAudit execution: COMPLETED")


if __name__ == "__main__":
    main()
