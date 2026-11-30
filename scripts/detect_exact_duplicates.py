"""Run global exact duplicate analysis on the audited manifest."""

import os
import tempfile

from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.datasets.audit import AUDITED_MANIFEST_COLUMNS

from src.datasets.deduplication import (
    find_exact_duplicates,
    summarize_dataset_duplicates,
)

from scripts.build_manifests import EXPECTED_COUNTS


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "data/processed/manifests/audited_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/processed/duplicates"
)


def atomic_write_csv(
    df: pd.DataFrame,
    output_path: Path,
) -> None:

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

            df.to_csv(
                file,
                index=False,
                lineterminator="\n",
            )

        os.replace(temporary_path, output_path)

    finally:

        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> None:

    start = perf_counter()

    print("=" * 65)
    print("GLOBAL EXACT DUPLICATE ANALYSIS")
    print("=" * 65)

    with INPUT_PATH.open("rb") as file:

        print(
            "Input SHA-256:",
            file_digest(file, "sha256").hexdigest(),
        )

    print("Loading audited manifest...", flush=True)

    df = pd.read_csv(
        INPUT_PATH,
        dtype=str,
        keep_default_na=False,
    )

    if tuple(df.columns) != AUDITED_MANIFEST_COLUMNS:
        raise ValueError("Unexpected audited manifest schema.")

    if df["dataset"].value_counts().to_dict() != EXPECTED_COUNTS:
        raise ValueError("Unexpected dataset inventory.")

    print("Input records:", len(df))

    print("\nDetecting exact duplicates...", flush=True)

    members, groups = find_exact_duplicates(df)

    dataset_summary = summarize_dataset_duplicates(df)

    print("\n" + "=" * 65)
    print("WITHIN-DATASET DUPLICATE SUMMARY")
    print("=" * 65)

    print(
        dataset_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    valid = df.loc[df["is_valid"] == "1"]

    print("\n" + "=" * 65)
    print("GLOBAL SUMMARY")
    print("=" * 65)

    print("Valid images:", len(valid))

    print(
        "Unique file hashes:",
        valid["file_sha256"].nunique(),
    )

    print(
        "Unique pixel hashes:",
        valid["pixel_sha256"].nunique(),
    )

    print(
        "Additional exact file copies:",
        len(valid) - valid["file_sha256"].nunique(),
    )

    print(
        "Additional exact pixel copies:",
        len(valid) - valid["pixel_sha256"].nunique(),
    )

    print("Exact duplicate groups:", len(groups))
    print("Images in exact duplicate groups:", len(members))

    print(
        "Groups with multiple encoded file versions:",
        int((groups["unique_file_hashes"] > 1).sum()),
    )

    print("\n" + "=" * 65)
    print("POTENTIAL LEAKAGE AND METADATA CONFLICTS")
    print("=" * 65)

    flags = {
        "cross_dataset": "Cross-dataset duplicate groups",
        "label_conflict": "Conflicting-label groups",
        "cross_signer": "Cross-signer duplicate groups",
        "cross_official_split": "Cross-official-split groups",
    }

    for column, description in flags.items():

        flagged = groups.loc[groups[column] == 1]

        print(f"\n{description}: {len(flagged):,}")

        print(
            "Images in flagged groups:",
            int(flagged["group_size"].sum()),
        )

        if not flagged.empty:

            example_ids = flagged[
                "duplicate_group_id"
            ].head(2)

            examples = members.loc[
                members["duplicate_group_id"].isin(
                    example_ids
                ),
                [
                    "dataset",
                    "label",
                    "signer_id",
                    "official_split",
                    "relative_path",
                ],
            ].head(8)

            print(examples.to_string(index=False))

    print("\nLARGEST EXACT DUPLICATE GROUPS")

    largest = groups.sort_values(
        ["group_size", "duplicate_group_id"],
        ascending=[False, True],
    ).head(10)

    print(
        largest.drop(
            columns=["duplicate_group_id"]
        ).to_string(index=False)
    )

    # Check that grouping accounts for all redundant pixels.
    global_excess = (
        len(valid) - valid["pixel_sha256"].nunique()
    )

    assert (
        len(members) - len(groups)
        == global_excess
    )

    assert (
        int(groups["group_size"].sum())
        == len(members)
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    member_path = OUTPUT_DIR / "exact_duplicate_members.csv"
    group_path = OUTPUT_DIR / "exact_duplicate_groups.csv"

    atomic_write_csv(members, member_path)
    atomic_write_csv(groups, group_path)

    print("\nOUTPUT FILES")
    print(member_path)
    print(group_path)

    print(f"\nElapsed time: {perf_counter() - start:.2f} seconds")

    print("No images were modified or removed.")
    print("Exact duplicate analysis: COMPLETED")


if __name__ == "__main__":
    main()
