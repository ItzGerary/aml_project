"""Exact duplicate detection and leakage diagnostics."""

import pandas as pd


MEMBER_COLUMNS = (
    "duplicate_group_id",
    "sample_id",
    "dataset",
    "relative_path",
    "label",
    "signer_id",
    "recording_id",
    "recording_hint",
    "official_split",
    "file_sha256",
    "pixel_sha256",
    "dhash",
)

GROUP_COLUMNS = (
    "duplicate_group_id",
    "group_size",
    "unique_file_hashes",
    "datasets",
    "num_datasets",
    "cross_dataset",
    "label_conflict",
    "cross_signer",
    "cross_official_split",
)

REQUIRED_COLUMNS = (
    set(MEMBER_COLUMNS)
    - {"duplicate_group_id"}
    | {"is_valid"}
)


def validate_duplicate_input(df: pd.DataFrame) -> None:
    """Validate metadata required for duplicate analysis."""

    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing duplicate-analysis columns: {sorted(missing)}"
        )

    if not df["sample_id"].is_unique:
        raise ValueError("Duplicate sample IDs in audited manifest.")

    if not df["is_valid"].isin(["0", "1"]).all():
        raise ValueError("Invalid image validity field.")

    if not df["file_sha256"].str.fullmatch(
        r"[0-9a-f]{64}"
    ).fillna(False).all():
        raise ValueError("Invalid file SHA-256 fingerprint.")

    valid = df.loc[df["is_valid"] == "1"]

    if not valid["pixel_sha256"].str.fullmatch(
        r"[0-9a-f]{64}"
    ).fillna(False).all():
        raise ValueError("Invalid pixel SHA-256 fingerprint.")

    # Identical encoded files should not produce different
    # decoded pixel fingerprints in the same audit.
    pairs = valid[
        ["file_sha256", "pixel_sha256"]
    ].drop_duplicates()

    if pairs["file_sha256"].duplicated().any():
        raise ValueError(
            "Identical file hashes have inconsistent pixel hashes."
        )


def has_multiple_known_values(
    group: pd.DataFrame,
    column: str,
) -> bool:
    """Check for multiple known values within one dataset."""

    known = group.loc[
        group[column].notna()
        & group[column].ne("")
    ]

    return known[column].nunique() > 1


def find_exact_duplicates(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return exact duplicate members and group summaries.

    Groups are defined by identical decoded RGB pixel hashes.

    Conflict checks are performed within each dataset because
    label spaces, signer identifiers and partition names are
    dataset-specific.

    Invalid images are not included in pixel duplicate groups.
    """

    validate_duplicate_input(df)

    valid = df.loc[df["is_valid"] == "1"]

    # Keep every member of every repeated pixel hash.
    repeated = valid["pixel_sha256"].duplicated(
        keep=False
    )

    columns = [
        column
        for column in MEMBER_COLUMNS
        if column != "duplicate_group_id"
    ]

    members = valid.loc[
        repeated,
        columns,
    ].copy()

    members["duplicate_group_id"] = (
        members["pixel_sha256"].map(
            lambda value: f"exact_{value}"
        )
    )

    members = members.loc[
        :,
        list(MEMBER_COLUMNS),
    ]

    members = members.sort_values(
        ["duplicate_group_id", "dataset", "sample_id"]
    ).reset_index(drop=True)

    summaries = []

    for group_id, group in members.groupby(
        "duplicate_group_id",
        sort=True,
    ):

        datasets = sorted(group["dataset"].unique())

        label_conflict = False
        cross_signer = False
        cross_official_split = False

        for _, dataset_group in group.groupby(
            "dataset",
            sort=False,
        ):

            label_conflict |= (
                dataset_group["label"].nunique() > 1
            )

            cross_signer |= has_multiple_known_values(
                dataset_group,
                "signer_id",
            )

            cross_official_split |= (
                has_multiple_known_values(
                    dataset_group,
                    "official_split",
                )
            )

        summaries.append({
            "duplicate_group_id": group_id,
            "group_size": len(group),
            "unique_file_hashes": (
                group["file_sha256"].nunique()
            ),
            "datasets": "|".join(datasets),
            "num_datasets": len(datasets),
            "cross_dataset": int(len(datasets) > 1),
            "label_conflict": int(label_conflict),
            "cross_signer": int(cross_signer),
            "cross_official_split": int(
                cross_official_split
            ),
        })

    groups = pd.DataFrame(
        summaries,
        columns=GROUP_COLUMNS,
    )

    return members, groups


def summarize_dataset_duplicates(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate within-dataset exact duplication statistics."""

    valid = df.loc[df["is_valid"] == "1"]

    summaries = []

    for dataset, group in valid.groupby(
        "dataset",
        sort=True,
    ):

        total = len(group)

        unique_files = group["file_sha256"].nunique()
        unique_pixels = group["pixel_sha256"].nunique()

        repeated = group["pixel_sha256"].duplicated(
            keep=False
        )

        duplicate_members = group.loc[repeated]

        summaries.append({
            "dataset": dataset,
            "valid_images": total,
            "unique_file_hashes": unique_files,
            "unique_pixel_hashes": unique_pixels,
            "extra_file_copies": total - unique_files,
            "extra_pixel_copies": total - unique_pixels,
            "duplicate_groups": (
                duplicate_members["pixel_sha256"].nunique()
            ),
            "duplicate_members": len(duplicate_members),
            "duplicate_excess_pct": (
                100 * (total - unique_pixels) / total
            ),
        })

    return pd.DataFrame(summaries)
