"""Deterministic experimental inventory cleaning and grouping."""

import numpy as np
import pandas as pd

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src.datasets.deduplication import find_exact_duplicates


def assign_arsl_groups(arsl, edges):
    """Build deterministic groups from strong similarity edges."""

    ids = arsl["sample_id"].tolist()

    positions = {
        sid: i for i, sid in enumerate(ids)
    }

    if len(positions) != len(ids):
        raise ValueError("Duplicate ArSL sample IDs.")

    if not edges["decision"].isin(["strong", "review"]).all():
        raise ValueError("Unexpected candidate decision.")

    endpoints = (
        set(edges["sample_id_a"])
        | set(edges["sample_id_b"])
    )

    if not endpoints.issubset(positions):
        raise ValueError("Unknown ArSL candidate endpoint.")

    if edges["sample_id_a"].eq(edges["sample_id_b"]).any():
        raise ValueError("Self-referencing candidate edge.")

    strong = edges.loc[
        edges["decision"].eq("strong")
    ]

    if not ids:
        return {}, {}

    first = strong["sample_id_a"].map(
        positions
    ).to_numpy(dtype=np.int64)

    second = strong["sample_id_b"].map(
        positions
    ).to_numpy(dtype=np.int64)

    graph = coo_matrix(
        (
            np.ones(len(strong), dtype=np.int32),
            (first, second),
        ),
        shape=(len(ids), len(ids)),
    ).tocsr()

    _, components = connected_components(
        graph,
        directed=False,
    )

    members = pd.DataFrame({
        "sample_id": ids,
        "label": arsl["label"].tolist(),
        "component": components,
    })

    # Use the smallest sample ID as a stable group identifier.
    members["group_id"] = (
        "arsl:similarity:"
        + members.groupby("component")[
            "sample_id"
        ].transform("min")
    )

    members["mixed"] = (
        members.groupby("component")[
            "label"
        ].transform("nunique") > 1
    ).astype(int)

    return (
        dict(zip(members["sample_id"], members["group_id"])),
        dict(zip(members["sample_id"], members["mixed"])),
    )


def clean_inventory(audit, arsl_edges):
    """Return retained and excluded image inventories."""

    df = audit.sort_values(
        ["dataset", "relative_path", "sample_id"]
    ).reset_index(drop=True).copy()

    _, exact_groups = find_exact_duplicates(df)

    # These conditions require explicit handling rather
    # than automatic representative selection.
    for flag in (
        "cross_dataset",
        "cross_signer",
        "cross_official_split",
    ):
        if exact_groups[flag].eq(1).any():
            raise ValueError(
                f"Unresolved exact duplicate flag: {flag}"
            )

    reasons = pd.Series(
        "",
        index=df.index,
        dtype=object,
    )

    # 1. Exclude unreadable images.
    reasons.loc[df["is_valid"].eq("0")] = (
        "invalid_image"
    )

    # 2. Exclude every member of conflicting-label
    # exact duplicate groups.
    conflicts = set(
        exact_groups.loc[
            exact_groups["label_conflict"].eq(1),
            "duplicate_group_id",
        ].str.removeprefix("exact_")
    )

    conflict_mask = (
        reasons.eq("")
        & df["pixel_sha256"].isin(conflicts)
    )

    reasons.loc[conflict_mask] = (
        "exact_label_conflict"
    )

    # 3. Retain the first deterministic representative
    # of each remaining exact pixel group.
    eligible = df.loc[reasons.eq("")]

    redundant = eligible.loc[
        eligible["pixel_sha256"].duplicated(keep="first")
    ].index

    reasons.loc[redundant] = "exact_redundant"

    # 4. Protect the original LSE evaluation partition.
    evaluation = df.loc[
        df["dataset"].eq("lse")
        & df["official_split"].eq("evaluation")
        & df["recording_hint"].ne("")
    ]

    evaluation_hints = set(
        evaluation["recording_hint"]
    )

    recording_overlap = (
        reasons.eq("")
        & df["dataset"].eq("lse")
        & df["official_split"].isin(["train", "validation"])
        & df["recording_hint"].isin(evaluation_hints)
    )

    reasons.loc[recording_overlap] = (
        "lse_evaluation_recording_hint_overlap"
    )

    excluded = df.loc[reasons.ne("")].copy()

    excluded["exclusion_reason"] = (
        reasons.loc[excluded.index]
    )

    cleaned = df.loc[reasons.eq("")].copy()

    cleaned["group_id"] = ""
    cleaned["arsl_mixed_label"] = 0

    # 5. Known signer grouping.
    for dataset in ("lsm", "asl"):

        mask = cleaned["dataset"].eq(dataset)

        if cleaned.loc[mask, "signer_id"].eq("").any():
            raise ValueError(
                f"Missing signer metadata: {dataset}"
            )

        cleaned.loc[mask, "group_id"] = (
            dataset + ":signer:"
            + cleaned.loc[mask, "signer_id"]
        )

    # 6. ArSL strong-component grouping.
    arsl_mask = cleaned["dataset"].eq("arsl")

    group_map, mixed_map = assign_arsl_groups(
        cleaned.loc[arsl_mask],
        arsl_edges,
    )

    if arsl_mask.any():

        cleaned.loc[arsl_mask, "group_id"] = (
            cleaned.loc[arsl_mask, "sample_id"].map(group_map)
        )

        cleaned.loc[arsl_mask, "arsl_mixed_label"] = (
            cleaned.loc[arsl_mask, "sample_id"]
            .map(mixed_map)
            .astype("int64")
        )

    # 7. LSE recording hints or administrative singletons.
    lse_mask = cleaned["dataset"].eq("lse")

    known = (
        lse_mask
        & cleaned["recording_hint"].ne("")
    )

    unknown = (
        lse_mask
        & cleaned["recording_hint"].eq("")
    )

    cleaned.loc[known, "group_id"] = (
        "lse:hint:"
        + cleaned.loc[known, "recording_hint"]
    )

    cleaned.loc[unknown, "group_id"] = (
        "lse:singleton:"
        + cleaned.loc[unknown, "sample_id"]
    )

    if (
        cleaned["group_id"].isna().any()
        or cleaned["group_id"].eq("").any()
    ):
        raise ValueError("Missing partitioning group.")

    assert cleaned["sample_id"].is_unique
    assert excluded["sample_id"].is_unique
    assert cleaned["pixel_sha256"].is_unique

    assert not (
        set(cleaned["sample_id"])
        & set(excluded["sample_id"])
    )

    assert len(cleaned) + len(excluded) == len(df)

    return (
        cleaned.reset_index(drop=True),
        excluded.reset_index(drop=True),
    )
