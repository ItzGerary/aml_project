"""Deterministic, diversity-aware low-resource training subsets."""

from collections import deque
from hashlib import sha256
import random

import pandas as pd


SAMPLING_SEEDS = (42, 123, 2026)

SHOT_BUDGETS = (5, 20)

DATASETS = ("lsm", "arsl", "asl", "lse")

RANK_COLUMNS = (
    "dataset",
    "label",
    "sample_id",
    "sampling_seed",
    "sample_rank",
)

REQUIRED_COLUMNS = {
    "sample_id",
    "dataset",
    "label",
    "split",
    "group_id",
    "signer_id",
    "collection_id",
    "recording_hint",
    "frame_index",
}


def class_rng(seed, dataset, label):
    """Create an independent reproducible RNG per dataset/class."""

    key = f"{seed}:{dataset}:{label}"

    digest = sha256(key.encode("utf-8")).digest()

    return random.Random(
        int.from_bytes(digest, "big")
    )


def random_images(df, limit, rng):
    """Sample unique image IDs in deterministic random order."""

    ids = sorted(df["sample_id"].tolist())

    return rng.sample(
        ids,
        k=min(limit, len(ids)),
    )


def round_robin(sequences, limit, rng):
    """Interleave sequences without exhausting one group first."""

    queues = [
        deque(sequence)
        for sequence in sequences
        if len(sequence) > 0
    ]

    rng.shuffle(queues)

    selected = []

    while queues and len(selected) < limit:

        remaining = []

        for queue in queues:

            selected.append(queue.popleft())

            if queue:
                remaining.append(queue)

            if len(selected) == limit:
                return selected

        queues = remaining

    return selected


def temporal_images(df, limit, rng):
    """Spread observations across available frame positions."""

    if df["frame_index"].eq("").any():
        raise ValueError(
            "Recording-hint group has missing frame indices."
        )

    records = sorted(
        (
            int(row.frame_index),
            row.sample_id,
        )
        for row in df.itertuples(index=False)
    )

    count = min(limit, len(records))

    if count == 0:
        return []

    selected = []

    # Divide the ordered frames into equally sized bins.
    # Select one random observation from each bin.
    for i in range(count):

        start = i * len(records) // count

        stop = (i + 1) * len(records) // count

        _, sample_id = rng.choice(
            records[start:stop]
        )

        selected.append(sample_id)

    rng.shuffle(selected)

    return selected


def sample_lsm(df, limit, rng):
    """Balance signers, then collections within each signer."""

    if df["signer_id"].eq("").any():
        raise ValueError("Missing LSM signer metadata.")

    if df["collection_id"].eq("").any():
        raise ValueError("Missing LSM collection metadata.")

    signer_sequences = []

    for _, signer in df.groupby(
        "signer_id",
        sort=True,
    ):

        collection_sequences = []

        for _, collection in signer.groupby(
            "collection_id",
            sort=True,
        ):

            collection_sequences.append(
                random_images(
                    collection,
                    limit,
                    rng,
                )
            )

        signer_sequences.append(
            round_robin(
                collection_sequences,
                limit,
                rng,
            )
        )

    return round_robin(
        signer_sequences,
        limit,
        rng,
    )


def sample_asl(df, limit, rng):
    """Balance observations across available signers."""

    if df["signer_id"].eq("").any():
        raise ValueError("Missing ASL signer metadata.")

    sequences = [
        random_images(group, limit, rng)
        for _, group in df.groupby(
            "signer_id",
            sort=True,
        )
    ]

    return round_robin(sequences, limit, rng)


def sample_arsl(df, limit, rng):
    """Prefer distinct strong similarity components."""

    if df["group_id"].eq("").any():
        raise ValueError("Missing ArSL similarity group.")

    sequences = [
        random_images(group, limit, rng)
        for _, group in df.groupby(
            "group_id",
            sort=True,
        )
    ]

    return round_robin(sequences, limit, rng)


def sample_lse(df, limit, rng):
    """Balance recording hints and unidentified photographs."""

    sequences = []

    known = df.loc[
        df["recording_hint"].ne("")
    ]

    unknown = df.loc[
        df["recording_hint"].eq("")
    ]

    for _, group in known.groupby(
        "recording_hint",
        sort=True,
    ):

        sequences.append(
            temporal_images(group, limit, rng)
        )

    # Unidentified photographs are treated as one sampling
    # pool, not as verified independent recordings.
    if not unknown.empty:

        sequences.append(
            random_images(unknown, limit, rng)
        )

    return round_robin(sequences, limit, rng)


SAMPLERS = {
    "lsm": sample_lsm,
    "asl": sample_asl,
    "arsl": sample_arsl,
    "lse": sample_lse,
}


def build_ranked_samples(
    inventory,
    seed=42,
    max_shots=20,
):
    """Return ordered low-resource selections for each class."""

    missing = REQUIRED_COLUMNS - set(inventory.columns)

    if missing:
        raise ValueError(
            f"Missing inventory columns: {sorted(missing)}"
        )

    if (
        isinstance(max_shots, bool)
        or not isinstance(max_shots, int)
        or max_shots <= 0
    ):
        raise ValueError("Invalid sample budget.")

    if not inventory["sample_id"].is_unique:
        raise ValueError("Duplicate sample IDs.")

    if not inventory["dataset"].isin(DATASETS).all():
        raise ValueError("Unknown dataset.")

    if not inventory["split"].isin(
        ["train", "validation", "test"]
    ).all():
        raise ValueError("Unknown experimental split.")

    train = inventory.loc[
        inventory["split"].eq("train")
    ].copy()

    expected_classes = set(
        zip(inventory["dataset"], inventory["label"])
    )

    available_classes = set(
        zip(train["dataset"], train["label"])
    )

    if expected_classes != available_classes:
        raise ValueError(
            "A class is missing from the training inventory."
        )

    if train.empty:
        raise ValueError("Empty training inventory.")

    rows = []

    for (dataset, label), group in train.groupby(
        ["dataset", "label"],
        sort=True,
    ):

        if len(group) < max_shots:
            raise ValueError(
                f"Insufficient training images for "
                f"{dataset}/{label}: {len(group)}"
            )

        rng = class_rng(seed, dataset, label)

        selected = SAMPLERS[dataset](
            group,
            max_shots,
            rng,
        )

        if len(selected) != max_shots:
            raise ValueError(
                f"Incorrect sample count for {dataset}/{label}"
            )

        if len(set(selected)) != max_shots:
            raise ValueError("Repeated sampled image.")

        if not set(selected).issubset(
            set(group["sample_id"])
        ):
            raise ValueError("Invalid sampled image.")

        for rank, sample_id in enumerate(
            selected,
            start=1,
        ):

            rows.append({
                "dataset": dataset,
                "label": label,
                "sample_id": sample_id,
                "sampling_seed": seed,
                "sample_rank": rank,
            })

    return pd.DataFrame(
        rows,
        columns=RANK_COLUMNS,
    )


def select_budget(ranked, shots):
    """Extract a nested subset from the ordered selections."""

    if shots not in SHOT_BUDGETS:
        raise ValueError("Unsupported shot budget.")

    selected = ranked.loc[
        ranked["sample_rank"].le(shots)
    ].copy()

    expected_groups = ranked.groupby(
        ["dataset", "label", "sampling_seed"]
    ).ngroups

    counts = selected.groupby(
        ["dataset", "label", "sampling_seed"]
    ).size()

    if (
        len(counts) != expected_groups
        or not counts.eq(shots).all()
    ):
        raise ValueError("Incomplete low-resource subset.")

    return selected.reset_index(drop=True)
