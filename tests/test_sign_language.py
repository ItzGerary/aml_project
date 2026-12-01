"""Tests for the unified dataset and loader."""

import pandas as pd
import pytest
import torch

from PIL import Image

from src.datasets.sign_language import ManifestIndex

from src.datasets.loaders import build_dataloader


@pytest.fixture
def prepared_inventory(tmp_path):

    raw_root = tmp_path / "raw"
    splits_root = tmp_path / "splits"

    splits_root.mkdir()

    rows = []

    for label in ("a", "b"):

        for split, count in (
            ("train", 25),
            ("validation", 2),
            ("test", 2),
        ):

            for i in range(count):

                sid = f"{label}-{split}-{i:02d}"

                relative_path = f"asl/{sid}.png"

                path = raw_root / relative_path

                path.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                Image.new(
                    "RGB",
                    (80, 120),
                    color=(100, 150, 200),
                ).save(path)

                rows.append({
                    "sample_id": sid,
                    "dataset": "asl",
                    "relative_path": relative_path,
                    "label": label,
                    "split": split,
                })

    df = pd.DataFrame(rows)

    manifest_path = tmp_path / "manifest.csv"

    df.to_csv(manifest_path, index=False)

    for shots in (5, 20):

        selected = []

        for label in ("a", "b"):

            for i in range(shots):

                selected.append({
                    "dataset": "asl",
                    "label": label,
                    "sample_id": f"{label}-train-{i:02d}",
                    "sampling_seed": 42,
                    "sample_rank": i + 1,
                })

        pd.DataFrame(selected).to_csv(
            splits_root
            / f"low_resource_asl_{shots}shot_seed42.csv",
            index=False,
        )

    return (
        ManifestIndex(manifest_path),
        raw_root,
        splits_root,
    )


def test_full_data_selection(prepared_inventory):

    index, raw, _ = prepared_inventory

    train = index.build_dataset("asl", "train", raw)
    val = index.build_dataset("asl", "validation", raw)
    test = index.build_dataset("asl", "test", raw)

    assert len(train) == 50
    assert len(val) == 4
    assert len(test) == 4


def test_class_mapping_consistency(prepared_inventory):

    index, raw, subsets = prepared_inventory

    full = index.build_dataset("asl", "train", raw)

    low = index.build_dataset(
        "asl",
        "train",
        raw,
        shots=5,
        sampling_seed=42,
        splits_root=subsets,
    )

    assert full.class_to_idx == {"a": 0, "b": 1}

    assert full.class_to_idx == low.class_to_idx

    assert low.num_classes == 2


def test_item_structure(prepared_inventory):

    index, raw, _ = prepared_inventory

    dataset = index.build_dataset(
        "asl",
        "validation",
        raw,
    )

    item = dataset[0]

    assert item["image"].shape == (3, 128, 128)

    assert item["image"].dtype == torch.float32

    assert torch.isfinite(item["image"]).all()

    assert item["target"] in (0, 1)

    assert item["dataset"] == "asl"

    assert item["sample_id"] == dataset.sample_ids[0]


@pytest.mark.parametrize("shots", [5, 20])
def test_low_resource_counts(prepared_inventory, shots):

    index, raw, subsets = prepared_inventory

    dataset = index.build_dataset(
        "asl",
        "train",
        raw,
        shots=shots,
        sampling_seed=42,
        splits_root=subsets,
    )

    assert len(dataset) == shots * 2

    assert dataset.targets.count(0) == shots
    assert dataset.targets.count(1) == shots

    assert all(
        "-train-" in sid
        for sid in dataset.sample_ids
    )


def test_low_resource_validation_rejected(prepared_inventory):

    index, raw, subsets = prepared_inventory

    with pytest.raises(
        ValueError,
        match="restricted to training",
    ):

        index.build_dataset(
            "asl",
            "validation",
            raw,
            shots=5,
            sampling_seed=42,
            splits_root=subsets,
        )


def test_subset_leakage_rejected(prepared_inventory):

    index, raw, subsets = prepared_inventory

    path = subsets / "low_resource_asl_5shot_seed42.csv"

    df = pd.read_csv(path)

    df.loc[0, "sample_id"] = "a-test-00"

    df.to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match="non-training samples",
    ):

        index.build_dataset(
            "asl",
            "train",
            raw,
            shots=5,
            sampling_seed=42,
            splits_root=subsets,
        )


def test_dataloader_keeps_final_batch(prepared_inventory):

    index, raw, subsets = prepared_inventory

    dataset = index.build_dataset(
        "asl",
        "train",
        raw,
        shots=5,
        sampling_seed=42,
        splits_root=subsets,
        augment=False,
    )

    loader = build_dataloader(
        dataset,
        batch_size=4,
        num_workers=0,
    )

    batches = list(loader)

    assert [
        len(batch["target"])
        for batch in batches
    ] == [4, 4, 2]

    assert batches[0]["image"].shape == (
        4, 3, 128, 128
    )

    assert batches[0]["target"].dtype == torch.int64

    ids = [
        sid
        for batch in batches
        for sid in batch["sample_id"]
    ]

    assert len(ids) == len(set(ids)) == len(dataset)


def test_loader_order_reproducibility(prepared_inventory):

    index, raw, _ = prepared_inventory

    dataset = index.build_dataset(
        "asl",
        "train",
        raw,
        augment=False,
    )

    def collect(seed):

        loader = build_dataloader(
            dataset,
            batch_size=8,
            num_workers=0,
            seed=seed,
        )

        return [
            sid
            for batch in loader
            for sid in batch["sample_id"]
        ]

    assert collect(42) == collect(42)

    assert collect(42) != collect(123)


def test_evaluation_order(prepared_inventory):

    index, raw, _ = prepared_inventory

    dataset = index.build_dataset(
        "asl",
        "test",
        raw,
    )

    loader = build_dataloader(
        dataset,
        batch_size=3,
        num_workers=0,
    )

    ids = [
        sid
        for batch in loader
        for sid in batch["sample_id"]
    ]

    assert ids == list(dataset.sample_ids)
