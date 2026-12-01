"""Unified PyTorch dataset for sign-language experiments."""

from pathlib import Path, PurePosixPath

import pandas as pd

from PIL import Image
from torch.utils.data import Dataset

from src.datasets.transforms import (
    IMAGE_SIZE,
    build_transforms,
)


DATASETS = ("lsm", "arsl", "asl", "lse")

SPLITS = ("train", "validation", "test")

SHOT_BUDGETS = (5, 20)

SAMPLING_SEEDS = (42, 123, 2026)

MANIFEST_COLUMNS = (
    "sample_id",
    "dataset",
    "relative_path",
    "label",
    "split",
)

SUBSET_COLUMNS = (
    "dataset",
    "label",
    "sample_id",
    "sampling_seed",
    "sample_rank",
)


class ManifestIndex:
    """Load the partition inventory once and reuse it."""

    def __init__(self, manifest_path):

        self.manifest_path = Path(manifest_path)

        self.inventory = pd.read_csv(
            self.manifest_path,
            dtype=str,
            keep_default_na=False,
            usecols=list(MANIFEST_COLUMNS),
        )

        if self.inventory.empty:
            raise ValueError("Empty partition inventory.")

        if not self.inventory["sample_id"].is_unique:
            raise ValueError("Duplicate sample IDs.")

        if not self.inventory["dataset"].isin(DATASETS).all():
            raise ValueError("Unknown dataset.")

        if not self.inventory["split"].isin(SPLITS).all():
            raise ValueError("Unknown partition.")

        if self.inventory[list(MANIFEST_COLUMNS)].eq("").any().any():
            raise ValueError("Missing required metadata.")

        self.class_mappings = {}

        for dataset, group in self.inventory.groupby(
            "dataset",
            sort=True,
        ):

            classes = sorted(
                group.loc[
                    group["split"].eq("train"),
                    "label",
                ].unique()
            )

            if not classes:
                raise ValueError(
                    f"No training classes for {dataset}."
                )

            if set(classes) != set(group["label"]):
                raise ValueError(
                    f"Inconsistent class coverage: {dataset}"
                )

            self.class_mappings[dataset] = {
                label: index
                for index, label in enumerate(classes)
            }

    def get_class_mapping(self, dataset):

        if dataset not in self.class_mappings:
            raise ValueError(
                f"Unavailable dataset: {dataset}"
            )

        return dict(self.class_mappings[dataset])

    def select(
        self,
        dataset,
        split,
        shots=None,
        sampling_seed=None,
        splits_root=None,
    ):
        """Select full-data or fixed low-resource observations."""

        mapping = self.get_class_mapping(dataset)

        if split not in SPLITS:
            raise ValueError("Unknown partition.")

        rows = self.inventory.loc[
            self.inventory["dataset"].eq(dataset)
            & self.inventory["split"].eq(split)
        ].copy()

        if rows.empty:
            raise ValueError("Empty dataset partition.")

        if set(rows["label"]) != set(mapping):
            raise ValueError("Incomplete partition class coverage.")

        # Full-data mode.
        if shots is None:

            if sampling_seed is not None:
                raise ValueError(
                    "Sampling seed requires a shot budget."
                )

            return rows.sort_values(
                "sample_id"
            ).reset_index(drop=True)

        # Low-resource mode.
        if split != "train":
            raise ValueError(
                "Low-resource sampling is restricted to training."
            )

        if shots not in SHOT_BUDGETS:
            raise ValueError("Unsupported shot budget.")

        if sampling_seed not in SAMPLING_SEEDS:
            raise ValueError("Unsupported sampling seed.")

        if splits_root is None:
            raise ValueError("Missing subset directory.")

        filename = (
            f"low_resource_{dataset}_"
            f"{shots}shot_seed{sampling_seed}.csv"
        )

        path = Path(splits_root) / filename

        subset = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
        )

        if tuple(subset.columns) != SUBSET_COLUMNS:
            raise ValueError("Invalid subset schema.")

        if not subset["sample_id"].is_unique:
            raise ValueError("Duplicate subset IDs.")

        if not subset["dataset"].eq(dataset).all():
            raise ValueError("Incorrect subset dataset.")

        if not subset["sampling_seed"].eq(
            str(sampling_seed)
        ).all():
            raise ValueError("Incorrect subset sampling seed.")

        if set(subset["label"]) != set(mapping):
            raise ValueError("Incomplete subset class coverage.")

        subset["sample_rank"] = (
            subset["sample_rank"].astype(int)
        )

        for _, group in subset.groupby("label"):

            if sorted(group["sample_rank"]) != list(
                range(1, shots + 1)
            ):
                raise ValueError("Invalid subset ranks.")

        selected = subset.merge(
            rows,
            on=["sample_id", "dataset", "label"],
            how="left",
            validate="one_to_one",
            indicator=True,
        )

        if not selected["_merge"].eq("both").all():
            raise ValueError(
                "Subset contains invalid or non-training samples."
            )

        if len(selected) != shots * len(mapping):
            raise ValueError("Incorrect subset size.")

        return (
            selected.sort_values(
                ["label", "sample_rank"]
            )
            .loc[:, list(MANIFEST_COLUMNS)]
            .reset_index(drop=True)
        )

    def build_dataset(
        self,
        dataset,
        split,
        raw_root,
        shots=None,
        sampling_seed=None,
        splits_root=None,
        image_size=IMAGE_SIZE,
        augment=True,
    ):

        records = self.select(
            dataset=dataset,
            split=split,
            shots=shots,
            sampling_seed=sampling_seed,
            splits_root=splits_root,
        )

        return SignLanguageDataset(
            records=records,
            class_to_idx=self.get_class_mapping(dataset),
            raw_root=raw_root,
            dataset=dataset,
            split=split,
            image_size=image_size,
            augment=augment,
        )


class SignLanguageDataset(Dataset):
    """Decode and transform selected images on demand."""

    def __init__(
        self,
        records,
        class_to_idx,
        raw_root,
        dataset,
        split,
        image_size=IMAGE_SIZE,
        augment=True,
    ):

        self.raw_root = Path(raw_root)

        self.dataset = dataset
        self.split = split

        self.class_to_idx = dict(class_to_idx)

        self.classes = tuple(
            sorted(
                self.class_to_idx,
                key=self.class_to_idx.get,
            )
        )

        self.num_classes = len(self.classes)

        self.transform = build_transforms(
            split=split,
            image_size=image_size,
            augment=augment,
        )

        self.sample_ids = tuple(
            records["sample_id"]
        )

        self.relative_paths = tuple(
            records["relative_path"]
        )

        self.targets = tuple(
            self.class_to_idx[label]
            for label in records["label"]
        )

        for path in self.relative_paths:

            parsed = PurePosixPath(path)

            if (
                parsed.is_absolute()
                or ".." in parsed.parts
                or "\\" in path
                or len(parsed.parts) < 2
                or parsed.parts[0] != dataset
            ):
                raise ValueError(
                    f"Invalid relative image path: {path}"
                )

    def __len__(self):

        return len(self.sample_ids)

    def __getitem__(self, index):

        path = (
            self.raw_root
            / self.relative_paths[index]
        )

        try:

            with Image.open(path) as image:
                tensor = self.transform(image)

        except OSError as error:

            raise RuntimeError(
                f"Cannot decode sample "
                f"{self.sample_ids[index]}: {path}"
            ) from error

        return {
            "image": tensor,
            "target": self.targets[index],
            "sample_id": self.sample_ids[index],
            "dataset": self.dataset,
        }
