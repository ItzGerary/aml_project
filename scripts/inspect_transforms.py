"""Inspect shared preprocessing on real training images."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch

from PIL import Image

from src.datasets.transforms import (
    build_transforms,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "data/processed/manifests/"
    "partitioned_manifest.csv"
)

RAW_ROOT = ROOT / "data/raw"

OUTPUT = (
    ROOT / "outputs/figures/"
    "transform_comparison.png"
)


def denormalize(tensor):

    mean = torch.tensor(
        IMAGENET_MEAN
    ).view(3, 1, 1)

    std = torch.tensor(
        IMAGENET_STD
    ).view(3, 1, 1)

    return (
        (tensor * std + mean)
        .clamp(0, 1)
        .permute(1, 2, 0)
        .numpy()
    )


def main():

    columns = [
        "dataset",
        "sample_id",
        "relative_path",
        "label",
        "split",
        "width",
        "height",
    ]

    df = pd.read_csv(
        SOURCE,
        usecols=columns,
        dtype=str,
        keep_default_na=False,
    )

    train = df.loc[
        df["split"].eq("train")
    ].copy()

    train["width"] = train["width"].astype(int)
    train["height"] = train["height"].astype(int)

    dimensions = train[["width", "height"]]

    train["elongation"] = (
        dimensions.max(axis=1)
        / dimensions.min(axis=1)
    )

    deterministic = build_transforms("validation")

    augmented = build_transforms("train")

    torch.manual_seed(42)

    fig, axes = plt.subplots(
        4,
        6,
        figsize=(18, 12),
    )

    print("=" * 65)
    print("REAL IMAGE TRANSFORMATION PILOT")
    print("=" * 65)

    total = 0

    for row_index, dataset in enumerate(
        ("lsm", "arsl", "asl", "lse")
    ):

        candidates = train.loc[
            train["dataset"].eq(dataset)
        ]

        random_row = candidates.sample(
            n=1,
            random_state=42,
        ).iloc[0]

        extreme_row = (
            candidates.loc[
                candidates["sample_id"].ne(
                    random_row["sample_id"]
                )
            ]
            .sort_values(
                ["elongation", "sample_id"],
                ascending=[False, True],
            )
            .iloc[0]
        )

        for example_index, record in enumerate(
            (random_row, extreme_row)
        ):

            path = RAW_ROOT / record["relative_path"]

            with Image.open(path) as source:

                original_mode = source.mode

                original_size = source.size

                image = source.convert("RGB")

            evaluation_tensor = deterministic(image)
            training_tensor = augmented(image)

            for tensor in (
                evaluation_tensor,
                training_tensor,
            ):

                assert tensor.shape == (3, 128, 128)
                assert tensor.dtype == torch.float32
                assert torch.isfinite(tensor).all()

            assert torch.equal(
                evaluation_tensor,
                deterministic(image),
            )

            start = example_index * 3

            panels = [
                image,
                denormalize(evaluation_tensor),
                denormalize(training_tensor),
            ]

            titles = [
                f"{dataset.upper()} / {record['label']}\n"
                f"Original {original_size[0]}x"
                f"{original_size[1]}",
                "Preprocessed\n128x128",
                "Augmented\n128x128",
            ]

            for offset, (panel, title) in enumerate(
                zip(panels, titles)
            ):

                ax = axes[row_index, start + offset]

                ax.imshow(panel)
                ax.set_title(title, fontsize=10)
                ax.axis("off")

            print(
                f"{dataset.upper():5s} | "
                f"label={record['label']:6s} | "
                f"mode={original_mode:3s} | "
                f"original={str(original_size):18s} | "
                f"tensor={tuple(evaluation_tensor.shape)}"
            )

            total += 1

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.suptitle(
        "Shared preprocessing across sign-language datasets",
        fontsize=16,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    fig.savefig(
        OUTPUT,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\nImages inspected:", total)
    print("Tensor shape validation: PASSED")
    print("Tensor dtype validation: PASSED")
    print("Finite value validation: PASSED")
    print("Deterministic preprocessing: PASSED")
    print("Figure:", OUTPUT)
    print("\nReal image transformation pilot: PASSED")


if __name__ == "__main__":
    main()
