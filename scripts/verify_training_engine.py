"""Verify one complete optimization epoch on real training data."""

import torch

from src.utils.config import load_config
from src.utils.reproducibility import seed_everything

from src.datasets.sign_language import ManifestIndex
from src.datasets.loaders import build_dataloader

from src.models.resnet import build_model

from src.training.engine import (
    train_one_epoch,
    evaluate,
)


def print_metrics(title, result):

    print(f"\n{title}")
    print("-" * 60)

    for name in (
        "loss",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    ):

        print(
            f"{name:18s}: "
            f"{result[name]:.6f}"
        )

    print("Images:", result["num_samples"])
    print("Batches:", result["num_batches"])

    print(
        "Elapsed seconds:",
        round(result["elapsed_seconds"], 3),
    )


def main():

    config = load_config(
        "configs/pilot_asl_20shot.yaml"
    )

    seed_everything(
        config.seed,
        deterministic=config.deterministic,
    )

    torch.set_num_threads(1)

    device = torch.device(config.device)

    index = ManifestIndex(
        "data/processed/manifests/"
        "partitioned_manifest.csv"
    )

    dataset_options = {
        "dataset": config.dataset,
        "split": "train",
        "raw_root": "data/raw",
        "shots": config.shots,
        "sampling_seed": config.sampling_seed,
        "splits_root": "data/splits",
        "image_size": config.image_size,
    }

    train_dataset = index.build_dataset(
        **dataset_options,
        augment=config.augment,
    )

    diagnostic_dataset = index.build_dataset(
        **dataset_options,
        augment=False,
    )

    assert (
        train_dataset.sample_ids
        == diagnostic_dataset.sample_ids
    )

    loader_options = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "seed": config.seed,
        "pin_memory": config.pin_memory,
    }

    train_loader = build_dataloader(
        train_dataset,
        **loader_options,
        shuffle=True,
    )

    diagnostic_loader = build_dataloader(
        diagnostic_dataset,
        **loader_options,
        shuffle=False,
    )

    model = build_model(
        num_classes=train_dataset.num_classes,
        initialization=config.initialization,
    ).to(device)

    # Temporary optimizer configuration for verification.
    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.encoder.parameters(),
                "lr": config.encoder_lr,
            },
            {
                "params": model.classifier.parameters(),
                "lr": config.head_lr,
            },
        ],
        weight_decay=config.weight_decay,
    )

    print("=" * 65)
    print("REAL-IMAGE TRAINING ENGINE VERIFICATION")
    print("=" * 65)

    print("Experiment:", config.experiment_name)
    print("Device:", device)
    print("Training images:", len(train_dataset))
    print("Classes:", train_dataset.num_classes)
    print("Batches per epoch:", len(train_loader))

    initial_weights = (
        model.classifier.weight.detach().clone()
    )

    initial_encoder = (
        model.encoder.conv1.weight.detach().clone()
    )

    before = evaluate(
        model,
        diagnostic_loader,
        device,
    )

    print_metrics(
        "BEFORE TRAINING",
        before,
    )

    training = train_one_epoch(
        model,
        train_loader,
        optimizer,
        device,
    )

    print_metrics(
        "TRAINING EPOCH",
        training,
    )

    after = evaluate(
        model,
        diagnostic_loader,
        device,
    )

    print_metrics(
        "AFTER TRAINING",
        after,
    )

    for result in (
        before,
        training,
        after,
    ):

        assert result["num_samples"] == 480

        assert result["num_batches"] == 15

        assert result["per_class_support"] == [
            20
        ] * 24

    assert not torch.equal(
        initial_weights,
        model.classifier.weight.detach(),
    )

    assert not torch.equal(
        initial_encoder,
        model.encoder.conv1.weight.detach(),
    )

    assert all(
        torch.isfinite(parameter).all().item()
        for parameter in model.parameters()
    )

    print("\nLEARNING DIAGNOSTICS")

    print(
        "Loss change:",
        round(after["loss"] - before["loss"], 6),
    )

    print(
        "Accuracy change (percentage points):",
        round(
            100 * (
                after["accuracy"]
                - before["accuracy"]
            ),
            4,
        ),
    )

    print(
        "Macro-F1 change (percentage points):",
        round(
            100 * (
                after["macro_f1"]
                - before["macro_f1"]
            ),
            4,
        ),
    )

    print("\nComplete epoch coverage: PASSED")
    print("Classifier parameter update: PASSED")
    print("Encoder parameter update: PASSED")
    print("Finite model parameters: PASSED")

    print("\nNo experimental checkpoints saved.")
    print("No validation or test images accessed.")

    print("\nTraining engine verification: PASSED")


if __name__ == "__main__":
    main()
