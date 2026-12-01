"""Configuration-driven supervised training experiments."""

import argparse
import math
import os
import platform
import subprocess

from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import torch
import torchvision

from src.utils.config import load_config
from src.utils.reproducibility import seed_everything

from src.datasets.sign_language import ManifestIndex
from src.datasets.loaders import build_dataloader

from src.models.resnet import build_model, count_parameters

from src.training.engine import train_one_epoch, evaluate

from src.training.optimization import (
    build_optimizer,
    build_scheduler,
    get_learning_rates,
)

from src.training.early_stopping import EarlyStopping

from src.training.checkpoints import (
    save_checkpoint,
    load_checkpoint,
)

from src.training.experiment_logging import ExperimentLogger


ROOT = Path(__file__).resolve().parents[1]

MANIFEST = "data/processed/manifests/partitioned_manifest.csv"

CHECKSUMS = "docs/datasets/low_resource.sha256"


def fingerprint(path):

    with Path(path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def verify_frozen_file(root, relative_path):

    root = Path(root)

    references = {}

    for line in (root / CHECKSUMS).read_text().splitlines():

        digest, filename = line.split(maxsplit=1)

        references[filename] = digest

    if relative_path not in references:
        raise ValueError(
            f"Missing checksum reference: {relative_path}"
        )

    actual = fingerprint(root / relative_path)

    if actual != references[relative_path]:
        raise ValueError(
            f"Frozen artifact fingerprint mismatch: "
            f"{relative_path}"
        )

    return actual


def git_metadata():

    def git(*args):

        return subprocess.check_output(
            ["git", *args],
            cwd=ROOT,
            text=True,
        ).strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
    }


def validate_epoch_coverage(result, loader):

    if result["num_samples"] != len(loader.dataset):
        raise RuntimeError("Incomplete epoch coverage.")

    if result["num_batches"] != len(loader):
        raise RuntimeError("Incorrect epoch batch count.")


def fit(
    model,
    train_loader,
    validation_loader,
    optimizer,
    scheduler,
    config,
    mapping,
    logger,
    device,
):

    if train_loader.dataset.split != "train":
        raise ValueError("Invalid training partition.")

    if validation_loader.dataset.split != "validation":
        raise ValueError("Invalid validation partition.")

    stopper = EarlyStopping(
        patience=config.patience
    )

    for epoch in range(1, config.epochs + 1):

        rates = get_learning_rates(optimizer)

        train_result = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
        )

        validation_result = evaluate(
            model,
            validation_loader,
            device,
        )

        validate_epoch_coverage(
            train_result, train_loader
        )

        validate_epoch_coverage(
            validation_result, validation_loader
        )

        improved = stopper.step(
            validation_result["macro_f1"],
            epoch,
        )

        if improved:

            save_checkpoint(
                path=logger.best_checkpoint_path,
                model=model,
                config=config,
                class_to_idx=mapping,
                epoch=epoch,
                validation_macro_f1=(
                    validation_result["macro_f1"]
                ),
            )

        logger.log_epoch(
            epoch=epoch,
            train_result=train_result,
            validation_result=validation_result,
            learning_rates=rates,
            improved=improved,
        )

        scheduler.step()

        print(
            f"Epoch {epoch:3d}/{config.epochs} | "
            f"train_loss={train_result['loss']:.4f} | "
            f"train_acc={train_result['accuracy']:.4f} | "
            f"train_f1={train_result['macro_f1']:.4f} | "
            f"val_loss={validation_result['loss']:.4f} | "
            f"val_acc={validation_result['accuracy']:.4f} | "
            f"val_f1={validation_result['macro_f1']:.4f}"
            + (" | NEW BEST" if improved else ""),
            flush=True,
        )

        if stopper.should_stop:

            print("Early stopping triggered.")

            break

    return stopper


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    start = perf_counter()

    config = load_config(args.config)

    settings = seed_everything(
        seed=config.seed,
        deterministic=config.deterministic,
    )

    torch.set_num_threads(1)

    device = torch.device(config.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    fingerprints = {
        MANIFEST: verify_frozen_file(ROOT, MANIFEST)
    }

    if config.shots is not None:

        subset_path = (
            f"data/splits/low_resource_{config.dataset}_"
            f"{config.shots}shot_seed"
            f"{config.sampling_seed}.csv"
        )

        fingerprints[subset_path] = verify_frozen_file(
            ROOT,
            subset_path,
        )

    index = ManifestIndex(ROOT / MANIFEST)

    mapping = index.get_class_mapping(
        config.dataset
    )

    train_dataset = index.build_dataset(
        dataset=config.dataset,
        split="train",
        raw_root=ROOT / "data/raw",
        shots=config.shots,
        sampling_seed=config.sampling_seed,
        splits_root=ROOT / "data/splits",
        image_size=config.image_size,
        augment=config.augment,
    )

    validation_dataset = index.build_dataset(
        dataset=config.dataset,
        split="validation",
        raw_root=ROOT / "data/raw",
        image_size=config.image_size,
        augment=False,
    )

    assert train_dataset.class_to_idx == mapping
    assert validation_dataset.class_to_idx == mapping

    loader_options = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "seed": config.seed,
        "pin_memory": (
            config.pin_memory
            and device.type == "cuda"
        ),
    }

    train_loader = build_dataloader(
        train_dataset,
        **loader_options,
        shuffle=True,
    )

    validation_loader = build_dataloader(
        validation_dataset,
        **loader_options,
        shuffle=False,
    )

    model = build_model(
        num_classes=len(mapping),
        initialization=config.initialization,
    ).to(device)

    optimizer = build_optimizer(model, config)

    scheduler = build_scheduler(
        optimizer,
        config,
    )

    pretrained_weights = None

    if config.initialization == "imagenet":

        weights_path = (
            Path(torch.hub.get_dir())
            / "checkpoints"
            / "resnet18-f37072fd.pth"
        )

        pretrained_weights = {
            "filename": weights_path.name,
            "sha256": fingerprint(weights_path),
        }

    metadata = {
        "architecture": "resnet18",
        "feature_dim": model.feature_dim,
        "class_to_idx": mapping,
        "parameter_counts": count_parameters(model),
        "training_images": len(train_dataset),
        "validation_images": len(validation_dataset),
        "training_batches": len(train_loader),
        "validation_batches": len(validation_loader),
        "dataset_fingerprints": fingerprints,
        "pretrained_weights": pretrained_weights,
        "reproducibility": settings,
        "python_hash_seed": os.environ.get(
            "PYTHONHASHSEED"
        ),
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "cuda": torch.version.cuda,
            "device": str(device),
            "gpu": (
                torch.cuda.get_device_name(0)
                if device.type == "cuda"
                else None
            ),
        },
        "git": git_metadata(),
    }

    logger = ExperimentLogger(
        output_root=ROOT / "outputs/runs",
        config=config,
        metadata=metadata,
    )

    print("=" * 75)
    print("SUPERVISED TRAINING EXPERIMENT")
    print("=" * 75)

    print("Experiment:", config.experiment_name)
    print("Run directory:", logger.run_dir)
    print("Device:", device)
    print("Classes:", len(mapping))
    print("Training images:", len(train_dataset))
    print("Validation images:", len(validation_dataset))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(validation_loader))
    print("Maximum epochs:", config.epochs)
    print("Parameters:", count_parameters(model))
    print("Git:", metadata["git"])

    print("\nTRAINING")

    stopper = fit(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        mapping=mapping,
        logger=logger,
        device=device,
    )

    # Restore the selected model, not the final epoch.
    best_model, payload = load_checkpoint(
        logger.best_checkpoint_path,
        device=device,
    )

    assert payload["epoch"] == stopper.best_epoch
    assert payload["class_to_idx"] == mapping
    assert payload["config"] == config.to_dict()

    best_record = logger.history[
        stopper.best_epoch - 1
    ]

    recorded_validation = best_record["validation"]

    restored_validation = evaluate(
        best_model,
        validation_loader,
        device,
    )

    validate_epoch_coverage(
        restored_validation,
        validation_loader,
    )

    assert (
        restored_validation["confusion_matrix"]
        == recorded_validation["confusion_matrix"]
    )

    assert math.isclose(
        restored_validation["loss"],
        recorded_validation["loss"],
        rel_tol=1e-6,
        abs_tol=1e-6,
    )

    assert (
        restored_validation["macro_f1"]
        == stopper.best_score
        == payload["validation_macro_f1"]
    )

    summary = {
        "status": "completed",
        "experiment_name": config.experiment_name,
        "epochs_completed": len(logger.history),
        "best_epoch": stopper.best_epoch,
        "best_macro_f1": stopper.best_score,
        "best_validation": restored_validation,
        "stop_reason": (
            "early_stopping"
            if stopper.should_stop
            else "maximum_epochs"
        ),
        "optimizer_updates": sum(
            row["train"]["num_batches"]
            for row in logger.history
        ),
        "checkpoint_sha256": fingerprint(
            logger.best_checkpoint_path
        ),
        "checkpoint_restoration_verified": True,
        "test_evaluated": False,
        "elapsed_seconds": perf_counter() - start,
    }

    logger.finalize(summary)

    print("\n" + "=" * 75)
    print("EXPERIMENT SUMMARY")
    print("=" * 75)

    print("Epochs completed:", summary["epochs_completed"])
    print("Optimizer updates:", summary["optimizer_updates"])
    print("Best epoch:", summary["best_epoch"])
    print("Stop reason:", summary["stop_reason"])

    print(
        "Best validation loss:",
        round(restored_validation["loss"], 6),
    )

    print(
        "Best validation accuracy:",
        round(restored_validation["accuracy"], 6),
    )

    print(
        "Best validation macro-F1:",
        round(restored_validation["macro_f1"], 6),
    )

    print("Checkpoint restoration: PASSED")
    print("Validation metric reproduction: PASSED")
    print("Test partition evaluated: NO")

    print(
        "Elapsed seconds:",
        round(summary["elapsed_seconds"], 3),
    )

    print("Run directory:", logger.run_dir)

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
