"""Shared supervised training and evaluation engine."""

from time import perf_counter

import torch

from torch.nn import functional as F

from src.training.metrics import ClassificationMetrics


def run_epoch(
    model,
    loader,
    device,
    optimizer=None,
):
    """Run one complete supervised training or evaluation epoch."""

    training = optimizer is not None

    device = torch.device(device)

    if training:

        split = getattr(loader.dataset, "split", None)

        if split is not None and split != "train":
            raise ValueError(
                "Optimization is restricted to training data."
            )

    model.train(training)

    metrics = ClassificationMetrics(
        model.num_classes
    )

    total_loss = 0.0
    total_samples = 0
    total_batches = 0

    start = perf_counter()

    context = (
        torch.enable_grad
        if training
        else torch.inference_mode
    )

    with context():

        for batch in loader:

            images = batch["image"]
            targets = batch["target"]

            if targets.dtype != torch.int64:
                raise ValueError(
                    "Targets must have dtype torch.int64."
                )

            if (
                targets.ndim != 1
                or images.shape[0] != targets.shape[0]
                or targets.numel() == 0
            ):
                raise ValueError("Invalid batch dimensions.")

            if (
                targets.min().item() < 0
                or targets.max().item() >= model.num_classes
            ):
                raise ValueError(
                    "Targets outside valid class range."
                )

            images = images.to(
                device,
                non_blocking=True,
            )

            targets = targets.to(
                device,
                non_blocking=True,
            )

            if training:

                optimizer.zero_grad(
                    set_to_none=True
                )

            logits = model(images)

            expected_shape = (
                targets.shape[0],
                model.num_classes,
            )

            if tuple(logits.shape) != expected_shape:
                raise ValueError(
                    f"Unexpected logits shape: "
                    f"{tuple(logits.shape)}"
                )

            if not torch.isfinite(logits).all().item():
                raise FloatingPointError(
                    "Non-finite model logits."
                )

            loss = F.cross_entropy(
                logits,
                targets,
                reduction="mean",
            )

            if not torch.isfinite(loss).item():
                raise FloatingPointError(
                    "Non-finite classification loss."
                )

            if training:

                loss.backward()

                optimizer.step()

            batch_size = targets.shape[0]

            total_loss += (
                loss.detach().item() * batch_size
            )

            total_samples += batch_size
            total_batches += 1

            predictions = logits.detach().argmax(
                dim=1
            )

            metrics.update(
                targets,
                predictions,
            )

    if total_samples == 0:
        raise ValueError(
            "Cannot run an epoch without observations."
        )

    result = metrics.compute()

    assert result["num_samples"] == total_samples

    result["loss"] = (
        total_loss / total_samples
    )

    result["num_batches"] = total_batches

    result["elapsed_seconds"] = (
        perf_counter() - start
    )

    return result


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
):
    """Optimize model parameters for one epoch."""

    if optimizer is None:
        raise ValueError(
            "Training requires an optimizer."
        )

    return run_epoch(
        model=model,
        loader=loader,
        device=device,
        optimizer=optimizer,
    )


def evaluate(
    model,
    loader,
    device,
):
    """Evaluate a model without updating its parameters."""

    return run_epoch(
        model=model,
        loader=loader,
        device=device,
        optimizer=None,
    )
