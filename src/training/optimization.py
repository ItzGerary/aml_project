"""Shared optimizer and learning-rate scheduling policies."""

import torch


def build_optimizer(model, config):
    """Construct AdamW with named trainable parameter groups."""

    encoder_parameters = [
        parameter
        for parameter in model.encoder.parameters()
        if parameter.requires_grad
    ]

    classifier_parameters = [
        parameter
        for parameter in model.classifier.parameters()
        if parameter.requires_grad
    ]

    if config.initialization == "scratch":
        encoder_lr = config.scratch_lr
        classifier_lr = config.scratch_lr

    elif config.initialization == "imagenet":
        encoder_lr = config.encoder_lr
        classifier_lr = config.head_lr

    else:
        raise ValueError("Unsupported initialization.")

    groups = []

    if encoder_parameters:

        groups.append({
            "name": "encoder",
            "params": encoder_parameters,
            "lr": encoder_lr,
        })

    if classifier_parameters:

        groups.append({
            "name": "classifier",
            "params": classifier_parameters,
            "lr": classifier_lr,
        })

    if not groups:
        raise ValueError("No trainable parameters.")

    # Ensure that all trainable parameters belong to
    # exactly one optimizer group.
    expected = {
        id(parameter)
        for parameter in model.parameters()
        if parameter.requires_grad
    }

    actual = [
        id(parameter)
        for group in groups
        for parameter in group["params"]
    ]

    if (
        len(actual) != len(set(actual))
        or set(actual) != expected
    ):
        raise ValueError(
            "Incorrect optimizer parameter coverage."
        )

    return torch.optim.AdamW(
        groups,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=config.weight_decay,
    )


def build_scheduler(optimizer, config):
    """Construct an epoch-level cosine annealing schedule."""

    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.epochs,
        eta_min=0.0,
    )


def get_learning_rates(optimizer):
    """Return current learning rates by parameter group."""

    return {
        group["name"]: float(group["lr"])
        for group in optimizer.param_groups
    }
