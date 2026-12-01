"""Atomic model checkpoint saving and restoration."""

import math
import os
import tempfile

from pathlib import Path

import torch

from src.models.resnet import build_model


CHECKPOINT_VERSION = 1


def save_checkpoint(
    path,
    model,
    config,
    class_to_idx,
    epoch,
    validation_macro_f1,
):

    path = Path(path)

    if type(epoch) is not int or epoch < 1:
        raise ValueError("Invalid checkpoint epoch.")

    score = float(validation_macro_f1)

    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid checkpoint score.")

    if sorted(class_to_idx.values()) != list(
        range(model.num_classes)
    ):
        raise ValueError("Invalid checkpoint class mapping.")

    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "architecture": "resnet18",
        "num_classes": model.num_classes,
        "feature_dim": model.feature_dim,
        "epoch": epoch,
        "validation_macro_f1": score,
        "config": config.to_dict(),
        "class_to_idx": dict(class_to_idx),
        "encoder_frozen": model.encoder_frozen,
        "model_state_dict": {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        },
    }

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as file:

            temporary_path = Path(file.name)

            torch.save(payload, file)

        os.replace(temporary_path, path)

    finally:

        if temporary_path is not None:

            temporary_path.unlink(missing_ok=True)

    return path


def load_checkpoint(path, device="cpu"):
    """Restore a saved model without downloading pretrained weights."""

    payload = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if payload["checkpoint_version"] != CHECKPOINT_VERSION:
        raise ValueError("Unsupported checkpoint version.")

    if payload["architecture"] != "resnet18":
        raise ValueError("Unsupported checkpoint architecture.")

    model = build_model(
        num_classes=payload["num_classes"],
        initialization="scratch",
    )

    if model.feature_dim != payload["feature_dim"]:
        raise ValueError("Checkpoint feature dimension mismatch.")

    if sorted(payload["class_to_idx"].values()) != list(
        range(model.num_classes)
    ):
        raise ValueError("Invalid checkpoint class mapping.")

    model.load_state_dict(
        payload["model_state_dict"],
        strict=True,
    )

    model.initialization = payload["config"]["initialization"]

    if payload["encoder_frozen"]:

        model.freeze_encoder()

    model = model.to(device)

    model.eval()

    return model, payload
