"""Validated experiment configuration."""

from dataclasses import dataclass, asdict
from pathlib import Path
import math

import yaml


VALID_DATASETS = ("lsm", "arsl", "asl", "lse")

VALID_INITIALIZATIONS = ("scratch", "imagenet")

VALID_SEEDS = (42, 123, 2026)

VALID_SHOTS = (5, 20)


@dataclass(frozen=True)
class ExperimentConfig:

    dataset: str

    initialization: str = "imagenet"

    seed: int = 42

    shots: int | None = None

    sampling_seed: int | None = None

    image_size: int = 128

    batch_size: int = 64

    num_workers: int = 8

    augment: bool = True

    deterministic: bool = True

    pin_memory: bool = True

    epochs: int = 5

    patience: int = 10

    scratch_lr: float = 1e-3

    encoder_lr: float = 1e-4

    head_lr: float = 1e-3

    weight_decay: float = 1e-4

    device: str = "cuda"

    def __post_init__(self):

        if self.dataset not in VALID_DATASETS:
            raise ValueError("Unknown dataset.")

        if self.initialization not in VALID_INITIALIZATIONS:
            raise ValueError("Unknown initialization.")

        if (
            type(self.seed) is not int
            or self.seed not in VALID_SEEDS
        ):
            raise ValueError("Unsupported experiment seed.")

        if self.shots is None:

            if self.sampling_seed is not None:
                raise ValueError(
                    "Sampling seed requires a shot budget."
                )

        else:

            if (
                type(self.shots) is not int
                or self.shots not in VALID_SHOTS
            ):
                raise ValueError("Unsupported shot budget.")

            if (
                type(self.sampling_seed) is not int
                or self.sampling_seed not in VALID_SEEDS
            ):
                raise ValueError("Unsupported sampling seed.")

        if (
            type(self.image_size) is not int
            or self.image_size != 128
        ):
            raise ValueError(
                "Primary experiments require 128-pixel inputs."
            )

        for name in ("batch_size", "epochs", "patience"):

            value = getattr(self, name)

            if type(value) is not int or value <= 0:
                raise ValueError(f"Invalid {name}.")

        if (
            type(self.num_workers) is not int
            or self.num_workers < 0
        ):
            raise ValueError("Invalid worker count.")

        for name in (
            "augment",
            "deterministic",
            "pin_memory",
        ):

            if type(getattr(self, name)) is not bool:
                raise ValueError(f"Invalid {name} setting.")

        for name in (
            "scratch_lr",
            "encoder_lr",
            "head_lr",
            "weight_decay",
        ):

            value = getattr(self, name)

            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
                or (name != "weight_decay" and value == 0)
            ):
                raise ValueError(f"Invalid {name}.")

        if self.device not in ("cpu", "cuda"):
            raise ValueError("Unsupported device.")

    @property
    def budget(self):

        if self.shots is None:
            return "full"

        return f"{self.shots}shot"

    @property
    def experiment_name(self):

        name = (
            f"{self.dataset}_"
            f"{self.initialization}_"
            f"{self.budget}_"
            f"seed{self.seed}"
        )

        if self.sampling_seed is not None:
            name += f"_sampling{self.sampling_seed}"

        return name

    def to_dict(self):

        return asdict(self)


def load_config(path):
    """Load and validate a YAML experiment configuration."""

    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        values = yaml.safe_load(file)

    if not isinstance(values, dict):
        raise ValueError(
            "Configuration must be a YAML mapping."
        )

    return ExperimentConfig(**values)
