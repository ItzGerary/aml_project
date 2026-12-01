"""Tests for complete training orchestration."""

from types import SimpleNamespace

import pytest

from scripts import train

from src.utils.config import ExperimentConfig

from src.training.experiment_logging import ExperimentLogger


class FakeDataset:

    def __init__(self, split):

        self.split = split

    def __len__(self):

        return 10


class FakeLoader:

    def __init__(self, split):

        self.dataset = FakeDataset(split)

    def __len__(self):

        return 2


def fake_result(score):

    return {
        "loss": 1.0,
        "accuracy": score,
        "macro_f1": score,
        "num_samples": 10,
        "num_batches": 2,
    }


def test_fit_selects_best_epoch(monkeypatch, tmp_path):

    config = ExperimentConfig(
        dataset="asl",
        epochs=5,
        patience=2,
    )

    logger = ExperimentLogger(
        tmp_path, config, {}
    )

    scores = iter([0.3, 0.6, 0.5, 0.4, 0.7])

    saved_epochs = []
    scheduler_steps = []

    monkeypatch.setattr(
        train,
        "train_one_epoch",
        lambda *args: fake_result(0.8),
    )

    monkeypatch.setattr(
        train,
        "evaluate",
        lambda *args: fake_result(next(scores)),
    )

    monkeypatch.setattr(
        train,
        "save_checkpoint",
        lambda **kwargs: saved_epochs.append(
            kwargs["epoch"]
        ),
    )

    optimizer = SimpleNamespace(
        param_groups=[
            {"name": "classifier", "lr": 0.001}
        ]
    )

    scheduler = SimpleNamespace(
        step=lambda: scheduler_steps.append(1)
    )

    stopper = train.fit(
        model=None,
        train_loader=FakeLoader("train"),
        validation_loader=FakeLoader("validation"),
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        mapping={"a": 0, "b": 1},
        logger=logger,
        device="cpu",
    )

    assert stopper.best_epoch == 2

    assert stopper.best_score == 0.6

    assert stopper.should_stop

    assert saved_epochs == [1, 2]

    assert len(logger.history) == 4

    assert len(scheduler_steps) == 4


def test_test_partition_rejected():

    with pytest.raises(
        ValueError,
        match="Invalid validation partition",
    ):

        train.fit(
            model=None,
            train_loader=FakeLoader("train"),
            validation_loader=FakeLoader("test"),
            optimizer=None,
            scheduler=None,
            config=None,
            mapping=None,
            logger=None,
            device="cpu",
        )


def test_incomplete_epoch_rejected():

    result = fake_result(0.5)

    result["num_samples"] = 9

    with pytest.raises(
        RuntimeError,
        match="Incomplete epoch coverage",
    ):

        train.validate_epoch_coverage(
            result,
            FakeLoader("train"),
        )


def test_frozen_fingerprint_verification(tmp_path):

    relative = "manifest.csv"

    artifact = tmp_path / relative

    artifact.write_text("original\n")

    digest = train.fingerprint(artifact)

    reference = tmp_path / train.CHECKSUMS

    reference.parent.mkdir(parents=True)

    reference.write_text(
        f"{digest}  {relative}\n"
    )

    assert train.verify_frozen_file(
        tmp_path,
        relative,
    ) == digest

    artifact.write_text("modified\n")

    with pytest.raises(
        ValueError,
        match="fingerprint mismatch",
    ):

        train.verify_frozen_file(
            tmp_path,
            relative,
        )
