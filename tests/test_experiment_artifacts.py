"""Tests for early stopping, checkpoints and experiment logging."""

import json

import pytest
import torch

from src.models.resnet import build_model

from src.utils.config import ExperimentConfig

from src.training.early_stopping import EarlyStopping

from src.training.checkpoints import (
    save_checkpoint,
    load_checkpoint,
)

from src.training.experiment_logging import (
    ExperimentLogger,
    atomic_write_json,
)


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():

    previous = torch.get_num_threads()

    torch.set_num_threads(1)

    yield

    torch.set_num_threads(previous)


def test_early_stopping():

    stopper = EarlyStopping(patience=2)

    assert stopper.step(0.4, 1)
    assert stopper.step(0.6, 2)

    assert not stopper.step(0.5, 3)
    assert not stopper.should_stop

    assert not stopper.step(0.55, 4)
    assert stopper.should_stop

    assert stopper.best_epoch == 2
    assert stopper.best_score == 0.6


def test_improvement_resets_patience():

    stopper = EarlyStopping(patience=3)

    stopper.step(0.4, 1)
    stopper.step(0.3, 2)

    assert stopper.bad_epochs == 1

    assert stopper.step(0.5, 3)

    assert stopper.bad_epochs == 0
    assert stopper.best_epoch == 3


def test_tie_preserves_earlier_checkpoint():

    stopper = EarlyStopping(patience=2)

    assert stopper.step(0.7, 1)

    assert not stopper.step(0.7, 2)

    assert stopper.best_epoch == 1


@pytest.mark.parametrize(
    "score",
    [float("nan"), float("inf"), -0.1, 1.1],
)
def test_invalid_scores(score):

    stopper = EarlyStopping()

    with pytest.raises(ValueError):

        stopper.step(score, 1)


def test_invalid_patience():

    with pytest.raises(ValueError):

        ExperimentConfig(
            dataset="asl",
            patience=0,
        )


def test_checkpoint_roundtrip(tmp_path):

    model = build_model(24)

    model.freeze_encoder()
    model.eval()

    config = ExperimentConfig(
        dataset="asl",
        initialization="scratch",
    )

    mapping = {
        str(index): index
        for index in range(24)
    }

    images = torch.randn(2, 3, 128, 128)

    with torch.inference_mode():

        expected = model(images)

    path = tmp_path / "best_model.pt"

    save_checkpoint(
        path=path,
        model=model,
        config=config,
        class_to_idx=mapping,
        epoch=3,
        validation_macro_f1=0.65,
    )

    restored, payload = load_checkpoint(path)

    with torch.inference_mode():

        actual = restored(images)

    assert torch.equal(expected, actual)

    assert restored.num_classes == 24
    assert restored.encoder_frozen

    assert not restored.training

    assert payload["epoch"] == 3

    assert payload["validation_macro_f1"] == 0.65

    assert payload["class_to_idx"] == mapping

    assert payload["config"] == config.to_dict()

    for name, tensor in model.state_dict().items():

        assert torch.equal(
            tensor,
            restored.state_dict()[name],
        )


def test_unique_run_directories(tmp_path):

    config = ExperimentConfig(dataset="asl")

    first = ExperimentLogger(
        tmp_path, config, {}
    )

    second = ExperimentLogger(
        tmp_path, config, {}
    )

    assert first.run_dir != second.run_dir

    assert first.run_dir.is_dir()
    assert second.run_dir.is_dir()


def test_experiment_logging(tmp_path):

    config = ExperimentConfig(dataset="asl")

    logger = ExperimentLogger(
        tmp_path,
        config,
        {"device": "cpu"},
    )

    logger.log_epoch(
        epoch=1,
        train_result={"loss": 1.0, "macro_f1": 0.4},
        validation_result={"loss": 0.9, "macro_f1": 0.5},
        learning_rates={"classifier": 0.001},
        improved=True,
    )

    logger.log_epoch(
        epoch=2,
        train_result={"loss": 0.7, "macro_f1": 0.6},
        validation_result={"loss": 0.8, "macro_f1": 0.55},
        learning_rates={"classifier": 0.0005},
        improved=True,
    )

    logger.finalize({
        "best_epoch": 2,
        "best_macro_f1": 0.55,
    })

    history = json.loads(
        (logger.run_dir / "history.json").read_text()
    )

    summary = json.loads(
        (logger.run_dir / "summary.json").read_text()
    )

    assert len(history) == 2

    assert history[1]["epoch"] == 2

    assert history[1]["validation"]["macro_f1"] == 0.55

    assert summary["best_epoch"] == 2


def test_atomic_json_preserves_previous_file(tmp_path):

    path = tmp_path / "history.json"

    atomic_write_json(path, {"valid": True})

    with pytest.raises(ValueError):

        atomic_write_json(
            path,
            {"invalid": float("nan")},
        )

    assert json.loads(path.read_text()) == {
        "valid": True
    }

    assert not list(tmp_path.glob("*.tmp"))
