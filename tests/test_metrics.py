"""Tests for streaming multiclass classification metrics."""

import numpy as np
import pytest
import torch

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.training.metrics import ClassificationMetrics


def test_known_confusion_matrix():

    metrics = ClassificationMetrics(3)

    targets = [0, 0, 1, 1, 2]

    predictions = [0, 1, 1, 1, 0]

    metrics.update(targets, predictions)

    result = metrics.compute()

    assert result["num_samples"] == 5

    assert result["confusion_matrix"] == [
        [1, 1, 0],
        [0, 2, 0],
        [1, 0, 0],
    ]

    assert result["accuracy"] == pytest.approx(0.6)

    assert result["macro_f1"] == pytest.approx(
        (0.5 + 0.8 + 0.0) / 3
    )

    assert result["per_class_support"] == [2, 2, 1]


def test_sklearn_agreement():

    rng = np.random.default_rng(42)

    targets = rng.integers(0, 24, size=1000)

    predictions = rng.integers(0, 24, size=1000)

    metrics = ClassificationMetrics(24)

    metrics.update(targets, predictions)

    result = metrics.compute()

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            targets,
            predictions,
            labels=list(range(24)),
            average=None,
            zero_division=0,
        )
    )

    assert result["accuracy"] == pytest.approx(
        accuracy_score(targets, predictions)
    )

    assert result["macro_precision"] == pytest.approx(
        precision.mean()
    )

    assert result["macro_recall"] == pytest.approx(
        recall.mean()
    )

    assert result["macro_f1"] == pytest.approx(
        f1.mean()
    )

    np.testing.assert_allclose(
        result["per_class_f1"],
        f1,
    )

    np.testing.assert_array_equal(
        result["per_class_support"],
        support,
    )

    np.testing.assert_array_equal(
        result["confusion_matrix"],
        confusion_matrix(
            targets,
            predictions,
            labels=list(range(24)),
        ),
    )


def test_missing_classes():

    metrics = ClassificationMetrics(3)

    metrics.update(
        [0, 0, 0],
        [0, 0, 0],
    )

    result = metrics.compute()

    assert result["accuracy"] == 1.0

    assert result["macro_f1"] == pytest.approx(
        1 / 3
    )

    assert result["per_class_f1"] == [
        1.0, 0.0, 0.0
    ]


def test_batch_accumulation():

    targets = torch.tensor(
        [0, 1, 2, 0, 1, 2, 1]
    )

    predictions = torch.tensor(
        [0, 1, 1, 2, 1, 2, 0]
    )

    full = ClassificationMetrics(3)

    full.update(targets, predictions)

    streamed = ClassificationMetrics(3)

    streamed.update(
        targets[:3],
        predictions[:3],
    )

    streamed.update(
        targets[3:6],
        predictions[3:6],
    )

    streamed.update(
        targets[6:],
        predictions[6:],
    )

    assert full.compute() == streamed.compute()


def test_empty_accumulator():

    metrics = ClassificationMetrics(3)

    with pytest.raises(
        ValueError,
        match="without observations",
    ):

        metrics.compute()


@pytest.mark.parametrize(
    "targets,predictions",
    [
        ([0, 1], [0]),
        ([0, 3], [0, 1]),
        ([0, 1], [-1, 1]),
        ([0.0, 1.0], [0, 1]),
    ],
)
def test_invalid_class_indices(
    targets,
    predictions,
):

    metrics = ClassificationMetrics(3)

    with pytest.raises(ValueError):

        metrics.update(targets, predictions)


def test_invalid_num_classes():

    with pytest.raises(
        ValueError,
        match="Invalid number of classes",
    ):

        ClassificationMetrics(0)


def test_reset():

    metrics = ClassificationMetrics(3)

    metrics.update(
        [0, 1, 2],
        [0, 1, 2],
    )

    assert metrics.compute()["accuracy"] == 1.0

    metrics.reset()

    assert metrics.confusion_matrix.sum() == 0

    metrics.update(
        [0, 1, 2],
        [1, 2, 0],
    )

    assert metrics.compute()["accuracy"] == 0.0
