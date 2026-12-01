"""Streaming classification metrics for complete dataset partitions."""

import numpy as np
import torch


def as_integer_vector(values, name):
    """Convert integer class indices to a NumPy vector."""

    if isinstance(values, torch.Tensor):

        values = values.detach().cpu().numpy()

    values = np.asarray(values)

    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if values.dtype.kind not in ("i", "u"):
        raise ValueError(f"{name} must contain integers.")

    return values.astype(np.int64, copy=False)


def safe_divide(numerator, denominator):
    """Divide with a zero result for undefined ratios."""

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator != 0,
    )


class ClassificationMetrics:
    """Accumulate a fixed-size multiclass confusion matrix."""

    def __init__(self, num_classes):

        if type(num_classes) is not int or num_classes < 2:
            raise ValueError("Invalid number of classes.")

        self.num_classes = num_classes

        self.reset()

    def reset(self):
        """Clear all accumulated observations."""

        self.confusion_matrix = np.zeros(
            (self.num_classes, self.num_classes),
            dtype=np.int64,
        )

    def update(self, targets, predictions):
        """Accumulate a batch of true and predicted labels."""

        targets = as_integer_vector(
            targets,
            "Targets",
        )

        predictions = as_integer_vector(
            predictions,
            "Predictions",
        )

        if targets.shape != predictions.shape:
            raise ValueError(
                "Targets and predictions have different shapes."
            )

        if targets.size == 0:
            return

        for name, values in (
            ("Targets", targets),
            ("Predictions", predictions),
        ):

            if (
                np.any(values < 0)
                or np.any(values >= self.num_classes)
            ):
                raise ValueError(
                    f"{name} outside valid class range."
                )

        # Rows: true labels.
        # Columns: predicted labels.
        encoded = (
            targets * self.num_classes
            + predictions
        )

        counts = np.bincount(
            encoded,
            minlength=self.num_classes ** 2,
        )

        self.confusion_matrix += counts.reshape(
            self.num_classes,
            self.num_classes,
        )

    def compute(self):
        """Return JSON-compatible classification metrics."""

        matrix = self.confusion_matrix

        total = int(matrix.sum())

        if total == 0:
            raise ValueError(
                "Cannot compute metrics without observations."
            )

        true_positives = np.diag(matrix)

        support = matrix.sum(axis=1)

        predicted = matrix.sum(axis=0)

        precision = safe_divide(
            true_positives,
            predicted,
        )

        recall = safe_divide(
            true_positives,
            support,
        )

        f1 = safe_divide(
            2 * true_positives,
            support + predicted,
        )

        accuracy = (
            true_positives.sum() / total
        )

        return {
            "num_samples": total,
            "accuracy": float(accuracy),
            "macro_precision": float(precision.mean()),
            "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()),
            "per_class_precision": precision.tolist(),
            "per_class_recall": recall.tolist(),
            "per_class_f1": f1.tolist(),
            "per_class_support": support.tolist(),
            "confusion_matrix": matrix.tolist(),
        }
