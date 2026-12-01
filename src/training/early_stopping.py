"""Validation-based early stopping and model selection."""

import math


class EarlyStopping:

    def __init__(self, patience=10):

        if type(patience) is not int or patience < 1:
            raise ValueError("Invalid patience.")

        self.patience = patience

        self.best_score = None
        self.best_epoch = None

        self.bad_epochs = 0
        self.last_epoch = 0
        self.should_stop = False

    def step(self, score, epoch):
        """Return True when a new best checkpoint is found."""

        if self.should_stop:
            raise RuntimeError("Training has already stopped.")

        if type(epoch) is not int or epoch != self.last_epoch + 1:
            raise ValueError("Epochs must be sequential.")

        score = float(score)

        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid validation macro-F1.")

        self.last_epoch = epoch

        improved = (
            self.best_score is None
            or score > self.best_score
        )

        if improved:

            self.best_score = score
            self.best_epoch = epoch
            self.bad_epochs = 0

        else:

            self.bad_epochs += 1

        self.should_stop = (
            self.bad_epochs >= self.patience
        )

        return improved

    def state_dict(self):

        return {
            "patience": self.patience,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "last_epoch": self.last_epoch,
            "should_stop": self.should_stop,
        }
