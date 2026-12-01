"""Local experiment artifacts and atomic JSON logging."""

import json
import os
import tempfile

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def atomic_write_json(path, data):

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as file:

            temporary_path = Path(file.name)

            json.dump(
                data,
                file,
                indent=2,
                allow_nan=False,
                ensure_ascii=False,
            )

            file.write("\n")

        os.replace(temporary_path, path)

    finally:

        if temporary_path is not None:

            temporary_path.unlink(missing_ok=True)


class ExperimentLogger:

    def __init__(self, output_root, config, metadata):

        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ"
        )

        unique_id = uuid4().hex[:12]

        self.run_id = (
            f"{config.experiment_name}_"
            f"{timestamp}_{unique_id}"
        )

        self.run_dir = Path(output_root) / self.run_id

        self.run_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        self.history = []

        atomic_write_json(
            self.run_dir / "config.json",
            config.to_dict(),
        )

        atomic_write_json(
            self.run_dir / "metadata.json",
            {
                **metadata,
                "run_id": self.run_id,
                "created_at_utc": datetime.now(
                    timezone.utc
                ).isoformat(),
            },
        )

        atomic_write_json(
            self.run_dir / "history.json",
            self.history,
        )

    @property
    def best_checkpoint_path(self):

        return self.run_dir / "best_model.pt"

    def log_epoch(
        self,
        epoch,
        train_result,
        validation_result,
        learning_rates,
        improved,
    ):

        if type(epoch) is not int or epoch != len(self.history) + 1:
            raise ValueError("Epochs must be sequential.")

        record = {
            "epoch": epoch,
            "learning_rates": dict(learning_rates),
            "train": train_result,
            "validation": validation_result,
            "new_best": bool(improved),
        }

        updated_history = self.history + [record]

        atomic_write_json(
            self.run_dir / "history.json",
            updated_history,
        )

        self.history = updated_history

    def finalize(self, summary):

        atomic_write_json(
            self.run_dir / "summary.json",
            summary,
        )
