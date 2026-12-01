"""Generate learning curves from an experimental run."""

import argparse
import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    run = args.run_dir

    history = json.loads(
        (run / "history.json").read_text()
    )

    summary = json.loads(
        (run / "summary.json").read_text()
    )

    epochs = [
        row["epoch"] for row in history
    ]

    best_epoch = summary["best_epoch"]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 4.5),
    )

    for ax, metric, title in zip(
        axes,
        ("loss", "accuracy", "macro_f1"),
        ("Cross-entropy loss", "Accuracy", "Macro-F1"),
    ):

        for split, color, label in (
            ("train", "#2563eb", "Training"),
            ("validation", "#0d9488", "Validation"),
        ):

            values = [
                row[split][metric]
                for row in history
            ]

            ax.plot(
                epochs,
                values,
                marker="o",
                color=color,
                label=label,
            )

        ax.axvline(
            best_epoch,
            color="gray",
            linestyle="--",
            label="Best checkpoint",
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_xticks(epochs)

        if metric != "loss":

            ax.set_ylim(0, 1.02)

        ax.grid(alpha=0.2)
        ax.legend()

    fig.suptitle(
        summary["experiment_name"]
    )

    fig.tight_layout()

    output = run / "learning_curves.png"

    fig.savefig(
        output,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Learning curves saved:", output)


if __name__ == "__main__":
    main()
