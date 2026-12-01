"""Benchmark real-image CPU loading throughput."""

import random
import shutil

from time import perf_counter

import torch

from torch.utils.data import Subset

from src.datasets.sign_language import ManifestIndex
from src.datasets.loaders import build_dataloader


BATCH_SIZE = 64
TIMED_BATCHES = 16
WORKER_COUNTS = (0, 2, 4, 8)
SEED = 42


def main():

    torch.set_num_threads(1)

    index = ManifestIndex(
        "data/processed/manifests/partitioned_manifest.csv"
    )

    sample_count = (
        (TIMED_BATCHES + 1) * BATCH_SIZE
    )

    batch_bytes = BATCH_SIZE * 3 * 128 * 128 * 4

    shared_memory = shutil.disk_usage("/dev/shm").free

    print("=" * 75)
    print("DATALOADER PERFORMANCE BENCHMARK")
    print("=" * 75)

    print("Batch size:", BATCH_SIZE)
    print("Warm-up batches: 1")
    print("Timed batches:", TIMED_BATCHES)
    print("Images per configuration:", sample_count)
    print("Augmentation: disabled")

    print(
        "Available shared memory:",
        round(shared_memory / 1024**2, 2),
        "MiB",
    )

    results = []

    for dataset in ("lsm", "arsl", "asl", "lse"):

        full = index.build_dataset(
            dataset=dataset,
            split="train",
            raw_root="data/raw",
            augment=False,
        )

        rng = random.Random(SEED)

        indices = rng.sample(
            range(len(full)),
            sample_count,
        )

        subset = Subset(full, indices)

        expected_ids = [
            full.sample_ids[i]
            for i in indices
        ]

        print(f"\n{dataset.upper()}")
        print("-" * 75)

        for workers in WORKER_COUNTS:

            # Conservative shared-memory safety check
            # for prefetched image batches.
            required = (
                2 * workers + 4
            ) * batch_bytes

            if (
                workers > 0
                and shared_memory < required
            ):

                print(
                    f"workers={workers} | "
                    "SKIPPED: insufficient shared memory"
                )

                continue

            loader = build_dataloader(
                subset,
                batch_size=BATCH_SIZE,
                num_workers=workers,
                seed=SEED,
                shuffle=False,
                pin_memory=False,
            )

            start = perf_counter()

            iterator = iter(loader)

            first = next(iterator)

            first_batch_time = (
                perf_counter() - start
            )

            loaded_ids = list(first["sample_id"])

            timed_count = 0

            start = perf_counter()

            for _ in range(TIMED_BATCHES):

                batch = next(iterator)

                assert batch["image"].shape == (
                    BATCH_SIZE, 3, 128, 128
                )

                timed_count += len(batch["target"])

                loaded_ids.extend(
                    batch["sample_id"]
                )

            elapsed = perf_counter() - start

            throughput = timed_count / elapsed

            assert loaded_ids == expected_ids

            assert len(loaded_ids) == sample_count

            print(
                f"workers={workers:2d} | "
                f"first_batch={first_batch_time:6.3f}s | "
                f"timed={elapsed:6.3f}s | "
                f"throughput={throughput:8.2f} images/s"
            )

            results.append({
                "dataset": dataset,
                "workers": workers,
                "throughput": throughput,
            })

            del iterator, loader, first, batch

    print("\nFASTEST OBSERVED CONFIGURATION")

    for dataset in ("lsm", "arsl", "asl", "lse"):

        candidates = [
            row for row in results
            if row["dataset"] == dataset
        ]

        best = max(
            candidates,
            key=lambda row: row["throughput"],
        )

        print(
            f"{dataset.upper():5s} | "
            f"workers={best['workers']} | "
            f"{best['throughput']:.2f} images/s"
        )

    print("\nAll loading-order checks: PASSED")
    print("DataLoader benchmark: COMPLETED")


if __name__ == "__main__":
    main()
