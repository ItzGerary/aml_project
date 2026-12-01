"""Verify the complete real-image CPU-to-GPU pipeline."""

from time import perf_counter

import torch

from torch import nn
from torchvision.models import resnet18

from src.datasets.sign_language import ManifestIndex
from src.datasets.loaders import build_dataloader


SEED = 42
BATCH_SIZE = 32


def main():

    start = perf_counter()

    torch.set_num_threads(1)
    torch.manual_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda:0")

    index = ManifestIndex(
        "data/processed/manifests/partitioned_manifest.csv"
    )

    print("=" * 75)
    print("REAL-IMAGE GPU PIPELINE VERIFICATION")
    print("=" * 75)

    print("PyTorch:", torch.__version__)
    print("CUDA runtime:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))

    properties = torch.cuda.get_device_properties(0)

    print(
        "GPU memory:",
        round(properties.total_memory / 1024**3, 2),
        "GiB",
    )

    for dataset in ("lsm", "arsl", "asl", "lse"):

        print(f"\n{dataset.upper()}")
        print("-" * 75)

        ds = index.build_dataset(
            dataset=dataset,
            split="train",
            raw_root="data/raw",
            shots=5,
            sampling_seed=SEED,
            splits_root="data/splits",
            augment=True,
        )

        loader = build_dataloader(
            ds,
            batch_size=BATCH_SIZE,
            num_workers=0,
            seed=SEED,
            pin_memory=True,
        )

        batch = next(iter(loader))

        assert batch["image"].is_pinned()
        assert batch["target"].is_pinned()

        print("Pinned CPU memory: PASSED")

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        targets = batch["target"].to(
            device,
            non_blocking=True,
        )

        assert images.is_cuda
        assert targets.is_cuda

        assert images.shape == (
            BATCH_SIZE, 3, 128, 128
        )

        assert targets.dtype == torch.int64

        print("CPU-to-GPU transfer: PASSED")

        # Temporary randomly initialized model.
        # No pretrained weights are downloaded.
        model = resnet18(weights=None)

        model.fc = nn.Linear(
            model.fc.in_features,
            ds.num_classes,
        )

        model = model.to(device)

        model.train()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=1e-3,
        )

        criterion = nn.CrossEntropyLoss()

        optimizer.zero_grad(set_to_none=True)

        original_weights = (
            model.fc.weight.detach().clone()
        )

        torch.cuda.synchronize()

        step_start = perf_counter()

        logits = model(images)

        assert logits.shape == (
            BATCH_SIZE,
            ds.num_classes,
        )

        assert torch.isfinite(logits).all()

        loss = criterion(logits, targets)

        assert torch.isfinite(loss)

        loss.backward()

        for parameter in model.parameters():

            assert parameter.grad is not None

            assert torch.isfinite(
                parameter.grad
            ).all()

        optimizer.step()

        assert not torch.equal(
            original_weights,
            model.fc.weight.detach(),
        )

        assert all(
            torch.isfinite(parameter).all().item()
            for parameter in model.parameters()
        )

        torch.cuda.synchronize()

        elapsed = perf_counter() - step_start

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

        print("Input shape:", tuple(images.shape))
        print("Output shape:", tuple(logits.shape))
        print("Loss:", round(loss.item(), 6))
        print("Forward pass: PASSED")
        print("Backward pass: PASSED")
        print("Optimizer update: PASSED")

        print(
            "Verified step time:",
            round(elapsed, 4),
            "seconds",
        )

        print(
            "Peak allocated GPU memory:",
            round(peak_memory, 2),
            "MiB",
        )

        del model, optimizer, images, targets
        del logits, loss, batch, original_weights
        del parameter, loader

        torch.cuda.empty_cache()

    print("\nAll four GPU integration checks: PASSED")
    print("No model checkpoints saved.")
    print("No evaluation data accessed.")

    print(
        "Total elapsed time:",
        round(perf_counter() - start, 2),
        "seconds",
    )

    print("\nReal-image GPU pipeline: PASSED")


if __name__ == "__main__":
    main()
