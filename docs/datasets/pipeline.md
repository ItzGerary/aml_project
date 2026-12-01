# Unified PyTorch data pipeline

## 1. Dataset interface

The unified dataset interface is implemented in:

- src/datasets/sign_language.py
- src/datasets/loaders.py
- src/datasets/transforms.py

ManifestIndex loads the frozen experimental inventory
and supports both full-data and low-resource selections.

SignLanguageDataset decodes and transforms images
on demand.

Each observation contains:

- image: normalized float32 tensor of shape (3, 128, 128)
- target: integer class index
- sample_id: stable image identifier
- dataset: language-specific dataset identifier

Images are not permanently resized or duplicated.

## 2. Class mappings

Class mappings are derived from sorted training labels
and remain consistent across all experimental partitions
and low-resource budgets.

| Dataset | Classes | Target indices |
|---------|--------:|----------------|
| LSM     | 21      | 0-20           |
| ArSL    | 32      | 0-31           |
| ASL     | 24      | 0-23           |
| LSE     | 23      | 0-22           |

Classification spaces remain language-specific.

## 3. Experimental inventory

| Dataset | Train | Validation | Test |
|---------|------:|-----------:|-----:|
| LSM     | 209034 | 43058 | 27619 |
| ArSL    | 33941  | 7203  | 7190  |
| ASL     | 39329  | 13898 | 12547 |
| LSE     | 56093  | 6106  | 2321  |
| Total   | 338397 | 70265 | 49677 |

All 12 full-data partitions and all 24 low-resource
subsets were successfully validated.

## 4. DataLoader configuration

The loader supports configurable batch size,
worker count, random seed, shuffling and pinned memory.

Training partitions are shuffled by default.
Validation and test partitions are not shuffled.

Incomplete final batches are retained.

Python and NumPy random-number generators are
initialized in each parallel worker using the
PyTorch worker seed.

## 5. Hardware environment

- GPU: NVIDIA L40S-48Q
- GPU memory: 47.71 GiB
- PyTorch: 2.6.0+cu124
- CUDA runtime: 12.4
- Logical CPUs: 24
- Available shared memory during benchmark: 32700.98 MiB

## 6. CPU loading benchmark

Batch size: 64.
Warm-up batches: 1.
Timed batches: 16.
Images per configuration: 1088.
Augmentation: disabled.

Throughput in images per second:

| Dataset | 0 workers | 2 workers | 4 workers | 8 workers |
|---------|----------:|----------:|----------:|----------:|
| LSM     | 563.84    | 1190.33   | 2630.73   | 4863.48   |
| ArSL    | 1336.36   | 2573.73   | 6429.67   | 13529.02  |
| ASL     | 778.67    | 2211.92   | 4364.06   | 8402.78   |
| LSE     | 426.00    | 765.66    | 1089.67   | 2035.21   |

Eight workers achieved the highest observed throughput
for all four datasets.

All loading-order checks passed.

## 7. GPU integration verification

A temporary randomly initialized ResNet-18 was tested
using real training images from each dataset.

Batch size: 32.
Optimizer: AdamW.
Learning rate: 0.001.
Loss: cross-entropy.

| Dataset | Initial loss | Step time (s) | Peak allocated MiB |
|---------|-------------:|--------------:|-------------------:|
| LSM     | 3.148799     | 0.9696        | 319.73             |
| ArSL    | 3.638244     | 0.0162        | 324.17             |
| ASL     | 3.344067     | 0.0157        | 324.12             |
| LSE     | 3.239099     | 0.0157        | 324.12             |

All four datasets passed:

- Pinned memory verification.
- CPU-to-GPU transfer.
- Forward propagation.
- Finite loss verification.
- Backward propagation.
- Finite gradient verification.
- Optimizer parameter update.

No model checkpoints were saved.
No evaluation data was accessed by the GPU verification.

These measurements are diagnostic and do not represent
experimental model performance.

## 8. Multiprocessing reproducibility

Parallel loading was tested using two workers on
the fixed ASL five-shot subset.

Verified:

- Identical sample ordering under identical seeds.
- Identical augmented tensors under identical seeds.
- Different ordering under different loader seeds.
- Unchanged subset membership.
- Complete epoch coverage.

## 9. Recommended initial training configuration

Full-data experiments:

- Batch size: 64.
- DataLoader workers: 8.

Low-resource experiments:

- Batch size: 32.
- DataLoader workers: 2.

Pinned memory is recommended for CUDA training.

These are initial configuration choices rather than
final optimized hyperparameters.

## 10. Limitations

The CPU benchmark uses a short measurement window
and repeated access to the same observations.

Filesystem caching and prefetching may affect
throughput measurements.

The first GPU step includes potential initialization
and library warm-up overhead.

Peak allocated GPU memory does not represent
total GPU memory usage.

Reproducible data loading does not guarantee
fully deterministic model training.

## 11. Validation

- All 200 cumulative automated tests passed.
- All full-data partitions validated.
- All low-resource subsets validated.
- All four real-image CPU batches validated.
- All CPU loading benchmarks completed.
- All GPU integration checks passed.
- Multiprocessing reproducibility verified.

The data infrastructure is ready for model development.
