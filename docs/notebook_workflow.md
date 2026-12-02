# Notebook-first workflow and file reference

## Daily workflow

Open Jupyter from the repository root in the existing conda environment.
Use E1 for independent scratch/ImageNet training and full-data source models;
use E2 for cross-language fine-tuning with a new target classifier. Restart
the kernel before every run. Do not execute test evaluations while selecting
models. Defaults are the historical pilot configuration, not final optimized
hyperparameters. E2 uses fine-tuning rates even for scratch-pretrained sources,
so optimizer policy must be controlled when attributing gains to transfer.

## Folder reference

- data/raw: original images, local to the VM.
- data/processed: generated manifests; partitioned_manifest.csv is required.
- data/splits: frozen ranked and per-budget selections (5/20 shots, seeds 42/123/2026).
- notebooks: interactive experiments; E1 and E2 are implemented.
- src/datasets: validated data infrastructure, not experiment entry points.
- src/models: shared ResNet encoder and replaceable classifier.
- src/training: metrics, optimizer, epoch functions and run artifacts.
- src/utils: validated hyperparameters and reproducibility.
- src/analysis, src/losses: empty package placeholders for future E3/E5 work.
- scripts: existing preparation, diagnostics and legacy CLI; not needed daily.
- configs: historical YAML pilot configuration for CLI.
- outputs: generated checkpoints, embeddings, figures, metrics, and run folders.
- tests: automated regression tests.
- docs: dataset provenance, methodology, environment, roadmap and pilot records.

## Source files

| File | Purpose |
|---|---|
| datasets/sign_language.py | ManifestIndex, fixed subset selection, Dataset, class mappings and lazy image decoding |
| datasets/transforms.py | RGB conversion, aspect-ratio resize, train-only photometric augmentation, square padding, normalization |
| datasets/loaders.py | Seeded worker initialization and reproducible DataLoader helper |
| datasets/schema.py | Dataset metadata schema |
| datasets/manifest.py | Manifest construction/validation |
| datasets/parsers/{asl,arsl,lse,lsm}.py | Language-specific metadata parsers |
| datasets/audit.py | Dataset quality/statistics audit |
| datasets/cleaning.py | Cleaned manifest construction and filtering |
| datasets/deduplication.py | Exact duplicate infrastructure |
| datasets/duplicate_policy.py | Duplicate handling policy |
| datasets/near_duplicates.py | Near-duplicate screening helpers |
| datasets/similarity.py | Image similarity helpers for screening |
| datasets/partitioning.py | Experimental split construction |
| datasets/sampling.py | Low-resource subset construction |
| models/resnet.py | ResNet-18 with 512-dimensional encoder, separate classifier, freeze/unfreeze |
| training/engine.py | Forward/backward passes, cross-entropy, validation and batch checks |
| training/metrics.py | Classification metrics, confusion matrix, macro-F1 |
| training/optimization.py | AdamW parameter groups and cosine scheduling |
| training/early_stopping.py | Validation-based stopping |
| training/checkpoints.py | Atomic checkpoint save and restore |
| training/experiment_logging.py | Unique run folders and atomic JSON logs |
| utils/config.py | ExperimentConfig and legacy YAML loader |
| utils/reproducibility.py | Random seeds and deterministic settings |

All __init__.py files are package markers.

## Existing scripts (retained for reproducibility)

| Script | Purpose |
|---|---|
| build_manifests.py | Generate initial inventories |
| audit_datasets.py | Inspect dataset quality |
| detect_exact_duplicates.py | Find exact duplicates |
| pilot_near_duplicates.py | Pilot perceptual duplicate screening |
| calibrate_near_duplicates.py | Calibrate near-duplicate screening |
| screen_arsl_near_duplicates.py | ArSL-specific near-duplicate screening |
| screen_global_near_duplicates.py | Global near-duplicate screening |
| build_cleaned_manifest.py | Create cleaned inventory |
| build_partitions.py | Create frozen partitions |
| build_low_resource_subsets.py | Generate fixed ranked training subsets |
| inspect_transforms.py | Visual preprocessing diagnostics |
| benchmark_dataloaders.py | Loader throughput diagnostics |
| verify_gpu_pipeline.py | Real-image GPU smoke checks |
| verify_training_engine.py | Training engine diagnostics |
| train.py | Legacy CLI and shared fingerprint/coverage utilities |
| plot_learning_curves.py | Plot previously saved training histories |

Do not rerun preparation scripts simply to start an experiment. They are
retained because they document how the frozen data was produced and support
regression tests. Removing or moving them without VM validation is unnecessary.

## Validation checklist

Run python -m pytest tests/ -q on the VM. Execute E1 with the default
ASL configuration, check 480 training and 13898 validation images, 15
training batches and 75 optimizer updates if five epochs complete. Verify
checkpoint restoration and inspect saved metrics. Then run E1 full-data
source training before E2. E2 records source checkpoint SHA-256, source
config and target config; compare only matching target budgets and seeds.
No real-data execution was performed by the GitHub refactor session.
